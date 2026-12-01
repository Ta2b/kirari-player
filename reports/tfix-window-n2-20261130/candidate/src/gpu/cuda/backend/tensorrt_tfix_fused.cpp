// TemporalFix fusionné dans le backend TensorRT (kernels/spec/tfix_fused.h) : « construire » un manifeste
// « .tfixfused » lance trtexec sur chacun des morceaux qu'il nomme (l'encodeur, ou les trois blocs et la tête
// de confiance), à forme fixe ; « charger » les charge ensemble. Tout refus ici fait reprendre l'étage sur le
// graphe entier du cache de l'encodeur (chain_temporal.cpp).
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/tensorrt_backend.h"
#include "gpu/cuda/backend/tfix_fused_engine.h"
#include "prepare/model_source.h"
#include "prepare/onnx_split.h"
#include "prepare/rife_native.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::gpu::cuda {
namespace {

// Le seuil de l'essai de TemporalFix natif contre TensorRT FP16 (docs/tfix-natif.md) ; la séance vise 50 dB.
constexpr double kNativeMinDb = 45.0;
// Garde de l'expérience : aucun changement de la voie produit tant que froid local/stock/lecture non
// qualifiés.
#if defined(KIRARI_TRIAL_TFIX_HEAD_N2)
constexpr bool kEnableHeadN2Candidate = true;  // uniquement le relink privé de cette expérience
#else
constexpr bool kEnableHeadN2Candidate = false;
#endif

// Expérimentation bornée : S1 v1.1 half 540x960, TensorRT 11.5 b63/CUDA 13.5, RTX 4070 Ti.
// L'identité est celle des morceaux, pas un nom de fichier ni le plan historique du banc.
bool head_n2_runtime(const prepare::TrtexecConfig& cfg) {
  return cfg.runtime.major == 11 && cfg.runtime.minor == 5 && cfg.runtime.patch == 0 &&
         cfg.runtime.headers_build == 63 && cfg.runtime.cuda_runtime == 13050 &&
         cfg.prebuilt_runtime_build == 63 && cfg.device.name == "NVIDIA GeForce RTX 4070 Ti" &&
         cfg.device.sm_major == 8 && cfg.device.sm_minor == 9;
}
bool head_n2_manifest(const prepare::TfixFusedManifest& m) {
  return m.role == prepare::TfixRole::Window && m.height == 540 && m.width == 960 && m.half &&
         m.digests ==
             std::vector<std::string>{"ed0cad860121f0968b4237ef2f50ce8e9763f14e3f1d6311de0bdfbaa44a5996",
                                      "63a4247e9edcbe959c5bc357e3a89223f23443d295d4fc84695784af46a37ca3",
                                      "b84a9575bd03c02e1b7eefd8d778023be9afafe8622e396c9466bd0964730b82",
                                      "192380f2f94c515aa94b4f2e1c4b9e52ae464a3eb3cf7e39196a5c175bc70fc8"};
}
prepare::TrtexecConfig head_n2_config(prepare::TrtexecConfig config) {
  config.hwc8_io = false;
  config.hwc8_output = false;
  config.classic_prewarm = false;
  config.prewarm_cache = false;
  config.certified_recipe = prepare::CertifiedRecipe::None;
  config.prebuilt_plans.reset();  // le moteur expérimental se construit dans le cache local uniquement
  return config;
}
std::expected<ModelSpec, Refusal> head_n2_model(const std::filesystem::path& folder,
                                                const prepare::TfixFusedManifest& m, bool write) {
  if (!head_n2_manifest(m)) return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : identité S1");
  for (std::size_t i = 0; i < m.pieces.size(); ++i) {
    auto sha = prepare::sha256_file(folder / core::path_from_utf8(m.pieces[i]));
    if (!sha) return std::unexpected(std::move(sha.error()));
    if (*sha != m.digests[i]) return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : morceau différent");
  }
  auto bytes = prepare::read_onnx_bytes(folder / core::path_from_utf8(m.pieces[3]));
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const prepare::TfixSplit names;
  const prepare::SplitTensor in{.name = names.conf_input, .dims = {2, 25, 270, 480}};
  const prepare::SplitTensor out{.name = names.conf_output, .dims = {2, 1, 270, 480}};
  auto cut = prepare::extract_subgraph(*bytes, std::span(&in, 1), std::span(&out, 1), "conf_n2");
  if (!cut) return std::unexpected(std::move(cut.error()));
  const auto sha =
      prepare::sha256_hex(std::string_view(reinterpret_cast<const char*>(cut->data()), cut->size()));
  auto path = folder / core::path_from_utf8(std::format("tfix-s1-conf-n2-v1-{}.onnx", sha));
  auto existing = prepare::sha256_file(path);
  if (!existing || *existing != sha) {
    if (!write) return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : ONNX dérivé absent/différent");
    if (auto saved = core::write_atomic(path, *cut); !saved) return std::unexpected(std::move(saved.error()));
  }
  return ModelSpec{.id = core::to_utf8(path.stem()),
                   .onnx_path = std::move(path),
                   .sha256 = sha,
                   .precision = TensorType::F16};
}
TfixPieceShapes head_n2_shapes() {
  auto c = tfix_piece_shapes(true, 3, 540, 960);
  c.input.dims[0] = 2;
  c.output.dims[0] = 2;
  return c;
}

// Les couches des morceaux que nomme le manifeste (le même découpage que les moteurs TensorRT), vérifiés par
// leur empreinte, rangées pour TfixNativeNet : l'encodeur seul (coupé avant son Resize), ou les blocs et la
// tête, les autres places vides.
std::expected<std::vector<RifeNativePiece>, Refusal> native_pieces(
    const std::filesystem::path& path, const prepare::TfixFusedManifest& manifest) {
  const bool window = manifest.role == prepare::TfixRole::Window;
  std::vector<RifeNativePiece> pieces(2 + kernels::kTfixLevels);
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path onnx = path.parent_path() / core::path_from_utf8(manifest.pieces[i]);
    auto sha = prepare::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    if (i < manifest.digests.size() && *sha != manifest.digests[i])
      return refuse(RefusalCode::ModelUnreadable,
                    std::format("TemporalFix natif : {} a changé", manifest.pieces[i]));
    auto bytes = prepare::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    int in = kernels::kTfixImage;
    int out = kernels::kTfixTraits;
    if (window) {
      const auto b = static_cast<int>(i);
      in = b < kernels::kTfixLevels ? kernels::tfix_block_x(b, 16, 16).channels : kernels::kTfixConf;
      out = b < kernels::kTfixLevels ? kernels::kTfixY : 1;
    } else {
      // L'encodeur sans son Resize : les noyaux natifs l'agrandissent eux-mêmes.
      const prepare::TfixSplit split;
      const prepare::SplitTensor from{.name = split.encode_input,
                                      .dims = {1, kernels::kTfixImage, manifest.height, manifest.width}};
      const prepare::SplitTensor to{.name = split.encode_last};
      auto cut = prepare::extract_subgraph(*bytes, std::span(&from, 1), std::span(&to, 1), "encode_native");
      if (!cut) return std::unexpected(std::move(cut.error()));
      bytes = std::move(*cut);
    }
    auto layers = prepare::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    if (auto ok = prepare::conv_chain_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    RifeNativePiece& piece = pieces[window ? i + 1 : 0];
    for (prepare::RifeNativeLayer& layer : *layers) {
      piece.push_back(RifeNativeConv{.transposed = layer.transposed,
                                     .cin = layer.cin,
                                     .cout = layer.cout,
                                     .stride = layer.stride,
                                     .weights = std::move(layer.weights),
                                     .bias = std::move(layer.bias),
                                     .slope = std::move(layer.slope),
                                     .scale = std::move(layer.scale)});
    }
  }
  return pieces;
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_tfix_fused(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
                                                                   Progress& progress) {
  std::ifstream file(model.onnx_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("TemporalFix fusionné : {} illisible", core::to_utf8(model.onnx_path)));
  auto manifest = prepare::parse_tfix_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const std::int64_t scale = manifest->half ? 2 : 1;
  // L'étage demande la forme d'une image de travail.
  const Shape expected{.dims = {1, kernels::kTfixImage, h * scale, w * scale}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("TemporalFix fusionné : forme fixe 1×3×{}×{} attendue, demandée {}", h * scale,
                              w * scale, shape_text(shapes)));
  }
  const auto config = trtexec_config();
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const bool window = manifest->role == prepare::TfixRole::Window;
  TfixFusedKey key{.window = window, .height = h, .width = w, .half = manifest->half};
  const std::size_t count = manifest->pieces.size();
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);
    auto sha = prepare::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    const auto contract = tfix_piece_shapes(window, static_cast<int>(i), h, w);
    const prepare::EngineCheck check =
        [this, &piece, &config,
         &contract](const std::filesystem::path& path) -> std::expected<void, Refusal> {
      auto source = prepare::read_model(piece, config.input_name);
      if (!source) return std::unexpected(std::move(source.error()));
      auto outputs = prepare::onnx_declared_outputs(source->graph);
      if (!outputs) return std::unexpected(std::move(outputs.error()));
      if (source->summary.inputs.size() != 1 || outputs->size() != 1 ||
          (*outputs)[0].elem_type != static_cast<int>(prepare::OnnxType::Float16))
        return refuse(RefusalCode::ModelMismatch,
                      "TemporalFix : contrat ONNX du plan préconstruit différent");
      if (auto ok = bind(); !ok) return ok;
      auto loaded = TrtEngine::load(*runtime_, path);
      if (!loaded) return std::unexpected(std::move(loaded.error()));
      if (!tfix_piece_matches(**loaded, contract) || (*loaded)->input_names()[0] != source->input.name ||
          (*loaded)->output_names()[0] != (*outputs)[0].name)
        return refuse(RefusalCode::ModelMismatch, "TemporalFix : contrat du plan préconstruit différent");
      return {};
    };
    const prepare::TrtexecBuilder builder(config, check, check);
    const Shape& input = contract.input;
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("TemporalFix fusionné {}/{} : {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto built = builder.build(piece, ShapeSet{.min = input, .opt = input, .max = input}, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.engines.push_back(core::to_utf8(built->path.filename()));
  }
  if (kEnableHeadN2Candidate && !tfix_native_ && head_n2_manifest(*manifest) && head_n2_runtime(config)) {
    const auto attempt = [&]() -> std::expected<std::string, Refusal> {
      auto piece = head_n2_model(folder, *manifest, true);
      if (!piece) return std::unexpected(std::move(piece.error()));
      const auto cfg = head_n2_config(config);
      const auto contract = head_n2_shapes();
      const prepare::EngineCheck check =
          [&](const std::filesystem::path& path) -> std::expected<void, Refusal> {
        if (auto ok = bind(); !ok) return ok;
        auto plan = TrtEngine::load(*runtime_, path);
        if (!plan) return std::unexpected(std::move(plan.error()));
        const prepare::TfixSplit names;
        if (!tfix_piece_matches(**plan, contract) || (*plan)->input_names()[0] != names.conf_input ||
            (*plan)->output_names()[0] != names.conf_output)
          return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : contrat de plan");
        return {};
      };
      const prepare::TrtexecBuilder builder(cfg, check, {});
      Progress part{.stop = progress.stop};
      auto built = builder.build(
          *piece, ShapeSet{.min = contract.input, .opt = contract.input, .max = contract.input}, part);
      if (!built) return std::unexpected(std::move(built.error()));
      return core::to_utf8(built->path.filename());
    };
    auto n2 = attempt();
    if (n2)
      key.engines.push_back(std::move(*n2));
    else if (fused_trial::fatal(n2.error().code))
      return std::unexpected(std::move(n2.error()));
    else
      log(BackendLogLevel::Warn,
          "TemporalFix N2 : construction/cache refusé, N6 local : " + n2.error().detail);
  }
  return Artifact{.cache_key = tfix_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_tfix_fused(const Artifact& artifact) {
  const std::optional<TfixFusedKey> key = tfix_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : clé d'artefact illisible");
  // --tfix-native : les morceaux du manifeste, lus seulement si l'essai est demandé.
  const auto pieces = [&]() -> std::expected<std::vector<RifeNativePiece>, Refusal> {
    std::ifstream file(artifact.path, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    auto manifest = prepare::parse_tfix_manifest(text);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    return native_pieces(artifact.path, *manifest);
  };
  // L'essai et sa ligne du journal : retenu (Info), écarté ou refusé (Warn) ; TensorRT reste chargé.
  const auto try_native = [&](auto& engine) -> std::expected<void, Refusal> {
    auto parts = pieces();
    auto kept = parts ? engine.try_native(*parts, arena(), kNativeMinDb)
                      : std::expected<std::string, Refusal>(std::unexpected(std::move(parts.error())));
    if (kept)
      log(engine.native() ? BackendLogLevel::Info : BackendLogLevel::Warn, *kept);
    else if (!fused_trial::may_fallback(kept.error().code, engine.trial_clean()))
      return std::unexpected(std::move(kept.error()));
    else
      log(BackendLogLevel::Warn, "TemporalFix natif refusé, TensorRT garde l'étage : " + kept.error().detail);
    return {};
  };
  if (!key->window) {
    auto engine = TfixEncoderEngine::load(*runtime_, cache_dir_, *key, arena());
    if (!engine) return std::unexpected(std::move(engine.error()));
    if (tfix_native_)
      if (auto ok = try_native(**engine); !ok) return std::unexpected(std::move(ok.error()));
    return std::unique_ptr<Engine>(std::move(*engine));
  }
  TfixFusedKey baseline = *key;
  baseline.engines.resize(4);  // le chargement historique reçoit strictement les quatre moteurs N6
  auto engine = TfixWindowEngine::load(*runtime_, cache_dir_, baseline, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (kEnableHeadN2Candidate && key->engines.size() == 5 && !tfix_native_) {
    const auto attempt = [&]() -> std::expected<void, Refusal> {
      const auto cfg = head_n2_config(trtexec_config());
      if (!head_n2_runtime(cfg))
        return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : runtime différent");
      std::ifstream file(artifact.path, std::ios::binary);
      const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
      auto manifest = prepare::parse_tfix_manifest(text);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      auto piece = head_n2_model(artifact.path.parent_path(), *manifest, false);
      if (!piece) return std::unexpected(std::move(piece.error()));
      auto source = prepare::read_model(*piece, cfg.input_name);
      if (!source) return std::unexpected(std::move(source.error()));
      const auto c = head_n2_shapes();
      auto current =
          prepare::plan_build(cfg, *piece, *source, ShapeSet{.min = c.input, .opt = c.input, .max = c.input});
      if (!current) return std::unexpected(std::move(current.error()));
      if (current->engine_file != key->engines[4])
        return refuse(RefusalCode::ModelMismatch, "TemporalFix N2 : clé locale différente");
      return (*engine)->try_head_n2(*runtime_, current->engine, arena());
    };
    auto selected = attempt();
    if (!selected && !fused_trial::may_fallback(selected.error().code, (*engine)->trial_clean()))
      return std::unexpected(std::move(selected.error()));
    if (!selected)
      log(BackendLogLevel::Warn, "TemporalFix N2 : essai refusé, N6 local : " + selected.error().detail);
    else
      log(BackendLogLevel::Info,
          "TemporalFix : N2 série retenue (garde directe/capture/rejeu exacte contre N6 local)");
  }
  if (tfix_native_)
    if (auto ok = try_native(**engine); !ok) return std::unexpected(std::move(ok.error()));
  log(BackendLogLevel::Info, std::format("TemporalFix fusionné chargé : réseau {}×{}{}", key->width,
                                         key->height, key->half ? ", demi-taille" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_tfix_fused(Engine& engine,
                                                                 std::span<const Tensor> inputs,
                                                                 std::span<Tensor> outputs) {
  if (auto ok = bind(); !ok) return ok;
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) return ok;
  auto* window = dynamic_cast<TfixWindowEngine*>(&engine);
  const Shape shape = inputs.empty() ? Shape{} : inputs[0].shape;
  GpuTiming& timing = stage_named("TemporalFix fusionné {} {}×{}", window != nullptr ? "fenêtre" : "encodeur",
                                  shape.dims[3], shape.dims[2]);
  role(Role::Upscale).begin(stream_);
  timing.begin(stream_);
  std::expected<void, Refusal> queued;
  if (window != nullptr) {
    queued = window->enqueue(stream_, zone, inputs, outputs);
  } else {
    queued = dynamic_cast<TfixEncoderEngine&>(engine).enqueue(stream_, zone, inputs, outputs);
  }
  timing.end(stream_);
  role(Role::Upscale).end(stream_);
  if (window != nullptr) {
    if (std::string notice = window->take_notice(); !notice.empty())
      log(BackendLogLevel::Warn, std::format("TemporalFix fusionné : {}", notice));
  }
  return queued;
}

}  // namespace kirari::gpu::cuda
