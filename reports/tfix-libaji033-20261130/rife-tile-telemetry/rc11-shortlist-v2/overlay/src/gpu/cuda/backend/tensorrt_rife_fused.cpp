// RIFE fusionné dans le backend TensorRT (kernels/spec/rife_fused.h) : « construire » un manifeste «
// .rifefused » lance trtexec sur chacun des six morceaux qu'il nomme ; « charger » les charge ensemble et
// fait un essai de toute la chaîne. Tout refus ici fait reprendre la chaîne sur le moteur RIFE entier
// (chain_setup.cpp) : l'ONNX d'origine n'est jamais touché.
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>
#include <utility>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/rife_fused_engine.h"
#include "gpu/cuda/backend/rife_tile_shortlist.h"
#include "gpu/cuda/backend/rife_tile_trace.h"
#include "gpu/cuda/backend/tensorrt_backend.h"
#include "prepare/derived_files.h"
#include "prepare/model_source.h"
#include "prepare/onnx_split.h"
#include "prepare/rife_native.h"
#include "prepare/rife_prewarm.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda {
namespace {

// Le seuil de l'essai du RIFE natif contre TensorRT FP16 (docs/rife-natif.md) ; la séance finale vise 50 dB.
constexpr double kNativeMinDb = 45.0;

std::expected<prepare::RifeFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("RIFE fusionné : {} illisible", core::to_utf8(path)));
  return prepare::parse_manifest(text);
}

RifeFusedKey rife_key(const prepare::RifeFusedManifest& manifest) {
  return {.height = manifest.height,
          .width = manifest.width,
          .motion = manifest.output == prepare::RifeFusedOutput::Motion,
          .warp = manifest.output == prepare::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                          : kernels::RifeWarp::Bilinear,
          .plan = manifest.plan};
}

// Les couches de l'encodeur et des blocs, lues dans les morceaux ONNX que nomme le manifeste (le même
// découpage que les moteurs TensorRT, poids de 4.25 lite déjà permutés), vérifiées par leur empreinte.
std::expected<std::vector<RifeNativePiece>, Refusal> native_pieces(
    const std::filesystem::path& manifest_path, const prepare::RifeFusedManifest& manifest) {
  std::vector<RifeNativePiece> pieces;
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path onnx = manifest_path.parent_path() / core::path_from_utf8(manifest.pieces[i]);
    if (i < manifest.digests.size()) {
      auto sha = prepare::sha256_file_known(onnx);
      if (!sha) return std::unexpected(std::move(sha.error()));
      if (*sha != manifest.digests[i])
        return refuse(RefusalCode::ModelUnreadable,
                      std::format("RIFE natif : {} a changé", manifest.pieces[i]));
    }
    auto bytes = prepare::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto layers = prepare::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    const int in = i == 0 ? 3 : kernels::rife_fused_block_channels(static_cast<int>(i) - 1);
    const int out = i == 0 ? kernels::kFusedEncodePlanes / 2 : kernels::kFusedOutChannels;
    if (auto ok = prepare::rife_native_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    RifeNativePiece& piece = pieces.emplace_back();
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

// Le préfixe de l'encodeur Lite livré, coupé juste avant sa transposée.
std::expected<ModelSpec, Refusal> lite_encoder_body(const std::filesystem::path& source, int h, int w) {
  auto bytes = prepare::read_onnx_bytes(source);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const prepare::SplitTensor in{.name = "/Reshape_output_0", .dims = {1, 3, h, w}};
  const prepare::SplitTensor out{.name = "/encode/relu_2/LeakyRelu_output_0", .dims = {1, 16, h / 2, w / 2}};
  auto cut = prepare::extract_subgraph(*bytes, std::span(&in, 1), std::span(&out, 1), "encode-body");
  if (!cut) return std::unexpected(std::move(cut.error()));
  const auto digest = prepare::sha256_hex(prepare::byte_text(*cut));
  const auto onnx =
      source.parent_path() / core::path_from_utf8(std::format("{}-body-{}.onnx", core::to_utf8(source.stem()),
                                                              digest.substr(0, 16)));
  if (!prepare::file_matches(onnx, cut->size(), digest)) {
    if (auto stored = core::write_atomic(onnx, *cut); !stored)
      return std::unexpected(std::move(stored.error()));
  }
  return ModelSpec{.id = core::to_utf8(onnx.stem()),
                   .onnx_path = onnx,
                   .sha256 = digest,
                   .precision = TensorType::F16,
                   .tuned = false};
}

bool supports_lite_encoder_body(const cudaDeviceProp& device, const RifeFusedKey& key,
                                const std::filesystem::path& manifest) {
  // L'empreinte du Lite livré fait partie du nom dérivé (prepare/rife_split.cpp).
  return device.major == 8 && device.minor == 9 && key.motion && key.height == 1088 && key.width == 1920 &&
         core::to_utf8(manifest.stem()).ends_with("-8b30b93ef8ab0b3c-motion");
}

template <class MakeCheck>
std::expected<std::string, Refusal> build_lite_encoder_body(const std::filesystem::path& source,
                                                            const RifeFusedKey& key,
                                                            prepare::TrtexecConfig config,
                                                            const MakeCheck& make_check, Progress& progress) {
  auto body = lite_encoder_body(source, key.height, key.width);
  if (!body) return std::unexpected(std::move(body.error()));
  config.hwc8_output = true;
  config.prewarm_cache = prepare::rife_encoder_needs_prewarm(*body, config);
  const auto contract = rife_encoder_body_contract(key);
  const auto check = make_check(*body, config.input_name, contract);
  const prepare::TrtexecBuilder builder(std::move(config), check, check);
  const Shape& in = contract.input;
  const auto count = static_cast<float>(key.engines.size());
  Progress part{.report =
                    [&progress, count](float fraction, const std::string& stage) {
                      if (progress.report)
                        progress.report((count + fraction) / (count + 1.0F),
                                        "RIFE Lite : encodeur hybride : " + stage);
                    },
                .stop = progress.stop};
  auto built = builder.build(*body, ShapeSet{.min = in, .opt = in, .max = in}, part);
  if (!built) return std::unexpected(std::move(built.error()));
  return core::to_utf8(built->path.filename());
}

// L'identité d'un verdict gardé (rife_native_verdict.h) : la carte (nom, architecture, UUID), le pilote, les
// moteurs de la chaîne (clé d'artefact : taille, variante, warp, plan, noms des moteurs), les sources des
// noyaux natifs et le seuil. Un changement de l'un refait l'essai.
std::string verdict_identity(const cudaDeviceProp& device, int driver, const std::string& artifact_key) {
  std::string uuid;
  for (const char byte : device.uuid.bytes) uuid += std::format("{:02x}", static_cast<std::uint8_t>(byte));
  return std::format("{}|sm{}.{}|{}|CUDA {}|{}|{}|{:.1f}", device.name, device.major, device.minor, uuid,
                     driver, artifact_key, KIRARI_RIFE_NATIVE_SOURCES, kNativeMinDb);
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_rife_fused(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
                                                                   Progress& progress) {
  auto manifest = read_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("RIFE fusionné : forme fixe 1×11×{}×{} (celle du manifeste) attendue, demandée {}", h, w,
                    shape_text(shapes)));
  }
  if (rife_cuda_direct_) {
    return Artifact{.cache_key = std::format("{}{}", kRifeCudaArtifact, model.sha256),
                    .path = model.onnx_path};
  }
  // Un plan importé ou construit doit présenter exactement le contrat du consommateur, pas seulement se
  // charger.
  const auto make_check = [this](ModelSpec piece, std::string input_name, RifePieceContract contract) {
    return make_single_piece_check(
        std::move(piece), std::move(input_name), "RIFE",
        [contract](const TrtEngine& engine) { return rife_piece_matches(engine, contract); });
  };
  const auto config = trtexec_config();
  // Les blocs, sous --rife-hwc8, en E/S HWC8 (kTrialRifeHwc8) ; l'encodeur reste en plans : sa sortie est
  // relue par plans par les noyaux de colle, et ses copies ne pèsent que 2 % de la passe.
  auto block_config = config;
  block_config.hwc8_io = rife_hwc8_ || rife_native_;  // le natif lit et écrit X et Y en HWC8
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  RifeFusedKey key = rife_key(*manifest);
  const bool try_body = rife_native_ && supports_lite_encoder_body(properties_, key, model.onnx_path);
  const auto total = count + (try_body ? 1U : 0U);
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx =
        folder / core::path_from_utf8(manifest->pieces[i]);  // noms en UTF-8 (A04-04)
    auto sha = prepare::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    auto piece_config = i == 0 ? config : block_config;
    if (i == 0) piece_config.prewarm_cache = prepare::rife_encoder_needs_prewarm(piece, piece_config);
    const auto contract = rife_piece_contract(key, i, piece_config.hwc8_io);
    const auto check = make_check(piece, piece_config.input_name, contract);
    const prepare::TrtexecBuilder builder(piece_config, check, check);
    const Shape& input = contract.input;
    // La progression de la chaîne : le morceau i occupe le i-ième sixième.
    Progress part{.report =
                      [&progress, i, total](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(total),
                                        std::format("RIFE fusionné {}/{} : {}", i + 1, total, stage));
                      },
                  .stop = progress.stop};
    auto built = builder.build(piece, ShapeSet{.min = input, .opt = input, .max = input}, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.engines.push_back(core::to_utf8(built->path.filename()));
  }
  if (try_body) {
    auto body = build_lite_encoder_body(folder / core::path_from_utf8(manifest->pieces.front()), key, config,
                                        make_check, progress);
    if (body)
      key.encode_body = std::move(*body);
    else if (fused_trial::fatal(body.error().code))
      return std::unexpected(std::move(body.error()));
    else
      log(BackendLogLevel::Warn, "RIFE Lite : préfixe hybride écarté : " + body.error().detail);
  }
  return Artifact{.cache_key = rife_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_rife_cuda(const Artifact& artifact) {
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine = RifeFusedEngine::load_native(rife_key(*manifest), *pieces, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (l2_keep_)
    (*engine)->keep_in_l2(persisting_l2(), static_cast<std::size_t>(properties_.accessPolicyMaxWindowSize));
  log(BackendLogLevel::Info, std::format("RIFE CUDA direct : {}×{}, {} blocs", manifest->width,
                                         manifest->height, manifest->plan.blocks));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_rife_fused(const Artifact& artifact) {
  const std::optional<RifeFusedKey> key = rife_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : clé d'artefact illisible");
  auto engine = RifeFusedEngine::load(*runtime_, cache_dir_, *key, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (l2_keep_)
    (*engine)->keep_in_l2(persisting_l2(), static_cast<std::size_t>(properties_.accessPolicyMaxWindowSize));
  if (rife_native_) {
    // Un refus laisse la chaîne à TensorRT, chargée et intacte, sauf un contexte perdu : un noyau fautif
    // pendant l'essai (accès hors limites) le perd, TensorRT n'y peut plus rien non plus, le chargement
    // échoue au lieu de rendre une chaîne morte.
    auto kept = settle_rife_native(**engine, artifact);
    if (!kept && fused_trial::fatal(kept.error().code)) return std::unexpected(std::move(kept.error()));
    if (!kept)
      log(BackendLogLevel::Warn, "RIFE natif refusé, TensorRT garde la chaîne : " + kept.error().detail);
  }
  log(BackendLogLevel::Info,
      std::format(
          "RIFE fusionné chargé : {}×{}, {} blocs, sortie {}", key->width, key->height, key->plan.blocks,
          key->motion ? "flot et masque"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "image (warp Catmull-Rom)" : "image")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::settle_rife_native(RifeFusedEngine& engine,
                                                                 const Artifact& artifact) {
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto pieces = native_pieces(artifact.path, *manifest);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  const auto finish = [&]() -> std::expected<void, Refusal> {
    if (!engine.can_try_hybrid_encoder()) return {};
    auto hybrid = engine.try_hybrid_encoder(pieces->front().back(), arena());
    if (!hybrid && fused_trial::fatal(hybrid.error().code)) return std::unexpected(std::move(hybrid.error()));
    if (hybrid)
      log(BackendLogLevel::Info, *hybrid);
    else
      log(BackendLogLevel::Info, "RIFE Lite : encodeur complet conservé (" + hybrid.error().detail + ")");
    return {};
  };
  const char* const flag = std::getenv("KIRARI_AB_RIFE425_TRACE_TILES");  // env: banc
  constexpr std::array<int, kernels::kFusedMaxBlocks> scale425{8, 8, 4, 2, 1};
  const bool trace = flag != nullptr && std::string_view(flag) == "1" && manifest->height == 1088 &&
                     manifest->width == 1920 && manifest->plan.blocks == 5 &&
                     manifest->plan.reduce == scale425 && manifest->digests.size() == 6 &&
                     core::to_utf8(artifact.path.filename()).starts_with(
                         "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-");
  const std::string base_identity = verdict_identity(properties_, driver_version_, artifact.cache_key);
  const char* const shortlist_flag = std::getenv("KIRARI_AB_RIFE425_SHORTLIST");  // env: banc
  const bool requested = trace && shortlist_flag != nullptr && std::string_view(shortlist_flag) == "1";
  const bool shortlist = requested && rife_tile_shortlist::matches(base_identity, manifest->digests);
  const std::string identity = shortlist ? base_identity + "|shortlist-v1" : base_identity;
  const std::filesystem::path file = cache_dir_ / rife_verdict::file_name(identity);
  std::ifstream in(file, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (const auto verdict = rife_verdict::parse(text, pieces->size(), rife_verdict::kOptionsMax)) {
    auto cached = engine.try_cached(*pieces, arena(), *verdict);
    if (!cached) return std::unexpected(std::move(cached.error()));
    for (const std::string& line : cached->lines)
      log(cached->held ? BackendLogLevel::Info : BackendLogLevel::Warn, line);
    if (cached->held) return finish();
  }
  if (requested && !shortlist) std::fprintf(stderr, "KR425S\tfallback\tidentity\n");
  const auto run_trial = [&](bool use_shortlist) {
    rife_tile_trace::Trial tile_trace(trace, identity, properties_.multiProcessorCount, runtime_version_,
                                     trace ? getInferLibVersion() : 0, NV_TENSORRT_BUILD, manifest->width,
                                     manifest->height, manifest->digests);
    rife_tile_shortlist::Session selection(use_shortlist);
    const auto started = std::chrono::steady_clock::now();
    auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto counts = selection.result();
    tile_trace.finish(trial.has_value());
    if (trace) std::fprintf(stderr, "KR425TIME\t%s\t%.9f\n", use_shortlist ? "short" : "full", seconds);
    if (use_shortlist)
      std::fprintf(stderr, "KR425S\tlayers\t%zu\t%zu\t%zu\t%zu\t%zu\n", counts.wanted, counts.found,
                   counts.accepted, counts.full, counts.timings);
    const bool tried_shortlist = counts.accepted > 0 || (!trial && counts.found > 0);
    return std::pair{std::move(trial), tried_shortlist};
  };
  auto [trial, tried_shortlist] = run_trial(shortlist);
  if (tried_shortlist && (trial ? !engine.native() : !fused_trial::fatal(trial.error().code))) {
    std::fprintf(stderr, "KR425S\tfallback\tchain\n");
    trial = run_trial(false).first;
  }
  if (!trial) return std::unexpected(std::move(trial.error()));
  // Les temps et la justesse de chaque morceau, le profil des couches, puis le verdict.
  for (std::size_t i = 0; i < trial->lines.size(); ++i)
    log(i + 1 == trial->lines.size() && !engine.native() ? BackendLogLevel::Warn : BackendLogLevel::Info,
        trial->lines[i]);
  if (auto saved = core::write_text_atomically(file, rife_verdict::text_of(trial->verdict)); !saved)
    log(BackendLogLevel::Warn, "RIFE natif : verdict non gardé, l'essai se refera : " + saved.error().detail);
  return finish();
}

std::size_t TensorRtBackend::persisting_l2() {
  if (l2_persisting_) return *l2_persisting_;
  // Au plus 16 Mo : de quoi tenir les deux encodages d'une paire en 720p sans prendre le L2 de SPAN.
  constexpr std::size_t kCeiling = std::size_t{16} << 20U;
  const std::size_t bytes =
      std::min(static_cast<std::size_t>(properties_.persistingL2CacheMaxSize), kCeiling);
  l2_persisting_ = 0;
  if (bytes == 0) {
    log(BackendLogLevel::Warn, "--l2-keep : la carte n'a pas de réserve persistante de L2, rien n'est posé");
    return 0;
  }
  if (const cudaError_t error = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
      error != cudaSuccess) {
    log(BackendLogLevel::Warn,
        std::format("--l2-keep : réserve de L2 refusée ({}), rien n'est posé", cudaGetErrorName(error)));
    return 0;
  }
  l2_persisting_ = bytes;
  log(BackendLogLevel::Info,
      std::format("--l2-keep : {} Mo de L2 persistant pour l'encodage gardé de RIFE (fenêtre au plus {} Mo)",
                  bytes >> 20U, properties_.accessPolicyMaxWindowSize >> 20));
  return bytes;
}

std::expected<void, Refusal> TensorRtBackend::enqueue_rife_fused(RifeFusedEngine& engine,
                                                                 std::span<const Tensor> inputs,
                                                                 std::span<Tensor> outputs) {
  // Un refus avant la chaîne ne laisse pas l'annonce de cet appel au suivant.
  if (auto ok = bind(); !ok) {
    engine.drop_hint();
    return ok;
  }
  // La chaîne lit l'entrée, écrit les sorties, la zone d'activation et son propre contexte.
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) {
    engine.drop_hint();
    return ok;
  }
  const Shape shape = engine.input_shape();
  // Le warp final ne sort pas de l'image (C03-03) : sa fenêtre, connue de rife_input ; sinon le tenseur.
  const std::uintptr_t key = inputs.empty() ? 0 : inputs[0].handle + inputs[0].offset;
  const auto known = std::ranges::find(rife_windows_, key, &RifeWindow::key);
  engine.set_window(known != rife_windows_.end() ? known->window : kernels::Window{});
  GpuTiming& timing = stage_named("moteur RIFE fusionné {}×{}", shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, std::format("RIFE fusionné {}×{} : {}", shape.dims[3], shape.dims[2], notice));
  return queued;
}

}  // namespace kirari::gpu::cuda
