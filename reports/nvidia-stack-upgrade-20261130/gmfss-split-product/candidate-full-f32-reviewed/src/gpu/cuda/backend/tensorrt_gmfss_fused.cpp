// La fusion de GMFSS au GridNet natif dans le backend TensorRT (prepare/gmfss_fused.h, docs/gmfss-natif.md) :
// « construire » un manifeste « .gmfssfused » lance trtexec sur la fusion entière (le même moteur que sans
// le natif, repris du cache) et sur son IFNet ; « charger » les charge ensemble et, sous --gmfss-native,
// essaie le GridNet natif contre la fusion entière. Tout refus du natif laisse la fusion à TensorRT.
#include <NvInferRuntime.h>
#include <chrono>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include "core/utf8_path.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/gmfss_fused_engine.h"
#include "gpu/cuda/backend/gmfss_pair_engine.h"
#include "gpu/cuda/backend/gmfss_split_grid115.h"
#include "gpu/cuda/backend/gmfss_split_guard.h"
#include "gpu/cuda/backend/gmfss_trial.h"
#include "gpu/cuda/backend/tensorrt_backend.h"
#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_fusion_certified.h"
#include "prepare/gmfss_native.h"
#include "prepare/gmfss_split115.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda {

bool TensorRtBackend::certified_runtime_wheel() const {
#if defined(__linux__)
  // Le tar et la roue 11.5 b63 n'ont pas les mêmes octets. Le symbole lié désigne la bibliothèque réellement
  // chargée ; un seul hachage complet à la première demande de cette recette, jamais dans la boucle vidéo.
  static const bool authentic = [this] {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&getInferLibVersion), &info) == 0 || info.dli_fname == nullptr)
      return false;
    const auto sha = prepare::sha256_file(std::filesystem::path(info.dli_fname));
    log(BackendLogLevel::Info, std::format("TensorRT 11.5 : bibliothèque chargée {}, SHA-256 {}",
                                           info.dli_fname, sha ? *sha : "illisible"));
    return sha && *sha == prepare::kCertifiedWheel115Sha;
  }();
  return authentic;
#else
  return false;
#endif
}

std::expected<void, Refusal> TensorRtBackend::certify_gmfss_fusion(const TrtEngine& engine,
                                                                   const std::stop_token& stop) const {
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS 11.5 : garde annulée");
  const auto inspector = engine.inspector_sha256();
  if (!inspector) return std::unexpected(inspector.error());
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS 11.5 : garde annulée");
  if (*inspector != "8220f07aeca185dd1d2d36c348d9b7c911c38e7e36d4f9e281937ae9461993b9")
    return refuse(RefusalCode::ModelMismatch, "GMFSS 11.5 : tactiques du plan certifié différentes");
  return {};
}

namespace {

constexpr char kGmfssCudaTag[] = "cuda-fixe-v1";
constexpr std::string_view kGmfssSplitTag = "ifnet115-full-f32-grid-fixe-v1-";
std::string_view split_grid_tag(GmfssSplitGridMode mode) {
  switch (mode) {
    case GmfssSplitGridMode::Combo14:
      return kGmfssSplitGridTag;
    case GmfssSplitGridMode::Mixed:
      return kGmfssSplitGridMixedTag;
    case GmfssSplitGridMode::Fixed:
      return kGmfssSplitTag;
  }
  return {};
}
std::optional<GmfssSplitGridMode> split_grid_mode(std::string_view tag) {
  for (auto mode : {GmfssSplitGridMode::Combo14, GmfssSplitGridMode::Mixed, GmfssSplitGridMode::Fixed})
    if (tag.starts_with(split_grid_tag(mode))) return mode;
  return std::nullopt;
}

ModelSpec fusion_spec(const std::filesystem::path& manifest_path,
                      const prepare::GmfssFusedManifest& manifest) {
  return {.id = core::to_utf8(manifest_path.stem()),
          .onnx_path = manifest_path.parent_path() / core::path_from_utf8(manifest.pieces[0]),
          .sha256 = manifest.digests[0],
          .precision = TensorType::F16,
          .tuned = false};
}

std::expected<prepare::GmfssFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("GMFSS natif : {} illisible", core::to_utf8(path)));
  return prepare::parse_gmfss_manifest(text);
}

// Le GridNet lu dans la fusion entière que nomme le manifeste, vérifiée par son empreinte.
std::expected<prepare::GmfssGrid, Refusal> native_grid(const std::filesystem::path& manifest_path,
                                                       bool folded_tail, bool exact = false) {
  auto manifest = read_manifest(manifest_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto bytes =
      prepare::read_gmfss_piece(manifest_path.parent_path(), manifest->pieces[0], manifest->digests[0]);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  if (exact) {
    prepare::Sha256 sha;
    sha.update(*bytes);
    if (sha.hex() != prepare::kGmfssFusion1080T2Sha)
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : GridNet source modifié");
  }
  auto grid = prepare::gmfss_grid(*bytes);
  // Le graphe de models-interp-1, préparé pour 1920 × 1152 par la dérivation t2. La queue composée
  // a été vérifiée sur cette version, y compris le PixelShuffle et les deux convolutions.
  if (folded_tail && grid && manifest->digests[0] == prepare::kGmfssFusion1080T2Sha) {
    prepare::Sha256 sha;
    sha.update(*bytes);
    grid->folded_tail_verified = sha.hex() == prepare::kGmfssFusion1080T2Sha;
  }
  return grid;
}

std::expected<std::array<RifeNativePiece, 4>, Refusal> native_ifnet(
    const std::filesystem::path& manifest_path) {
  auto manifest = read_manifest(manifest_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto bytes =
      prepare::read_gmfss_piece(manifest_path.parent_path(), manifest->pieces[1], manifest->digests[1]);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto layers = prepare::gmfss_ifnet_blocks(*bytes, manifest->height, manifest->width);
  if (!layers) return std::unexpected(std::move(layers.error()));
  std::array<RifeNativePiece, 4> pieces;
  for (std::size_t k = 0; k < pieces.size(); ++k) {
    for (prepare::RifeNativeLayer& layer : (*layers)[k]) {
      pieces[k].push_back({.transposed = layer.transposed,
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

std::expected<std::unique_ptr<GmfssFusedEngine>, Refusal> load_direct_fusion(
    const std::filesystem::path& path, const GmfssFusedKey& key, bool splats) {
  auto manifest = read_manifest(path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key.height != manifest->height || key.width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "Fusion GMFSS CUDA : taille de l'artefact incohérente");
  auto grid = native_grid(path, false);
  if (!grid) return std::unexpected(std::move(grid.error()));
  auto ifnet = native_ifnet(path);
  if (!ifnet) return std::unexpected(std::move(ifnet.error()));
  gmfss_trial::Scratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "Fusion GMFSS CUDA : voie de chargement");
      !ok)
    return std::unexpected(std::move(ok.error()));
  return GmfssFusedEngine::load_direct(*grid, *ifnet, manifest->height, manifest->width, loading.stream,
                                       splats);
}

}  // namespace

std::expected<std::vector<std::string>, Refusal> TensorRtBackend::build_gmfss_pieces(
    const std::filesystem::path& dir, std::span<const std::string> pieces,
    std::span<const std::string> digests, int h, int w, const prepare::GmfssPairCut* cut,
    Progress& progress) {
  const bool pair = cut != nullptr;
  const Shape shape =
      pair ? Shape{.dims = {1, 6, 2 * std::int64_t{h}, 2 * std::int64_t{w}}} : Shape{.dims = {1, 3, h, w}};
  const ShapeSet shapes{.min = shape, .opt = shape, .max = shape};
  std::vector<std::string> engines;
  const std::size_t count = pieces.size();
  if (count != 2 || digests.size() != count)
    return refuse(RefusalCode::GraphInvalid, "GMFSS natif : empreintes du manifeste");
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx = dir / core::path_from_utf8(pieces[i]);
    auto sha = prepare::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    if (*sha != digests[i])
      return refuse(RefusalCode::ModelUnreadable, std::format("GMFSS natif : {} a changé", pieces[i]));
    // Le premier morceau (le graphe entier) comme le lecteur le construit sans le natif (sans pavage L2 ni
    // niveau 5, gpu::ModelSpec::tuned) : la même clé, le moteur déjà construit est repris.
    const ModelSpec piece{.id = core::to_utf8(onnx.stem()),
                          .onnx_path = onnx,
                          .sha256 = *sha,
                          .precision = TensorType::F16,
                          .tuned = !pair && i != 0};
    auto config = trtexec_config(piece.sha256);
    const bool certified = prepare::gmfss_fusion_requires_certified(piece, config, shapes);
    if (certified) {
      if (!prepare::certified_115_raw_identity(config) || !certified_runtime_wheel())
        return refuse(RefusalCode::ModelMismatch, "GMFSS 11.5 : pile certifiée absente");
      config = prepare::gmfss_certified_config(std::move(config));
    }
    const prepare::EngineCheck check =
        [&](const std::filesystem::path& engine) -> std::expected<void, Refusal> {
      if (certified) {
        if (auto size = prepare::gmfss_certified_plan_size(engine); !size) return size;
      }
      if (auto ok = bind(); !ok) return ok;
      auto loaded = TrtEngine::load(*runtime_, engine);
      if (!loaded) return std::unexpected(std::move(loaded.error()));
      auto contract = pair ? GmfssPairEngine::check_piece(**loaded, h, w, i == 0 ? nullptr : cut)
                           : GmfssFusedEngine::check_piece(**loaded, h, w, i != 0);
      if (!contract)
        return refuse(RefusalCode::ModelMismatch,
                      "GMFSS : contrat du plan préconstruit différent : " + contract.error().detail);
      if (auto source = check_plan_source(**loaded, piece, config.input_name, shapes); !source) return source;
      return certified ? certify_gmfss_fusion(**loaded, progress.stop) : std::expected<void, Refusal>{};
    };
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("GMFSS natif {}/{} : {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    const prepare::TrtexecBuilder builder(config, check, check);
    auto built = builder.build(piece, shapes, part);
    if (!built) return std::unexpected(std::move(built.error()));
    engines.push_back(core::to_utf8(built->path.filename()));
  }
  return engines;
}

std::expected<Artifact, Refusal> TensorRtBackend::build_gmfss_fused(const ModelSpec& model,
                                                                    const ShapeSet& shapes,
                                                                    Progress& progress) {
  auto manifest = read_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  // L'étage demande la forme de half0, celle de la fusion entière.
  const Shape expected{.dims = {1, 3, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("GMFSS natif : forme fixe 1×3×{}×{} attendue, demandée {}", h, w, shape_text(shapes)));
  // L'IFNet, un RIFE à GridSample (4.26 par ifnet_rife.py, celui d'union par export_gmfss.py), prend les
  // réglages de RIFE.
  if (rife_cuda_direct_) {
    const GmfssFusedKey direct{.height = h, .width = w, .engines = {kGmfssCudaTag, model.sha256}};
    return Artifact{.cache_key = gmfss_fused_artifact_key(direct), .path = model.onnx_path};
  }
  const auto source = fusion_spec(model.onnx_path, *manifest);
  auto config = trtexec_config(source.sha256);
  if (gmfss_native_ && gmfss_split_certificate_available() &&
      prepare::gmfss_fusion_requires_certified(source, config, shapes)) {
    const auto attempt = [&]() -> std::expected<Artifact, Refusal> {
      if (!prepare::certified_115_raw_identity(config) || !certified_runtime_wheel())
        return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : pile 11.5 certifiée absente");
      config = prepare::gmfss_split115_config(std::move(config));
      auto ifnet = prepare::derive_gmfss_ifnet115(model.onnx_path, *manifest);
      if (!ifnet) return std::unexpected(std::move(ifnet.error()));
      const ModelSpec piece{.id = core::to_utf8(ifnet->stem()),
                            .onnx_path = *ifnet,
                            .sha256 = std::string(prepare::kGmfssIfnet115Sha),
                            .precision = TensorType::F16,
                            .tuned = false};
      const bool fast_available = driver_version_ == kGmfssSplitGridDriver;
      const bool combo_available = fast_available && gmfss_folded_tail_;
      auto grid = native_grid(model.onnx_path, combo_available, true);
      if (!grid) return std::unexpected(std::move(grid.error()));
      const bool folded_qualified = grid->folded_tail_verified;
      std::string validated_sha;
      auto validated_mode = GmfssSplitGridMode::Fixed;
      const auto certify = [&](const std::filesystem::path& plan,
                               GmfssSplitGridMode grid_mode) -> std::expected<void, Refusal> {
        if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS : garde annulée");
        if (auto size = prepare::gmfss_split115_plan_size(plan); !size) return size;
        if (auto ok = bind(); !ok) return ok;
        auto loaded = TrtEngine::load_attested(*runtime_, plan, {});
        if (!loaded) return std::unexpected(std::move(loaded.error()));
        if (auto ok = check_plan_source(*loaded->first, piece, config.input_name, shapes); !ok) return ok;
        auto inspector = loaded->first->inspector_sha256();
        if (!inspector) return std::unexpected(std::move(inspector.error()));
        gmfss_trial::Scratch loading;
        if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                                 "GMFSS séparé : chargement de garde");
            !ok)
          return ok;
        grid->folded_tail_verified = grid_mode == GmfssSplitGridMode::Combo14 && folded_qualified;
        auto split =
            GmfssFusedEngine::load_split115(std::move(loaded->first), *grid, loading.stream, grid_mode);
        auto drained = drain_trial(loading.stream, "GMFSS séparé : fin de chargement");
        auto ready = fused_trial::finish_outcome(std::move(split), std::move(drained));
        if (!ready) return std::unexpected(std::move(ready.error()));
        auto quality = certify_gmfss_split115(**ready, progress.stop);
        if (!quality) return std::unexpected(std::move(quality.error()));
        auto sha = prepare::sha256_file(plan);
        if (!sha) return std::unexpected(std::move(sha.error()));
        if (*sha != loaded->second)
          return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : plan modifié pendant la garde");
        validated_sha = std::move(loaded->second);
        validated_mode = grid_mode;
        log(BackendLogLevel::Info,
            std::format("GMFSS séparé : garde autonome admise RGB {:.3f}/{:.3f}/{:.3f} dB, max {:.6g}, "
                        "p99 {:.6g}, Inspector {}, GridNet {}",
                        quality->psnr[0], quality->psnr[1], quality->psnr[2], quality->maximum, quality->p99,
                        *inspector, gmfss_split_grid_name(grid_mode)));
        return {};
      };
      const prepare::EngineCheck check =
          [&](const std::filesystem::path& plan) -> std::expected<void, Refusal> {
        if (fast_available) {
          for (auto mode : {GmfssSplitGridMode::Combo14, GmfssSplitGridMode::Mixed}) {
            if (mode == GmfssSplitGridMode::Combo14 && !combo_available) continue;
            auto fast = certify(plan, mode);
            if (fast || fused_trial::fatal(fast.error().code)) return fast;
            log(BackendLogLevel::Warn, std::format("GMFSS séparé {} non admis, précision suivante : {}",
                                                   gmfss_split_grid_name(mode), fast.error().detail));
          }
        } else {
          log(BackendLogLevel::Info, std::format("GMFSS séparé : ABI pilote CUDA {} hors recette rapide {}",
                                                 driver_version_, kGmfssSplitGridDriver));
        }
        return certify(plan, GmfssSplitGridMode::Fixed);
      };
      const prepare::TrtexecBuilder builder(config, check, check);
      auto built = builder.build(piece, shapes, progress);
      if (!built) return std::unexpected(std::move(built.error()));
      auto sha = prepare::sha256_file(built->path);
      if (!sha || validated_sha.empty() || *sha != validated_sha)
        return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : plan différent après garde");
      const GmfssFusedKey key{.height = h,
                              .width = w,
                              .engines = {std::string(split_grid_tag(validated_mode)) + validated_sha,
                                          core::to_utf8(built->path.filename())}};
      return Artifact{.cache_key = gmfss_fused_artifact_key(key), .path = model.onnx_path};
    };
    auto split = attempt();
    if (split || fused_trial::fatal(split.error().code)) return split;
    log(BackendLogLevel::Warn, "GMFSS séparé refusé, repli historique : " + split.error().detail);
  }
  auto engines = build_gmfss_pieces(model.onnx_path.parent_path(), manifest->pieces, manifest->digests, h, w,
                                    nullptr, progress);
  if (!engines) return std::unexpected(std::move(engines.error()));
  const GmfssFusedKey key{.height = h, .width = w, .engines = std::move(*engines)};
  return Artifact{.cache_key = gmfss_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_gmfss_fused(const Artifact& artifact) {
  const std::optional<GmfssFusedKey> key = gmfss_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "GMFSS natif : clé d'artefact illisible");
  const bool splats = gmfss_direct_splats_ && properties_.major == 8 && properties_.minor == 9 &&
                      key->height == 576 && key->width == 960;
  if (key->engines[0] == kGmfssCudaTag) {
    const auto started = std::chrono::steady_clock::now();
    auto direct = load_direct_fusion(artifact.path, *key, splats);
    if (!direct) return std::unexpected(std::move(direct.error()));
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    log(BackendLogLevel::Info,
        std::format("GMFSS CUDA direct : fusion, {:.3f} ms, splats directs {}, queue FP32 {}", ms, splats,
                    (*direct)->direct_tail()));
    return std::unique_ptr<Engine>(std::move(*direct));
  }
  if (auto grid_mode = split_grid_mode(key->engines[0])) {
    const bool fast_grid = *grid_mode != GmfssSplitGridMode::Fixed;
    auto manifest = read_manifest(artifact.path);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    const auto model = fusion_spec(artifact.path, *manifest);
    const Shape shape{.dims = {1, 3, key->height, key->width}};
    const ShapeSet shapes{.min = shape, .opt = shape, .max = shape};
    auto config = trtexec_config(model.sha256);
    if (!gmfss_split_certificate_available() || !gmfss_native_ || rife_cuda_direct_ ||
        (*grid_mode == GmfssSplitGridMode::Combo14 && !gmfss_folded_tail_) ||
        key->height != manifest->height || key->width != manifest->width ||
        !prepare::gmfss_fusion_requires_certified(model, config, shapes) ||
        !prepare::certified_115_raw_identity(config) || !certified_runtime_wheel() ||
        (fast_grid && driver_version_ != kGmfssSplitGridDriver))
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : artefact hors périmètre");
    const auto plan = cache_dir_ / core::path_from_utf8(key->engines[1]);
    const auto tag = split_grid_tag(*grid_mode);
    const std::string_view expected = std::string_view(key->engines[0]).substr(tag.size());
    if (auto size = prepare::gmfss_split115_plan_size(plan); !size)
      return std::unexpected(std::move(size.error()));
    if (!prepare::is_sha256_hex(expected))
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : plan différent du plan gardé");
    auto grid = native_grid(artifact.path, *grid_mode == GmfssSplitGridMode::Combo14, true);
    if (!grid) return std::unexpected(std::move(grid.error()));
    auto ifnet = TrtEngine::load_attested(*runtime_, plan, expected, arena());
    if (!ifnet) return std::unexpected(std::move(ifnet.error()));
    gmfss_trial::Scratch loading;
    if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                             "GMFSS séparé : chargement");
        !ok)
      return std::unexpected(std::move(ok.error()));
    auto split = GmfssFusedEngine::load_split115(std::move(ifnet->first), *grid, loading.stream, *grid_mode);
    auto drained = drain_trial(loading.stream, "GMFSS séparé : fin de chargement");
    auto ready = fused_trial::finish_outcome(std::move(split), std::move(drained));
    if (!ready) return std::unexpected(std::move(ready.error()));
    // Le même plan IFNet est partagé, mais le GridNet réinstancié doit lui-même franchir l'oracle.
    // La zone d'activation de l'interpolation n'est disponible pour cette garde qu'après drainage.
    if (auto ok = drain_trial_device("GMFSS séparé : zone d'activation avant garde"); !ok)
      return std::unexpected(std::move(ok.error()));
    auto quality = certify_gmfss_split115(**ready, {});
    if (!quality) return std::unexpected(std::move(quality.error()));
    (*ready)->forget_split_guard();
    auto current_sha = prepare::sha256_file(plan);
    if (!current_sha || *current_sha != ifnet->second)
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : plan modifié pendant le chargement");
    log(BackendLogLevel::Info,
        std::format("GMFSS séparé : garde de chargement {} admise RGB {:.3f}/{:.3f}/{:.3f} dB, max "
                    "{:.6g}, p99 {:.6g}",
                    gmfss_split_grid_name(*grid_mode), quality->psnr[0], quality->psnr[1], quality->psnr[2],
                    quality->maximum, quality->p99));
    log(BackendLogLevel::Info,
        std::format("GMFSS séparé : IFNet TensorRT, GridNet CUDA {}, sans fusion entière",
                    gmfss_split_grid_name(*grid_mode)));
    return std::unique_ptr<Engine>(std::move(*ready));
  }
  auto engine = GmfssFusedEngine::load(*runtime_, cache_dir_, *key, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (gmfss_native_) {
    auto grid = native_grid(artifact.path, gmfss_folded_tail_);
    auto ifnet = native_ifnet(artifact.path);
    if (!ifnet) log(BackendLogLevel::Info, "GMFSS natif, IFNet : " + ifnet.error().detail);
    const auto try_layout = [&](bool direct) {
      if (!grid) return std::expected<std::vector<std::string>, Refusal>(std::unexpected(grid.error()));
      const auto hint = gmfss_trial::mix_hint_path(
          cache_dir_, properties_, driver_version_, runtime_version_, artifact.cache_key, artifact.path,
          key->engines, std::format("fusion|{}|{}|{}", direct, gmfss_folded_tail_, static_cast<bool>(ifnet)),
          kGmfssNativeMinDb);
      return (*engine)->try_native(*grid, arena(), kGmfssNativeMinDb, ifnet ? &*ifnet : nullptr, direct,
                                   hint);
    };
    auto kept = try_layout(splats);
    if (splats && kept && !(*engine)->native()) {
      log(BackendLogLevel::Info, "GMFSS natif : projections directes écartées par l'essai de fusion");
      kept = try_layout(false);
    }
    // Un noyau fautif pendant l'essai perd le contexte CUDA : le chargement échoue au lieu de rendre une
    // fusion morte. Tout autre refus laisse la fusion à TensorRT, chargée et intacte.
    if (!kept && fused_trial::fatal(kept.error().code)) return std::unexpected(std::move(kept.error()));
    if (kept) {
      // Le réglage, chaque morceau, puis le verdict.
      for (std::size_t i = 0; i < kept->size(); ++i)
        log(i + 1 == kept->size() && !(*engine)->native() ? BackendLogLevel::Warn : BackendLogLevel::Info,
            (*kept)[i]);
    } else
      log(BackendLogLevel::Warn, "GMFSS natif refusé, TensorRT garde la fusion : " + kept.error().detail);
  }
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_gmfss_fused(GmfssFusedEngine& engine,
                                                                  std::span<const Tensor> inputs,
                                                                  std::span<Tensor> outputs,
                                                                  bool packed_features) {
  if (auto ok = bind(); !ok) return ok;
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) return ok;
  const Shape shape = outputs.empty() ? Shape{} : outputs[0].shape;
  const char* mode = engine.split115() && engine.split_grid_mode() == GmfssSplitGridMode::Combo14
                         ? "IFNet TRT, GridNet CUDA combo14"
                     : engine.split115() && engine.split_grid_mode() == GmfssSplitGridMode::Mixed
                         ? "IFNet TRT, GridNet CUDA mixte"
                     : engine.split115() ? "IFNet TRT, GridNet CUDA fixe"
                     : engine.direct()   ? (packed_features ? "CUDA direct, splats directs" : "CUDA direct")
                     : !engine.native()  ? "TensorRT"
                                         : (packed_features ? "native, splats directs" : "native");
  GpuTiming& timing = stage_named("GMFSS fusion {} {}×{}", mode, shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs, packed_features);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  return queued;
}

}  // namespace kirari::gpu::cuda
