// La paire de GMFSS au FeatureNet et au MetricNet natifs dans le backend TensorRT
// (prepare/gmfss_pair_split.h, docs/moteurs.md) : « construire » un manifeste « .gmfsspair » lance
// trtexec sur la paire entière (le même moteur que sans le natif, repris du cache) et sur son flot ;
// « charger » les charge ensemble et, sous --gmfss-native, essaie les réseaux natifs contre la paire entière.
// Tout refus du natif laisse la paire à TensorRT.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "gpu/nvidia/verdict/gmfss_trial.h"
#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_pair_native.h"
#include "prepare/gmfss_pair_split.h"

namespace kirari::gpu::cuda {
namespace {

constexpr char kGmfssCudaTag[] = "cuda-fixe-v1";

std::expected<prepare::GmfssPairManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("GMFSS natif : {} illisible", core::to_utf8(path)));
  return prepare::parse_gmfss_pair_manifest(text);
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_gmfss_pair(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
                                                                   Progress& progress) {
  auto manifest = read_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  // L'étage demande la forme de frames : les deux images au double de la fusion.
  const Shape expected{.dims = {1, 6, 2 * std::int64_t{h}, 2 * std::int64_t{w}}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("GMFSS natif : forme fixe 1×6×{}×{} attendue, demandée {}", 2 * h, 2 * w,
                              shape_text(shapes)));
  // La paire entière comme le lecteur la construit sans le natif (sans pavage L2 ni niveau 5) : la même clé,
  // le moteur déjà construit est repris ; le flot de même.
  if (manifest->motion_height > 0 && !rife_cuda_direct_)
    return refuse(RefusalCode::FormatUnsupported, "GMFSS : mouvement réduit seulement en CUDA natif direct");
  if (rife_cuda_direct_) {
    const GmfssFusedKey direct{.height = h, .width = w, .engines = {kGmfssCudaTag, model.sha256}};
    return Artifact{.cache_key = gmfss_pair_artifact_key(direct), .path = model.onnx_path};
  }
  auto engines = build_gmfss_pieces(model.onnx_path.parent_path(), manifest->pieces, manifest->digests, h, w,
                                    &manifest->cut, progress);
  if (!engines) return std::unexpected(std::move(engines.error()));
  const GmfssFusedKey key{.height = h, .width = w, .engines = std::move(*engines)};
  return Artifact{.cache_key = gmfss_pair_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_gmfss_pair(const Artifact& artifact) {
  const std::optional<GmfssFusedKey> key = gmfss_pair_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "GMFSS natif : clé d'artefact illisible");
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key->engines[0] == kGmfssCudaTag) {
    const auto started = std::chrono::steady_clock::now();
    if (key->height != manifest->height || key->width != manifest->width)
      return refuse(RefusalCode::ShapeInvalid, "Paire GMFSS CUDA : taille de l'artefact incohérente");
    auto bytes =
        prepare::read_gmfss_piece(artifact.path.parent_path(), manifest->pieces[0], manifest->digests[0]);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    auto nets = prepare::gmfss_pair_nets(*bytes);
    if (!nets) return std::unexpected(std::move(nets.error()));
    gmfss_trial::Scratch loading;
    if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                             "Paire GMFSS CUDA : voie de chargement");
        !ok)
      return std::unexpected(std::move(ok.error()));
    auto direct = GmfssPairEngine::load_direct(*bytes, *nets, manifest->height, manifest->width,
                                               loading.stream, gmfss_feature_reuse_, gmflow_fast_,
                                               manifest->motion_height, manifest->motion_width);
    if (!direct) return std::unexpected(std::move(direct.error()));
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    log(BackendLogLevel::Info, manifest->motion_height > 0
                                   ? std::format("GMFSS CUDA direct : paire, mouvement en {}x{}, {:.3f} ms",
                                                 manifest->motion_width, manifest->motion_height, ms)
                                   : std::format("GMFSS CUDA direct : paire, {:.3f} ms", ms));
    return std::unique_ptr<Engine>(std::move(*direct));
  }
  if (manifest->motion_height > 0)
    return refuse(RefusalCode::FormatUnsupported, "GMFSS : mouvement réduit seulement en CUDA natif direct");
  auto engine =
      GmfssPairEngine::load(*runtime_, cache_dir_, *key, manifest->cut, arena(), gmfss_feature_reuse_);
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (gmfss_native_) {
    // Les poids du FeatureNet et du MetricNet, lus dans la paire FP16 que nomme le manifeste.
    auto bytes =
        prepare::read_gmfss_piece(artifact.path.parent_path(), manifest->pieces[0], manifest->digests[0]);
    auto nets =
        bytes ? prepare::gmfss_pair_nets(*bytes)
              : std::expected<prepare::GmfssPairNets, Refusal>(std::unexpected(std::move(bytes.error())));
    auto kept =
        nets ? (*engine)->try_native(
                   *nets, *bytes, arena(), kGmfssNativeMinDb, gmflow_fast_,
                   gmfss_trial::mix_hint_path(cache_dir_, properties_, driver_version_, runtime_version_,
                                              artifact.cache_key, artifact.path, key->engines,
                                              std::format("paire|{}|{}", gmflow_fast_, gmfss_feature_reuse_),
                                              kGmfssNativeMinDb))
             : std::expected<std::vector<std::string>, Refusal>(std::unexpected(std::move(nets.error())));
    // Comme pour la fusion : un contexte perdu fait échouer le chargement, tout autre refus garde TensorRT.
    if (!kept && fused_trial::fatal(kept.error().code)) return std::unexpected(std::move(kept.error()));
    if (kept) {
      for (std::size_t i = 0; i < kept->size(); ++i)
        log(i + 1 == kept->size() && !(*engine)->native() ? BackendLogLevel::Warn : BackendLogLevel::Info,
            (*kept)[i]);
    } else
      log(BackendLogLevel::Warn, "GMFSS natif refusé, TensorRT garde la paire : " + kept.error().detail);
  }
  (*engine)->drop_tensorrt();  // sans effet si TensorRT garde le réseau
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_gmfss_pair(GmfssPairEngine& engine,
                                                                 std::span<const Tensor> inputs,
                                                                 std::span<Tensor> outputs) {
  const std::span<const Tensor> reuse = engine.take_right_features();
  if (auto ok = bind(); !ok) return ok;
  const std::shared_ptr<SharedActivations>& zone = arena();
  std::array<Tensor, 1 + prepare::kGmfssFeatureLevels> reads;
  std::array<Tensor, GmfssPairEngine::kOutputs> writes;
  std::span<const Tensor> ordered = inputs;
  std::span<const Tensor> written = outputs;
  bool aliased = false;
  if (inputs.size() == 1 && !reuse.empty()) {
    reads[0] = inputs.front();
    std::ranges::copy(reuse, reads.begin() + 1);
    ordered = reads;
  }
  if (!reuse.empty() && outputs.size() == writes.size()) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (!engine.feature_already_bound(i, outputs[i], reuse)) writes[count++] = outputs[i];
    }
    aliased = count < outputs.size();
    written = std::span(writes).first(count);
  }
  if (auto ok = order_engine(&engine, ordered, written, false); !ok) return ok;
  const Shape shape = inputs.empty() ? Shape{} : inputs[0].shape;
  const char* mode = engine.direct()    ? (reuse.empty() ? "CUDA direct" : "CUDA direct, A reprise")
                     : !engine.native() ? "TensorRT"
                                        : (reuse.empty() ? "native" : "native, A reprise");
  const char* access = aliased ? " sans copie" : "";
  GpuTiming& timing = stage_named("GMFSS paire {}{} {}×{}", mode, access, shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs, reuse);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, "GMFSS paire : " + notice);
  return queued;
}

}  // namespace kirari::gpu::cuda
