// La fusion de GMFSS dans le backend CUDA (prepare/gmfss_fused.h, docs/moteurs.md) : « construire » un
// manifeste « .gmfssfused » rend un artefact sans rien construire ; « charger » relit le GridNet et l'IFNet
// de la fusion entière qu'il nomme dans nos noyaux. Un refus ici fait passer GMFSS sur Vulkan.
#include <chrono>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_native.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda {

namespace {

constexpr char kGmfssCudaTag[] = "cuda-fixe-v1";

std::expected<prepare::GmfssFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("GMFSS natif : {} illisible", core::to_utf8(path)));
  return prepare::parse_gmfss_manifest(text);
}

// Le GridNet lu dans la fusion entière que nomme le manifeste, vérifiée par son empreinte.
std::expected<prepare::GmfssGrid, Refusal> native_grid(const std::filesystem::path& manifest_path) {
  auto manifest = read_manifest(manifest_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto bytes =
      prepare::read_gmfss_piece(manifest_path.parent_path(), manifest->pieces[0], manifest->digests[0]);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto grid = prepare::gmfss_grid(*bytes);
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
  auto grid = native_grid(path);
  if (!grid) return std::unexpected(std::move(grid.error()));
  auto ifnet = native_ifnet(path);
  if (!ifnet) return std::unexpected(std::move(ifnet.error()));
  FusedScratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "Fusion GMFSS CUDA : voie de chargement");
      !ok)
    return std::unexpected(std::move(ok.error()));
  return GmfssFusedEngine::load_direct(*grid, *ifnet, manifest->height, manifest->width, loading.stream,
                                       splats);
}

}  // namespace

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
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS annulé");
  const GmfssFusedKey key{.height = h, .width = w, .engines = {kGmfssCudaTag, model.sha256}};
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
  return refuse(RefusalCode::FormatUnsupported, "GMFSS : artefact d'un moteur retiré");
}

std::expected<void, Refusal> TensorRtBackend::enqueue_gmfss_fused(GmfssFusedEngine& engine,
                                                                  std::span<const Tensor> inputs,
                                                                  std::span<Tensor> outputs,
                                                                  bool packed_features) {
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) return ok;
  const Shape shape = outputs.empty() ? Shape{} : outputs[0].shape;
  const char* mode = packed_features ? "CUDA direct, splats directs" : "CUDA direct";
  GpuTiming& timing = stage_named("GMFSS fusion {} {}×{}", mode, shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, inputs, outputs, packed_features);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, "GMFSS fusion : " + notice);
  return queued;
}

}  // namespace kirari::gpu::cuda
