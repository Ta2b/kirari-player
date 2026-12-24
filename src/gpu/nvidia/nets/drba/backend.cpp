// Fused DistilDRBA in the CUDA backend (kernels/spec/drba_fused.h): "building" a ".drbafused" manifest
// returns an artifact without building anything; "loading" reads the weights of the four pieces it names back
// into our kernels. A refusal here sends the chain to Vulkan (chain_setup.cpp): the original ONNX is never
// touched.
#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <format>
#include <string_view>
#include <system_error>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/nets/native_piece.h"
#include "onnx/drba_split.h"
#include "onnx/model_source.h"
#include "onnx/rife_native.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::string_view kCudaDirect = "distil-cuda-direct-v1";

std::expected<std::array<RifeNativePiece, 4>, Refusal> direct_recipe(const std::filesystem::path& artifact) {
  constexpr std::array input{3, 58, 109, 109};
  constexpr std::array output{16, 52, 52, 52};
  const auto manifest = onnx::load_drba_manifest(artifact);
  if (!manifest || manifest->pieces.size() != input.size())
    return refuse(RefusalCode::ShapeInvalid, "direct CUDA DistilDRBA: invalid manifest");
  std::array<RifeNativePiece, 4> result;
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto path = artifact.parent_path() / core::path_from_utf8(manifest->pieces[i]);
    auto bytes = onnx::read_onnx_bytes(path);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    // The structure of each piece (layers, input and output channels) is enough: a fingerprint of the bytes
    // broke as soon as the split rewrote the same graph differently (an onnx update).
    auto layers = onnx::rife_native_layers(*bytes);
    if (!layers || !onnx::rife_native_check(*layers, input[i], output[i]))
      return refuse(RefusalCode::GraphInvalid,
                    std::format("direct CUDA DistilDRBA: layers of piece {} incompatible", i));
    result[i] = native_piece(std::move(*layers));
  }
  return result;
}

std::expected<Artifact, Refusal> direct_artifact(const ModelSpec& model,
                                                 const onnx::DrbaFusedManifest& manifest,
                                                 const Progress& progress) {
  if (progress.stop.stop_requested())
    return refuse(RefusalCode::Cancelled, "direct CUDA DistilDRBA cancelled");
  const DrbaFusedKey key{.height = manifest.height,
                         .width = manifest.width,
                         .plan = manifest.plan,
                         .engines = std::vector<std::string>(4, std::string(kCudaDirect))};
  return Artifact{.cache_key = drba_fused_artifact_key(key), .path = model.onnx_path};
}

}  // namespace

std::expected<Artifact, Refusal> CudaBackend::build_drba_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                               Progress& progress) const {
  auto manifest = onnx::load_drba_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kDrbaFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: fixed shape 1×7×{}×{} (the manifest's) expected, "
                              "requested {}",
                              h, w, shape_text(shapes)));
  }
  return direct_artifact(model, *manifest, progress);
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_drba_fused(const Artifact& artifact) {
  const std::optional<DrbaFusedKey> key = drba_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused DistilDRBA: unreadable artifact key");
  if (!std::ranges::all_of(key->engines, [](const auto& e) { return e == kCudaDirect; }))
    return refuse(RefusalCode::FormatUnsupported, "DistilDRBA: artifact of a retired engine");
  auto recipe = direct_recipe(artifact.path);
  if (!recipe) return std::unexpected(std::move(recipe.error()));
  auto engine = DrbaFusedEngine::load(*key, *recipe, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("direct CUDA DistilDRBA loaded: {}×{}", key->width, key->height));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::cuda
