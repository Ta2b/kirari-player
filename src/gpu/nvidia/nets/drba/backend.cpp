// Fused DistilDRBA in the CUDA backend (kernels/spec/drba_fused.h): "building" a ".drbafused" manifest
// returns an artifact without building anything; "loading" reads the weights of the four pieces it names back
// into our kernels. A refusal here sends the chain to Vulkan (chain_setup.cpp): the original ONNX is never
// touched.
#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <string_view>
#include <system_error>

#include "core/utf8_path.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/tuned_device.h"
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
    for (auto& layer : *layers) {
      result[i].push_back({.transposed = layer.transposed,
                           .cin = layer.cin,
                           .cout = layer.cout,
                           .stride = layer.stride,
                           .weights = std::move(layer.weights),
                           .bias = std::move(layer.bias),
                           .slope = std::move(layer.slope),
                           .scale = std::move(layer.scale)});
    }
  }
  return result;
}

// The eight residual Convs of block 2 that the dedicated kernels run as a vertical Winograd F(2,3)
// (nets/drba/tail.cuh): input transform and transformed weights in f16, sums in f16 unless precision is asked
// for.
constexpr std::uint32_t kTailF16Layers = 8;

std::expected<Artifact, Refusal> direct_artifact(const ModelSpec& model,
                                                 const onnx::DrbaFusedManifest& manifest,
                                                 const Progress& progress) {
  if (progress.stop.stop_requested())
    return refuse(RefusalCode::Cancelled, "direct CUDA DistilDRBA cancelled");
  const DrbaFusedKey key{.height = manifest.height,
                         .width = manifest.width,
                         .plan = manifest.plan,
                         .engines = std::vector<std::string>(4, std::string(kCudaDirect))};
  Artifact artifact{.cache_key = drba_fused_artifact_key(key), .path = model.onnx_path};
  // A precision given up for speed, announced with precision asked for too: the f32 sums keep the f16
  // transforms, two more roundings than a direct convolution. Neither the loss against a direct f32
  // convolution nor the gain is measured under CUDA yet (docs/engines.md).
  if (DrbaFusedEngine::dedicated(key)) artifact.reduced = {.layers = kTailF16Layers};
  return artifact;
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
  // reserved path: drba_dedicated_glue
  auto engine =
      DrbaFusedEngine::load_cuda(*key, arena(), *recipe, tuned_card(properties_), strict_precision_);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("direct CUDA DistilDRBA loaded: {}×{}, {}", key->width, key->height,
                  (*engine)->generic() ? "shared convolution engine"
                  : strict_precision_  ? "kernels dedicated to 1920×1088, block 2 in f32 sums with f16 "
                                         "Winograd transforms (loss not measured)"
                                       : "kernels dedicated to 1920×1088, block 2 in f16 sums (loss and "
                                         "gain not measured)"));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> CudaBackend::enqueue_drba_fused(DrbaFusedEngine& engine,
                                                             std::span<const Tensor> inputs,
                                                             std::span<Tensor> outputs) {
  // A refusal before the chain does not leave this call's announcement to the next one: the next pair
  // rewrites the same pair01 and pair12 buffers.
  if (auto ok = bind(); !ok) {
    engine.drop_hint();
    return ok;
  }
  // The chain reads the inputs, writes the output, the activation zone and its own context.
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) {
    engine.drop_hint();
    return ok;
  }
  const Shape shape = engine.input_shape();
  GpuTiming& timing = stage_named("fused DistilDRBA engine {}×{}", shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  // On pair01, all the consumers of the time can read the scalar set by rife_time. An ordinary input keeps
  // its dense plane. Another chain that read the input would set the whole plane again (restore_rife_times),
  // which also removes the mark.
  const bool scalar_time =
      !inputs.empty() && std::ranges::find(stale_times_, inputs[0].handle + inputs[0].offset,
                                           &StaleTime::key) != stale_times_.end();
  auto queued = engine.enqueue(stream_, zone, inputs, outputs, scalar_time);
  if (queued) {
    note_rife_reader(inputs[0], true);
    note_rife_reader(inputs[1], true);  // input 12 only supplies RGB planes to the engine
  }
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn,
        std::format("fused DistilDRBA {}×{}: {}", shape.dims[3], shape.dims[2], notice));
  return queued;
}

}  // namespace kirari::gpu::cuda
