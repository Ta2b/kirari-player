// Native ArtCNN in the CUDA backend (nets/artcnn/engine.h): the ".artcnn" copy of the ONNX, read by our
// kernels. A refusal here lets the stage pass without it (chain_setup.cpp, load_span); the original ONNX is
// never touched.
#include "gpu/nvidia/backend.h"

#include <format>
#include <memory>
#include <utility>

#include "gpu/nvidia/nets/artcnn/engine.h"
#include "gpu/nvidia/nets/image_key.h"
#include "gpu/span_fp8/package.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::cuda {

std::expected<Artifact, Refusal> CudaBackend::build_artcnn(const ModelSpec& model, const ShapeSet& shapes) {
  // The mma of the convolution kernels: Turing (sm 7.5) and later, the build's architectures.
  if (properties_.major * 10 + properties_.minor < 75)
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("ArtCNN natif : {} (sm {}.{}) n'est pas pris", properties_.name,
                              properties_.major, properties_.minor));
  const Shape& shape = shapes.opt;
  if (!(shapes.min == shape) || !(shapes.max == shape) || shape.dims[0] != 1 || shape.dims[1] != 3 ||
      shape.dims[2] <= 0 || shape.dims[3] <= 0 || shape.dims[2] > kMaxTensorDim ||
      shape.dims[3] > kMaxTensorDim)
    return refuse(RefusalCode::ShapeInvalid, "ArtCNN natif : une forme fixe 1×3×H×W est attendue");
  auto bytes = read_artcnn(model.onnx_path);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  // A graph that is not ArtCNN is refused here, before anything is sent to the device.
  if (auto parsed = onnx::artcnn_native(*bytes); !parsed) return std::unexpected(std::move(parsed.error()));
  const ImageKey key{.crc = span_fp8::crc32(*bytes),
                     .height = static_cast<int>(shape.dims[2]),
                     .width = static_cast<int>(shape.dims[3])};
  return Artifact{.cache_key = format_image_key(kArtcnnKeyPrefix, key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_artcnn(const Artifact& artifact) {
  const std::optional<ImageKey> key = parse_image_key(kArtcnnKeyPrefix, artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "ArtCNN natif : clé d'artefact illisible");
  auto engine = ArtcnnEngine::load(artifact.path, key->crc, key->height, key->width, arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("ArtCNN natif chargé : {}×{}, {} canaux, sortie de la carte à {:.1f} dB du calcul du "
                  "processeur, au chargement",
                  key->width, key->height, (*engine)->channels(), (*engine)->check_db()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> CudaBackend::enqueue_artcnn(ArtcnnEngine& engine, std::span<const Tensor> inputs,
                                                         std::span<Tensor> outputs) {
  if (auto ok = bind(); !ok) return ok;
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) return ok;
  const Shape shape = engine.input_shape();
  GpuTiming& timing =
      stage_named("moteur ArtCNN natif {}×{}×{}", shape.dims[1], shape.dims[2], shape.dims[3]);
  role(Role::Upscale).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, zone, inputs, outputs);
  timing.end(stream_);
  role(Role::Upscale).end(stream_);
  if (!inputs.empty()) chain_span_->finish(inputs[0].handle, stream_);
  return queued;
}

}  // namespace kirari::gpu::cuda
