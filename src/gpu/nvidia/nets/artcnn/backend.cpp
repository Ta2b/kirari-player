// ArtCNN natif dans le backend TensorRT (nets/artcnn/engine.h) : la copie « .artcnn » de l'ONNX à la place
// d'un moteur construit par trtexec. Tout refus ici fait reprendre la chaîne sur TensorRT FP16
// (chain_setup.cpp, load_span) : l'ONNX d'origine n'est jamais touché.
#include <format>
#include <memory>
#include <utility>

#include "gpu/nvidia/nets/artcnn/engine.h"
#include "gpu/nvidia/sched/span_timing.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "gpu/span_fp8/package.h"
#include "prepare/artcnn_native.h"

namespace kirari::gpu::cuda {

std::expected<Artifact, Refusal> TensorRtBackend::build_artcnn(const ModelSpec& model,
                                                               const ShapeSet& shapes) {
  // Les mma des noyaux de convolution : Turing (sm 7.5) et après, les architectures de la construction.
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
  // Un graphe qui n'est pas ArtCNN se refuse ici, avant tout envoi sur l'appareil.
  if (auto parsed = prepare::artcnn_native(*bytes); !parsed)
    return std::unexpected(std::move(parsed.error()));
  return Artifact{.cache_key = artcnn_artifact_key(span_fp8::crc32(*bytes), static_cast<int>(shape.dims[2]),
                                                   static_cast<int>(shape.dims[3])),
                  .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_artcnn(const Artifact& artifact) {
  const std::optional<Shape> shape = artcnn_artifact_shape(artifact.cache_key);
  const std::optional<std::uint32_t> crc = artcnn_artifact_crc(artifact.cache_key);
  if (!shape || !crc) return refuse(RefusalCode::GraphInvalid, "ArtCNN natif : clé d'artefact illisible");
  auto engine = ArtcnnEngine::load(artifact.path, *crc, static_cast<int>(shape->dims[2]),
                                   static_cast<int>(shape->dims[3]), arena());
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("ArtCNN natif chargé : {}×{}, {} canaux, sortie de la carte à {:.1f} dB du calcul du "
                  "processeur, au chargement",
                  shape->dims[3], shape->dims[2], (*engine)->channels(), (*engine)->check_db()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_artcnn(ArtcnnEngine& engine,
                                                             std::span<const Tensor> inputs,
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
