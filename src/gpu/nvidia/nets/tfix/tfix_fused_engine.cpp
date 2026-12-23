// Sections: The encoder; The window.
//
// Fused TemporalFix seen as two gpu::Engine (tfix_fused_engine.h): the loading of the native kernels, then
// the encoder queued kernel by kernel at each ingested frame, the window as a replayed CUDA graph.
#include "gpu/nvidia/nets/tfix/tfix_fused_engine.h"

#include <algorithm>
#include <array>
#include <format>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/tfix/blend.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/sched/trial.h"
#include "gpu/nvidia/tensor_access.h"
#include "onnx/onnx_cache.h"
#include "onnx/onnx_frames.h"

namespace kirari::gpu::cuda {
namespace {

// The names of the window's inputs, those of the encoder cache's graph
// (app/play/engines/temporal_fix_model.h).
constexpr std::string_view kInput = "input";
constexpr std::string_view kFeatures = "features";

// planes at the size of the frames that the player works on: at half size, the network's is half of it.
Shape working_shape(const TfixFusedKey& key, int planes) {
  const std::int64_t scale = key.half ? 2 : 1;
  return {.dims = {1, planes, scale * key.height, scale * key.width}};
}

Shape frame_shape(const TfixFusedKey& key) {
  return working_shape(key, kernels::kTfixImage);
}

Shape kept_shape(const TfixFusedKey& key) {
  return working_shape(key, kernels::tfix_packed_planes(key.height, key.width, key.half, true));
}

bool matches(const Tensor& t, const Shape& shape) {
  return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
}

}  // namespace

// --- The encoder ---

std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> TfixEncoderEngine::load_direct(
    const TfixFusedKey& key, const RifeNativePiece& piece, const std::shared_ptr<SharedActivations>& shared,
    ConvSums sums) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: activation area missing");
  if (key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: invalid encoder key");
  std::unique_ptr<TfixEncoderEngine> engine(new TfixEncoderEngine(key));
  std::string error;
  engine->net_ = TfixNativeNet::encoder(piece, key.height, key.width, sums, error);
  if (!engine->net_) return refuse(RefusalCode::FormatUnsupported, "direct CUDA TemporalFix: " + error);
  if (auto ok = shared->reserve(engine->work_bytes()); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

Shape TfixEncoderEngine::input_shape() const {
  return frame_shape(key_);
}

Shape TfixEncoderEngine::output_shape() const {
  return kept_shape(key_);
}

std::int64_t TfixEncoderEngine::image_bytes() const {
  const kernels::TfixDims planes{kernels::kTfixImage, key_.height, key_.width};
  return key_.half ? static_cast<std::int64_t>(
                         2U * kernels::tfix_align(static_cast<std::size_t>(planes.elements())))
                   : 0;
}

std::expected<void, Refusal> TfixEncoderEngine::enqueue(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        std::span<const Tensor> inputs,
                                                        std::span<const Tensor> outputs) {
  if (inputs.size() != 1 || outputs.size() != 1 || !matches(inputs[0], input_shape()) ||
      !matches(outputs[0], output_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused TemporalFix: encoder, input or output different from the engine");
  if (auto ok = arena->reserve(work_bytes()); !ok) return ok;
  const void* const rgb = tensor_address(inputs[0]);
  void* const buffer = tensor_address(outputs[0]);
  const tfix::Kept kept = tfix::kept_in(buffer, key_.height, key_.width);
  tfix::Frame frame;
  if (auto ok = cuda_check(frames_.find(buffer, frame), "fused TemporalFix: textures of a frame"); !ok)
    return ok;
  auto* const area = static_cast<std::byte*>(arena->data());
  void* const reduced = key_.half ? area : nullptr;
  if (auto ok = cuda_check(tfix::launch_image({.rgb = rgb,
                                               .planes = reduced,
                                               .height = key_.height,
                                               .width = key_.width,
                                               .texels = kept.image},
                                              stream),
                           "native TemporalFix: image");
      !ok)
    return ok;
  const void* encoded = nullptr;
  if (auto ok = cuda_check(net_->encode(stream, key_.half ? reduced : rgb, area + image_bytes(), encoded),
                           "native TemporalFix: encoder");
      !ok)
    return ok;
  return cuda_check(tfix::launch_levels(frame.image, encoded, kept, key_.height, key_.width, stream),
                    "native TemporalFix: reduced sizes");
}

// --- The window ---

TfixWindowEngine::TfixWindowEngine(const TfixFusedKey& key) : key_(key), frames_(key.height, key.width) {
  for (int r = 0; r < kernels::kTfixFrames; ++r) inputs_.push_back(onnx::frame_input_name(kInput, r));
  for (int r = 0; r < kernels::kTfixFrames; ++r) inputs_.push_back(onnx::feature_input_name(kFeatures, r));
}

Shape TfixWindowEngine::image_shape() const {
  return frame_shape(key_);
}

Shape TfixWindowEngine::packed_shape() const {
  return kept_shape(key_);
}

std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> TfixWindowEngine::load_direct(
    const TfixFusedKey& key, std::span<const RifeNativePiece> pieces,
    const std::shared_ptr<SharedActivations>& shared, ConvSums sums) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: activation area missing");
  if (!key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: invalid window key");
  if (pieces.size() != kernels::kTfixLevels + 1)
    return refuse(RefusalCode::FormatUnsupported,
                  "direct CUDA TemporalFix: three blocks and the confidence head expected");
  std::unique_ptr<TfixWindowEngine> engine(new TfixWindowEngine(key));
  std::string error;
  engine->net_ =
      TfixNativeNet::blocks(pieces.first(kernels::kTfixLevels), key.height, key.width, sums, error);
  if (!engine->net_) return refuse(RefusalCode::FormatUnsupported, "direct CUDA TemporalFix: " + error);
  cudaError_t made = cudaSuccess;
  engine->confidence_ = tfix::Confidence::create(pieces.back(), key.height, key.width, made);
  if (!engine->confidence_)
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("direct CUDA TemporalFix: confidence head: {}", cudaGetErrorString(made)));
  Card card;
  if (auto ok = cuda_check(read_card(card), "direct CUDA TemporalFix: card"); !ok)
    return std::unexpected(std::move(ok.error()));
  engine->sms_ = card.sms;
  engine->work_bytes_ = std::max(engine->net_->workspace_bytes(), engine->confidence_->workspace_bytes());
  engine->zone_bytes_ = static_cast<std::int64_t>(engine->zone(nullptr).bytes);
  if (auto ok = engine->try_out(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

// Windows of zeros through the whole chain: the fourteen inputs read the same two buffers.
std::expected<void, Refusal> TfixWindowEngine::try_out(const std::shared_ptr<SharedActivations>& shared) {
  const Shape image = image_shape(), packed = packed_shape();
  const auto bytes_of = [](const Shape& shape) {
    return static_cast<std::size_t>(shape.dims[1] * shape.dims[2] * shape.dims[3]) * 2U;
  };
  const std::array bytes{bytes_of(image), bytes_of(packed), bytes_of(image)};
  return trial_on_zeros(
      "fused TemporalFix", bytes,
      [&](cudaStream_t stream, std::span<void* const> buffers) {
        const auto tensor = [&](const Shape& shape, std::size_t i) {
          return Tensor{.type = TensorType::F16,
                        .shape = shape,
                        .handle = reinterpret_cast<std::uintptr_t>(buffers[i]),
                        .offset = 0};
        };
        std::vector<Tensor> inputs(kernels::kTfixFrames, tensor(image, 0));
        inputs.insert(inputs.end(), kernels::kTfixFrames, tensor(packed, 1));
        const Tensor out = tensor(image, 2);
        return enqueue(stream, shared, inputs, std::span(&out, 1));
      },
      [this] {
        graphs_.clear();
        static_cast<void>(graphs_.take_notice());
        frames_.forget();
      });
}

std::expected<void, Refusal> TfixWindowEngine::chain(cudaStream_t stream, const TfixShape& shape,
                                                     void* workspace) const {
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    if (auto ok = cuda_check(net_->block(stream, b, shape, workspace), "native TemporalFix: block"); !ok)
      return ok;
  }
  const tfix::LastFlow flow = shape.last_flow();
  if (auto ok = cuda_check(confidence_->run(stream, shape.table, flow, shape.confidence, workspace),
                           "native TemporalFix: confidence");
      !ok)
    return ok;
  return cuda_check(
      tfix::launch_blend(
          {.table = shape.table, .flow = flow, .confidence = shape.confidence, .half = key_.half}, sms_,
          stream),
      "native TemporalFix: blend");
}

std::expected<void, Refusal> TfixWindowEngine::enqueue(cudaStream_t stream,
                                                       const std::shared_ptr<SharedActivations>& arena,
                                                       std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs) {
  const auto frames = static_cast<std::size_t>(kernels::kTfixFrames);
  if (inputs.size() != 2 * frames || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid,
                  "fused TemporalFix: number of inputs or outputs different from the engine");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (!matches(inputs[i], i < frames ? image_shape() : packed_shape()))
      return refuse(
          RefusalCode::ShapeInvalid,
          std::format("fused TemporalFix: input {} of a shape or type different from the engine", i));
  }
  if (!matches(outputs[0], image_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused TemporalFix: output of a shape or type different from the engine");
  tfix::Table table;
  for (std::size_t r = 0; r < frames; ++r) {
    if (auto ok = cuda_check(frames_.find(tensor_address(inputs[frames + r]), table.frames[r]),
                             "fused TemporalFix: textures of a frame");
        !ok)
      return ok;
  }
  table.rgb = tensor_address(inputs[kernels::kTfixCenter]);
  table.out = tensor_address(outputs[0]);

  if (auto ok = arena->reserve(work_bytes_ + zone_bytes_); !ok) return ok;
  if (arena != area_ || arena->generation() != area_generation_) {
    area_ = arena;
    area_generation_ = arena->generation();
    graphs_.clear();  // captured on another address
  }
  void* const workspace = arena->data();
  const TfixZone zone = this->zone(static_cast<std::byte*>(workspace) + work_bytes_);
  // Copied on the stream before the chain: outside the graph, which reads it.
  if (auto ok = cuda_check(cudaMemcpyAsync(zone.table, &table, sizeof(table), cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync (table TemporalFix)");
      !ok)
    return ok;
  const FusedGraphs::Key key{reinterpret_cast<std::uintptr_t>(workspace),
                             static_cast<std::uintptr_t>(arena->generation()),
                             0,
                             0,
                             0,
                             0,
                             0};
  return graphs_.launch(stream, key, [&] { return chain(stream, zone.shape, workspace); });
}

}  // namespace kirari::gpu::cuda
