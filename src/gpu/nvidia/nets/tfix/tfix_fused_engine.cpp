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
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/nets/tfix/tfix_window_chain.h"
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

int work(int net, bool half) {
  return half ? 2 * net : net;
}

bool matches(const Tensor& t, const Shape& shape) {
  return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
}

}  // namespace

// --- The encoder ---

std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> TfixEncoderEngine::load_direct(
    const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared, ConvSums sums) {
  if (key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: invalid encoder key");
  std::unique_ptr<TfixEncoderEngine> engine(new TfixEncoderEngine());
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  std::string error;
  engine->native_ = TfixNativeNet::create(pieces, key.height, key.width, sums, error);
  if (!engine->native_) return refuse(RefusalCode::FormatUnsupported, "direct CUDA TemporalFix: " + error);
  if (auto ok = shared->reserve(engine->native_->encoder_workspace_bytes()); !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

Shape TfixEncoderEngine::input_shape() const {
  return {.dims = {1, kernels::kTfixImage, work(height_, half_), work(width_, half_)}};
}

Shape TfixEncoderEngine::output_shape() const {
  return {.dims = {1, kernels::tfix_packed_planes(height_, width_, half_), work(height_, half_),
                   work(width_, half_)}};
}

std::expected<void, Refusal> TfixEncoderEngine::enqueue(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        std::span<const Tensor> inputs,
                                                        std::span<const Tensor> outputs) {
  if (inputs.size() != 1 || outputs.size() != 1 || !matches(inputs[0], input_shape()) ||
      !matches(outputs[0], output_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused TemporalFix: encoder, input or output different from the engine");
  const kernels::TfixPacked packed = kernels::tfix_packed(height_, width_, half_);
  const Tensor& rgb = inputs[0];
  const Tensor& out = outputs[0];
  void* const packed_ptr = tensor_address(out);
  Tensor image = rgb;
  if (half_) {
    if (auto ok = cuda_check(launch_tfix_pool(tensor_address(rgb), packed_ptr, height_, width_, stream),
                             "tfix_pool<<<>>>");
        !ok)
      return ok;
    image = fused_tensor(out.handle, out.offset + packed.image * 2U, kernels::kTfixImage, height_, width_);
  }
  const Tensor traits =
      fused_tensor(out.handle, out.offset + packed.traits * 2U, kernels::kTfixTraits, height_, width_);
  // The native kernels' activations at the bottom of the zone.
  const std::int64_t bytes = native_->encoder_workspace_bytes();
  if (arena->bytes() < bytes) {
    if (auto ok = arena->reserve(bytes); !ok) return ok;
  }
  arena->used(bytes);
  if (auto ok =
          cuda_check(native_->encode(stream, tensor_address(image), tensor_address(traits), arena->data()),
                     "native TemporalFix: encoder");
      !ok)
    return ok;
  return cuda_check(launch_tfix_pyramid(tensor_address(rgb), packed_ptr, height_, width_, half_, stream),
                    "tfix_pyramid<<<>>>");
}

// --- The window ---

TfixWindowEngine::~TfixWindowEngine() {
  if (zone_) zone_->drop_region(this);
}

Shape TfixWindowEngine::image_shape() const {
  return {.dims = {1, kernels::kTfixImage, work(height_, half_), work(width_, half_)}};
}

Shape TfixWindowEngine::packed_shape() const {
  return {.dims = {1, kernels::tfix_packed_planes(height_, width_, half_), work(height_, half_),
                   work(width_, half_)}};
}

std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> TfixWindowEngine::load_direct(
    const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared, ConvSums sums) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: activation area missing");
  if (!key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "direct CUDA TemporalFix: invalid window key");
  std::unique_ptr<TfixWindowEngine> engine(new TfixWindowEngine());
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  for (int r = 0; r < kernels::kTfixFrames; ++r) engine->inputs_.push_back(onnx::frame_input_name(kInput, r));
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    engine->inputs_.push_back(onnx::feature_input_name(kFeatures, r));
  std::string error;
  engine->native_ = TfixNativeNet::create(pieces, key.height, key.width, sums, error);
  if (!engine->native_) return refuse(RefusalCode::FormatUnsupported, "direct CUDA TemporalFix: " + error);
  // The zone reserves only what the plan's path reads (X1 and X2 reduced to their flow when their glue is
  // fused, the head's input at the stride the head reads).
  engine->compact_ = tfix_window_compact(*engine->native_);
  engine->layout_ = kernels::tfix_layout(key.height, key.width, key.half, true, 0, engine->compact_);
  // The kernels' work zone below the window's buffers.
  engine->own_activation_ = engine->native_->workspace_bytes();
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->warm_up(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

// Windows of zeros through the whole chain: the fourteen inputs read the same two buffers.
std::expected<void, Refusal> TfixWindowEngine::warm_up(const std::shared_ptr<SharedActivations>& shared) {
  const Shape image = image_shape();
  const Shape packed = packed_shape();
  const auto plane =
      static_cast<std::size_t>(work(height_, half_)) * static_cast<std::size_t>(work(width_, half_)) * 2U;
  const std::size_t image_bytes = static_cast<std::size_t>(image.dims[1]) * plane;
  const std::array bytes{image_bytes, static_cast<std::size_t>(packed.dims[1]) * plane, image_bytes};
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
      });
}

std::string TfixWindowEngine::layout_note() const {
  return compact_.flow2 ? "" : ", block 2 flow interleaved (glue or head not fused)";
}

std::size_t TfixWindowEngine::scratch_offset_for(SharedActivations& zone) {
  return static_cast<std::size_t>(
      zone.region_offset(this, own_activation_, static_cast<std::int64_t>(layout_.bytes())));
}

std::expected<void, Refusal> TfixWindowEngine::follow_zone(const std::shared_ptr<SharedActivations>& arena) {
  const std::size_t offset = scratch_offset_for(*arena);
  const auto needed = static_cast<std::int64_t>(offset + layout_.bytes());
  if (arena == zone_ && offset == scratch_offset_ && arena->bytes() >= needed &&
      zone_generation_ == arena->generation())
    return {};
  scratch_offset_ = offset;
  return use_zone(arena);
}

std::expected<void, Refusal> TfixWindowEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes());
  if (auto ok = zone->reserve_region(this, zone == zone_, needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // captured on another address
  return {};
}

std::expected<void, Refusal> TfixWindowEngine::run(cudaStream_t stream,
                                                   const std::shared_ptr<SharedActivations>& arena) {
  void* const base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const TfixShape shape = tfix_shape(height_, width_, half_, base, true, compact_);
  return cuda_check(run_tfix_window(*native_, shape, arena->data(), stream), "native TemporalFix: window");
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
  if (auto ok = follow_zone(arena); !ok) return ok;
  // The address table, copied on the stream before the chain: outside the graph, which reads it.
  TfixTable table;
  for (std::size_t r = 0; r < frames; ++r) {
    table.rgb[r] = tensor_address(inputs[r]);
    table.packed[r] = tensor_address(inputs[frames + r]);
  }
  table.out = tensor_address(outputs[0]);
  auto* device_table = static_cast<std::byte*>(arena->data()) + scratch_offset_ + layout_.table * 2U;
  if (auto ok =
          cuda_check(cudaMemcpyAsync(device_table, &table, sizeof(table), cudaMemcpyHostToDevice, stream),
                     "cudaMemcpyAsync (table TemporalFix)");
      !ok)
    return ok;
  // The native kernels' activations, below the window's buffers.
  arena->used(native_->workspace_bytes());
  const FusedGraphs::Key key{reinterpret_cast<std::uintptr_t>(arena->data()),
                             static_cast<std::uintptr_t>(arena->generation()),
                             scratch_offset_,
                             0,
                             0,
                             0,
                             0};
  return graphs_.launch(stream, key, [&] { return run(stream, arena); });
}

}  // namespace kirari::gpu::cuda
