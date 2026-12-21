// The native SPAN in the CUDA backend, through its ".span8" weight package: "building" launches no builder,
// it checks the package and the size; "loading" uploads the weights and tries the kernels. A refusal here
// sends the chain to Vulkan (chain_setup.cpp).

#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <format>
#include <optional>
#include <span>
#include <vector>

#include "gpu/nvidia/io/ring_slot.h"
#include "gpu/nvidia/nets/image_key.h"
#include "gpu/nvidia/nets/span/engine.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/tuned_device.h"
#include "gpu/span_fp8/package.h"

// --- The .span8 package ---

namespace kirari::gpu::cuda {
namespace {

// RTX 20, 30, 40 and 50 (SpanFp8Net::supported_fp16_device).
std::expected<void, Refusal> device_refusal(const cudaDeviceProp& properties) {
  if (SpanFp8Net::supported_fp16_device(properties.major, properties.minor)) return {};
  return refuse(RefusalCode::FormatUnsupported,
                std::format("native FP16 SPAN: {} (sm {}.{}) is not supported", properties.name,
                            properties.major, properties.minor));
}

}  // namespace

std::expected<Artifact, Refusal> CudaBackend::build_span_fp8(const ModelSpec& model, const ShapeSet& shapes) {
  if (auto ok = device_refusal(properties_); !ok) return std::unexpected(std::move(ok.error()));
  const Shape& shape = shapes.opt;
  if (!(shapes.min == shape) || !(shapes.max == shape) || shape.dims[0] != 1 || shape.dims[1] != 3) {
    return refuse(RefusalCode::ShapeInvalid, "SPAN: a fixed 1×3×H×W shape is expected");
  }
  const std::int64_t height = shape.dims[2], width = shape.dims[3];
  // A single cap, that of size_refusal; bounded before narrowing to int.
  if (height <= 0 || width <= 0 || height > span_fp8::kMaxSide || width > span_fp8::kMaxSide)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("SPAN: size {}x{} outside 1 to {}", width, height, span_fp8::kMaxSide));
  if (const std::string why = span_fp8::size_refusal(static_cast<int>(height), static_cast<int>(width));
      !why.empty())
    return refuse(RefusalCode::FormatUnsupported, "SPAN: " + why);
  auto bytes = read_span_fp8_package(model.onnx_path);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto parsed = span_fp8::parse(*bytes);  // a damaged package is refused here, before anything is sent to the
                                          // device
  if (!parsed) return std::unexpected(std::move(parsed.error()));
  if (!parsed->fp16)
    return refuse(RefusalCode::FormatUnsupported, "SPAN: FP8 package, no longer computed (native FP16 only)");
  const ImageKey key{
      .crc = span_fp8::crc32(*bytes), .height = static_cast<int>(height), .width = static_cast<int>(width)};
  return Artifact{.cache_key = format_image_key(kSpanKeyPrefix, key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_span_fp8(const Artifact& artifact) {
  const std::optional<ImageKey> key = parse_image_key(kSpanKeyPrefix, artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "SPAN: unreadable artifact key");
  const bool vertical_winograd = tuned_card(properties_);  // reserved path: span_vertical_winograd
  auto engine = SpanFp8Engine::load(artifact.path, key->crc, key->height, key->width, arena(),
                                    vertical_winograd, sharp1_winograd_);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("native FP16 SPAN loaded: {}×{}, sums {}", key->width, key->height,
                                         (*engine)->sums() == SpanNativeSums::F32 ? "f32" : "f16"));
  if (const auto notice = (*engine)->winograd_notice(); !notice.empty()) log(BackendLogLevel::Info, notice);
  if (const std::optional<double> db = (*engine)->native_check_db())
    log(BackendLogLevel::Info,
        std::format("native FP16 SPAN ({}): card output at {:.1f} dB from the CPU computation, at load",
                    properties_.name, *db));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> CudaBackend::enqueue_ring(Engine& engine, std::span<const Tensor> inputs,
                                                       std::span<Tensor> outputs, const RingTarget& target) {
  auto* fused = dynamic_cast<SpanFp8Engine*>(&engine);
  // The caller may omit the tensor if it only consumes the native FP16 surface.
  if (outputs.empty()) {
    if (fused == nullptr || target.slot == nullptr || fused->output_shape().dims[2] != target.slot->height ||
        fused->output_shape().dims[3] != target.slot->width)
      return refuse(RefusalCode::FormatUnsupported, "SPAN: ring write without a cache unavailable");
    return enqueue_span_fp8(*fused, inputs, outputs, &target);
  }
  // The output must have the slot's size (write_ring would refuse it otherwise): the shared path then says
  // why.
  const bool direct = fused != nullptr && target.slot != nullptr && outputs.size() == 1 &&
                      outputs[0].type == TensorType::F16 && outputs[0].shape.dims[2] == target.slot->height &&
                      outputs[0].shape.dims[3] == target.slot->width;
  if (!direct) return Backend::enqueue_ring(engine, inputs, outputs, target);
  return enqueue_span_fp8(*fused, inputs, outputs, &target);
}

std::expected<void, Refusal> CudaBackend::enqueue_span_fp8(SpanFp8Engine& engine,
                                                           std::span<const Tensor> inputs,
                                                           std::span<Tensor> outputs,
                                                           const RingTarget* ring) {
  if (auto ok = bind_joined(ring); !ok) return ok;
  // The kernels read the input, write the output and their activation zone; by tiles, they also read the
  // previous output to shift or copy it (nets/span/engine.cpp).
  const std::shared_ptr<SharedActivations>& zone = arena();
  std::array<Tensor, 2> reads{};
  std::span<const Tensor> ordered = inputs;
  if (const Tensor* previous = engine.tile_read(); previous != nullptr && inputs.size() == 1) {
    reads = {inputs[0], *previous};
    ordered = reads;
  }
  if (auto ok = order_engine(&engine, ordered, outputs, false); !ok) return ok;
  const Shape shape = engine.input_shape();
  constexpr const char* precision = "native FP16 SPAN";
  GpuTiming& timing =
      stage_named("engine {} {}×{}×{}", precision, shape.dims[1], shape.dims[2], shape.dims[3]);
  role(Role::Upscale).begin(stream_);
  timing.begin(stream_);
  // The three parts in the closing profile (span_parts_): the role's time in playback, longer than on the
  // bench, thus says whether it comes from the kernels themselves (body) or from the ring the display holds
  // (wait).
  span_part(SpanPart::Body).begin(stream_);
  ImportedSlot* imported = nullptr;
  auto queued = engine.enqueue_body(stream_, zone, inputs, outputs, ring != nullptr)
                    .and_then([&]() -> std::expected<void, Refusal> {
                      span_part(SpanPart::Body).end(stream_);
                      if (ring != nullptr) {
                        // The wait for the slot comes after the body: this SPAN is not held behind a slot the
                        // display still holds, only its tail is. What follows on the same stream
                        // (TemporalFix, the next SPAN) waits with it.
                        span_part(SpanPart::SlotWait).begin(stream_);
                        auto begun = begin_slot(*ring->slot, ring->sync);
                        span_part(SpanPart::SlotWait).end(stream_);
                        if (!begun) return std::unexpected(std::move(begun.error()));
                        imported = *begun;
                      }
                      const SpanFp8Ring surface = imported == nullptr
                                                      ? SpanFp8Ring{}
                                                      : SpanFp8Ring{.surface = imported->surface(),
                                                                    .width = ring->slot->width,
                                                                    .height = ring->slot->height};
                      span_part(SpanPart::Tail).begin(stream_);
                      auto tail = engine.enqueue_tail(stream_, outputs, surface);
                      span_part(SpanPart::Tail).end(stream_);
                      return tail;
                    });
  timing.end(stream_);
  role(Role::Upscale).end(stream_);
  if (!inputs.empty()) chain_span_->finish(inputs[0].handle, stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, std::format("{} {}×{}: {}", precision, shape.dims[3], shape.dims[2], notice));
  if (imported == nullptr) return queued;
  // A started slot is returned even when the tail failed: otherwise the display waits for it forever.
  auto finished = finish_slot(*imported, ring->sync);
  if (!queued) return queued;
  return finished;
}

}  // namespace kirari::gpu::cuda
