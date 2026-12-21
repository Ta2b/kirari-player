#include "gpu/nvidia/nets/drba/engine.h"

#include <algorithm>
#include <format>
#include <string_view>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/drba/kernels.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kPackedX2 = 112;
constexpr int kPackedY2 = 56;
constexpr int kLastBlock = kernels::kDrbaFusedBlocks - 1;

}  // namespace

DrbaFusedEngine::~DrbaFusedEngine() {
  if (zone_) zone_->drop_region(this);  // its region no longer pushes back those of the other fused engines
}

void DrbaFusedEngine::set_layout() {
  layout_ = kernels::drba_fused_layout(plan_, height_, width_);
  if (packed_tail_) {
    const auto reduced_plane =
        static_cast<std::size_t>(height_ / plan_.tail) * static_cast<std::size_t>(width_ / plan_.tail);
    const auto planar_tail = layout_.x[kLastBlock];
    packed_x_ = planar_tail + kernels::drba_fused_align(58U * reduced_plane * 2U);
    layout_.y[kLastBlock] = packed_x_ + kernels::drba_fused_align(kPackedX2 * reduced_plane * 2U);
    layout_.bytes = layout_.y[kLastBlock] + kernels::drba_fused_align(kPackedY2 * (reduced_plane / 4U) * 2U);
  }
  if (cuda_encode_) {
    cuda_encode_offset_ = kernels::drba_fused_align(layout_.bytes);
    layout_.bytes = cuda_encode_offset_ + kernels::drba_fused_align(DrbaBatchEncoder::scratch_bytes());
  }
}

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load_cuda(
    const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
    const std::array<RifeNativePiece, 4>& recipe, bool tuned, bool float_tail) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "direct CUDA DistilDRBA: activation area missing");
  if (!dedicated(key)) return load_generic(key, shared, recipe);
  auto engine = std::unique_ptr<DrbaFusedEngine>(new DrbaFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->tuned_1080p_ = tuned;
  engine->packed_tail_ = true;
  engine->hot_glue_ = tuned;
  engine->hot_xor_ = tuned;
  engine->cold_glue_ = tuned;

  FusedScratch upload;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&upload.stream, cudaStreamNonBlocking),
                           "direct CUDA DistilDRBA: weights lane");
      !ok)
    return std::unexpected(std::move(ok.error()));
  // A piece whose shapes, sizes or slopes are not those of the dedicated kernels (another export of the same
  // architecture) answers cudaErrorInvalidValue without a CUDA call: the common engine takes the model.
  const auto checked = [](cudaError_t error, std::string_view piece) -> std::expected<void, Refusal> {
    if (error == cudaErrorInvalidValue) return {};
    return cuda_check(error, std::format("direct CUDA DistilDRBA: {}", piece));
  };
  cudaError_t error = cudaSuccess;
  engine->cuda_encode_ = DrbaBatchEncoder::create(recipe[0], upload.stream, error);
  if (auto ok = checked(error, "encoder"); !ok) return std::unexpected(std::move(ok.error()));
  for (int block = 0; block < 2 && error == cudaSuccess; ++block) {
    engine->coarse_[static_cast<std::size_t>(block)] =
        DrbaCoarseNative::create(block, recipe[static_cast<std::size_t>(block) + 1], upload.stream, error);
    if (auto ok = checked(error, std::format("block {}", block)); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  if (error == cudaSuccess) {
    engine->tail_ = DrbaTailNative::create(recipe[3], upload.stream, error, float_tail);
    if (auto ok = checked(error, "block 2"); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (error == cudaErrorInvalidValue) {
    static_cast<void>(cudaGetLastError());
    return load_generic(key, shared, recipe);
  }
  engine->set_layout();
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

namespace {

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr int kGenericYPitch = 56;  // the 52 channels of Y_k per pixel, at the shared engine's stride

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load_generic(
    const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
    const std::array<RifeNativePiece, 4>& recipe) {
  const int h = key.height, w = key.width, t = key.plan.tail;
  if (!kernels::drba_fused_size_valid(key.plan, h, w))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("direct CUDA DistilDRBA: size {}×{} outside the plan", w, h));
  auto engine = std::unique_ptr<DrbaFusedEngine>(new DrbaFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = h;
  engine->width_ = w;
  std::array<std::array<int, 2>, 3> sizes{};
  std::size_t in_bytes = static_cast<std::size_t>(h / t) * static_cast<std::size_t>(w / t) *
                         kernels::kDrbaFusedEncodeChannels * 2U;  // one encoding per pixel
  std::size_t out_bytes = 0;
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const kernels::DrbaFusedDims x = kernels::drba_fused_x(key.plan, b, h, w);
    const kernels::DrbaFusedDims y = kernels::drba_fused_y(key.plan, b, h, w);
    sizes[static_cast<std::size_t>(b)] = {x.height, x.width};
    in_bytes = std::max(in_bytes, static_cast<std::size_t>(x.height) * static_cast<std::size_t>(x.width) *
                                      static_cast<std::size_t>(pad16(x.channels)) * 2U);
    out_bytes = std::max(out_bytes, static_cast<std::size_t>(y.height) * static_cast<std::size_t>(y.width) *
                                        kGenericYPitch * 2U);
  }
  FusedScratch upload;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&upload.stream, cudaStreamNonBlocking),
                           "direct CUDA DistilDRBA: weights lane");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::string error;
  engine->generic_ = RifeNativeNet::create_drba(recipe, h / t, w / t, sizes, upload.stream, error);
  if (!engine->generic_) {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "direct CUDA DistilDRBA: tuning"));
    return refuse(RefusalCode::FormatUnsupported, "direct CUDA DistilDRBA: " + error);
  }
  const auto workspace =
      static_cast<std::size_t>(std::max<std::int64_t>(engine->generic_->workspace_bytes(), 256));
  for (auto [buffer, bytes] :
       {std::pair{&engine->generic_workspace_, workspace}, std::pair{&engine->generic_in_, in_bytes},
        std::pair{&engine->generic_out_, out_bytes}})
    if (auto ok = cuda_check(buffer->allocate(bytes), "direct CUDA DistilDRBA: buffers"); !ok)
      return std::unexpected(std::move(ok.error()));
  engine->set_layout();
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

// The three reduced images, one by one: the shared encoder writes 16 channels per pixel, put back into planes
// at their place in X_2; drba_post then does the 1/2 and 1/4 scales.
std::expected<void, Refusal> DrbaFusedEngine::encode_generic(cudaStream_t stream, std::byte* base) {
  const int t = plan_.tail, eh = height_ / t, ew = width_ / t;
  const std::size_t plane = static_cast<std::size_t>(eh) * static_cast<std::size_t>(ew) * 2U;
  std::byte* const images = base + layout_.x[kLastBlock];
  std::byte* const encoded = images + kernels::kDrbaFusedImagePlanes * plane;
  for (std::size_t i = 0; i < 3; ++i) {
    if (auto ok = cuda_check(generic_->encode(stream, images + i * 3U * plane, generic_in_.as<void>(),
                                              generic_workspace_.as<void>()),
                             "direct CUDA DistilDRBA: encoder");
        !ok)
      return ok;
    if (auto ok = cuda_check(
            launch_drba_pixels_to_planes(
                generic_in_.as<void>(), encoded + i * kernels::kDrbaFusedEncodeChannels * plane,
                kernels::kDrbaFusedEncodeChannels, kernels::kDrbaFusedEncodeChannels, eh, ew, stream),
            "drba_pixels_to_planes<<<>>>");
        !ok)
      return ok;
  }
  return cuda_check(launch_drba_post({.enc_height = eh,
                                      .enc_width = ew,
                                      .x2 = images,
                                      .x1 = base + layout_.x[1],
                                      .x0 = base + layout_.x[0]},
                                     stream),
                    "drba_post<<<>>>");
}

// A block: X_k in planes → per pixel, the shared block, Y_k per pixel → in planes for the glue and the end.
std::expected<void, Refusal> DrbaFusedEngine::block_generic(cudaStream_t stream, std::byte* base, int block) {
  const auto i = static_cast<std::size_t>(block);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, block, height_, width_);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(plan_, block, height_, width_);
  if (auto ok =
          cuda_check(launch_drba_planes_to_pixels(base + layout_.x[i], generic_in_.as<void>(), x.channels,
                                                  pad16(x.channels), x.height, x.width, stream),
                     "drba_planes_to_pixels<<<>>>");
      !ok)
    return ok;
  if (auto ok = cuda_check(generic_->block(stream, block, generic_in_.as<void>(), generic_out_.as<void>(),
                                           generic_workspace_.as<void>(), nullptr, nullptr),
                           "direct CUDA DistilDRBA: block");
      !ok)
    return ok;
  return cuda_check(launch_drba_pixels_to_planes(generic_out_.as<void>(), base + layout_.y[i], y.channels,
                                                 kGenericYPitch, y.height, y.width, stream),
                    "drba_pixels_to_planes<<<>>>");
}

std::size_t DrbaFusedEngine::scratch_offset_for(SharedActivations& zone) {
  // Its own region, above the activations and the regions of the other fused engines of the zone: full RIFE
  // and half-size RIFE (per-pair scale) no longer erase each other's kept encoding.
  return static_cast<std::size_t>(zone.region_offset(this, 0, static_cast<std::int64_t>(layout_.bytes)));
}

std::expected<void, Refusal> DrbaFusedEngine::follow_zone(const std::shared_ptr<SharedActivations>& arena) {
  const std::size_t offset = scratch_offset_for(*arena);
  const auto needed = static_cast<std::int64_t>(offset + layout_.bytes);
  if (arena == zone_ && offset == scratch_offset_ && arena->bytes() >= needed &&
      zone_generation_ == arena->generation())
    return {};
  scratch_offset_ = offset;
  return use_zone(arena);
}

std::expected<void, Refusal> DrbaFusedEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes);
  if (auto ok = zone->reserve_region(this, zone == zone_, needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);  // the region follows the engine into its new zone
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // the captured graphs were captured on another address
  return {};
}

std::expected<void, Refusal> DrbaFusedEngine::run(cudaStream_t stream,
                                                  const std::shared_ptr<SharedActivations>& arena,
                                                  std::span<const Tensor> inputs,
                                                  std::span<const Tensor> outputs, bool times_only,
                                                  bool scalar_time) {
  const int h = height_;
  const int w = width_;
  const int t = plan_.tail;
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const void* const pair01 = tensor_address(inputs[0]);
  const void* const pair12 = tensor_address(inputs[1]);

  if (auto ok = cuda_check(launch_drba_pre({.height = h,
                                            .width = w,
                                            .reduce0 = kernels::drba_fused_reduce(plan_, 0),
                                            .reduce1 = kernels::drba_fused_reduce(plan_, 1),
                                            .reduce2 = kernels::drba_fused_reduce(plan_, 2),
                                            .pair01 = pair01,
                                            .pair12 = pair12,
                                            .x0 = at_ptr(layout_.x[0]),
                                            .x1 = at_ptr(layout_.x[1]),
                                            .x2 = at_ptr(layout_.x[2]),
                                            .times_only = times_only,
                                            .scalar_time = scalar_time,
                                            .compact_x2 = packed_tail_},
                                           stream),
                           "drba_pre<<<>>>");
      !ok)
    return ok;
  // The reduced images and their encodings from the previous call are still there (times-only call): only the
  // time changes.
  if (!times_only) {
    // The encoder reads the reduced images at the start of X_2 and writes the encodings right after them.
    const std::size_t enc_plane = static_cast<std::size_t>(h / t) * static_cast<std::size_t>(w / t);
    if (generic_) {
      if (auto ok = encode_generic(stream, base); !ok) return ok;
    } else {
      const auto offset = kernels::kDrbaFusedImagePlanes * enc_plane * 2U;
      if (auto ok = cuda_check(
              cuda_encode_->enqueue(stream, at_ptr(layout_.x[2]), at_ptr(layout_.x[2] + offset),
                                    at_ptr(layout_.x[1] + offset / 4U), at_ptr(layout_.x[0] + offset / 16U),
                                    at_ptr(cuda_encode_offset_)),
              "direct CUDA DistilDRBA: encoder");
          !ok)
        return ok;
    }
  }
  if (auto ok = run_blocks(stream, arena, pair01, times_only, scalar_time); !ok) return ok;
  const auto last = static_cast<std::size_t>(kernels::kDrbaFusedBlocks - 1);
  return cuda_check(launch_drba_finish(
                        {
                            .height = h,
                            .width = w,
                            .upscale = t,
                            .y = at_ptr(layout_.y[last]),
                            .pair01 = pair01,
                            .pair12 = pair12,
                            .out = outputs.size() == 1 ? tensor_address(outputs[0]) : nullptr,
                            .flow = outputs.size() == 2 ? tensor_address(outputs[0]) : nullptr,
                            .mask = outputs.size() == 2 ? tensor_address(outputs[1]) : nullptr,
                            .y_pitch = tail_ ? DrbaTailNative::kOutputPitch : 0,
                            .shared_resize = tuned_1080p_,
                        },
                        stream),
                    "drba_finish<<<>>>");
}

std::expected<void, Refusal> DrbaFusedEngine::run_blocks(cudaStream_t stream,
                                                         const std::shared_ptr<SharedActivations>& arena,
                                                         const void* pair01, bool times_only,
                                                         bool scalar_time) {
  const int h = height_, w = width_;
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  DrbaGlueParams fused{};
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    if (tail_ && b == kLastBlock) {
      if (auto ok = cuda_check(
              tail_->enqueue(stream, at_ptr(packed_x_), at_ptr(layout_.y[i]), times_only,
                             fused.y == nullptr ? nullptr : &fused, hot_xor_, at_ptr(layout_.x[i])),
              "DistilDRBA: native block 2");
          !ok)
        return ok;
      break;
    }
    if (generic_) {
      if (auto ok = block_generic(stream, base, b); !ok) return ok;
    } else {
      if (auto ok =
              cuda_check(coarse_[i]->enqueue(stream, at_ptr(layout_.x[i]), at_ptr(layout_.y[i]), times_only),
                         "direct CUDA DistilDRBA: intermediate block");
          !ok)
        return ok;
    }
    if (b + 1 < kernels::kDrbaFusedBlocks) {
      const kernels::DrbaFusedDims next = kernels::drba_fused_x(plan_, b + 1, h, w);
      const DrbaGlueParams glue{
          .height = next.height,
          .width = next.width,
          .y = at_ptr(layout_.y[i]),
          .pair01 = pair01,
          .full_height = h,
          .full_width = w,
          .x = at_ptr(layout_.x[i + 1]),
          .packed_x2 = packed_tail_ && b + 1 == kLastBlock ? at_ptr(packed_x_) : nullptr,
          .compact_time = packed_tail_ && b + 1 == kLastBlock,
          .scalar_time = scalar_time};
      if (b + 1 == kLastBlock && (times_only ? hot_glue_ : cold_glue_)) {
        fused = glue;
      } else {
        const auto launch =
            b == 0 && tuned_1080p_ && plan_.tail == 4 ? launch_drba_glue_b1_interleaved : launch_drba_glue;
        if (auto ok = cuda_check(launch(glue, stream), "drba_glue<<<>>>"); !ok) return ok;
      }
    }
  }
  return {};
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue(cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs, bool scalar_time) {
  // The announcement only holds for this call, refused or not: a shape refusal does not leave it to the next
  // pair, which rewrites the same buffers.
  const bool announced = std::exchange(times_only_next_, false);
  if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused DistilDRBA: number of inputs or outputs different from the engine");
  const int h = height_;
  const int w = width_;
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  if (!matches(inputs[0], input_shape()) || !matches(inputs[1], input_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused DistilDRBA: input of a shape or type different from the engine");
  const bool motion = outputs.size() == 2;
  if (!motion && !matches(outputs[0], Shape{.dims = {1, 3, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused DistilDRBA: output of a shape or type different from the engine");
  if (motion && (!matches(outputs[0], Shape{.dims = {1, 4, h, w}}) ||
                 !matches(outputs[1], Shape{.dims = {1, 1, h, w}})))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused DistilDRBA: 1×4 flow and 1×1 mask at the engine size expected");
  // Launched on a lane other than the loading one, the zone has grown, or a whole engine of the zone has
  // activations higher than the buffers (a SPAN loaded afterwards): buffers taken again above, graphs
  // dropped.
  if (auto ok = follow_zone(arena); !ok) {
    kept_.reset();
    return ok;
  }
  // Times-only call: the same pairs, the same zone, the buffers at the same place, which nobody has touched
  // since the previous call carried through to the end (a whole engine of the zone only writes below them).
  const std::uintptr_t pair01 = inputs[0].handle + inputs[0].offset;
  const std::uintptr_t pair12 = inputs[1].handle + inputs[1].offset;
  const bool times_only = announced && kept_ && arena->kept_by(this) && kept_->zone == arena->data() &&
                          kept_->generation == arena->generation() && kept_->offset == scratch_offset_ &&
                          kept_->pair01 == pair01 && kept_->pair12 == pair12;
  kept_.reset();
  auto queued = enqueue_chain(stream, arena, inputs, outputs, times_only, scalar_time);
  // Its buffers, above the activations of its pieces (which have declared themselves).
  arena->wrote(this, static_cast<std::int64_t>(scratch_offset_),
               static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
  if (queued) {
    arena->keep(this, static_cast<std::int64_t>(scratch_offset_),
                static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
    kept_ = Kept{.pair01 = pair01,
                 .pair12 = pair12,
                 .zone = arena->data(),
                 .generation = arena->generation(),
                 .offset = scratch_offset_};
  }
  return queued;
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue_chain(cudaStream_t stream,
                                                            const std::shared_ptr<SharedActivations>& arena,
                                                            std::span<const Tensor> inputs,
                                                            std::span<const Tensor> outputs, bool times_only,
                                                            bool scalar_time) {
  const bool motion = outputs.size() == 2;
  const FusedGraphs::Key key{inputs[0].handle + inputs[0].offset,
                             inputs[1].handle + inputs[1].offset,
                             outputs[0].handle + outputs[0].offset,
                             motion ? outputs[1].handle + outputs[1].offset : 0,
                             reinterpret_cast<std::uintptr_t>(arena->data()),
                             static_cast<std::uintptr_t>(arena->generation()),
                             (times_only ? 1U : 0U) | (scalar_time ? 2U : 0U)};
  return graphs_.launch(stream, key,
                        [&] { return run(stream, arena, inputs, outputs, times_only, scalar_time); });
}

}  // namespace kirari::gpu::cuda
