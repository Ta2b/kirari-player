// Chain kernels on tensors: cached recordings, queue, resampling, RIFE cropping, warp and blend. The decoded
// frames are in io/frames.cpp, the ring in io/ring.cpp.
#include "gpu/vulkan/backend/io/kernel_ops.h"

#include <algorithm>
#include <bit>
#include <format>
#include <optional>
#include <span>
#include <type_traits>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk {

namespace detail {

VkBuffer to_buffer(std::uintptr_t handle) {
  return from_bits<VkBuffer>(handle);
}

std::uint64_t handle_bits(VkBuffer buffer) {
  return to_bits(buffer);
}

std::unexpected<Refusal> contract_refusal(Refusal refusal) {
  // The base refuses a size or a layout with InputMismatch; the KernelOps contract names them ShapeInvalid.
  if (refusal.code == RefusalCode::InputMismatch) refusal.code = RefusalCode::ShapeInvalid;
  return std::unexpected(std::move(refusal));
}

// The most planes a kernel tensor carries.
constexpr std::int64_t kMaxTensorPlanes = 256;

std::expected<TensorView, Refusal> tensor_view(const Tensor& t, std::uint32_t planes, std::string_view what) {
  if (t.type != TensorType::F16 && t.type != TensorType::F32) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, std::format("{}: tensor neither F16 nor F32", what)});
  }
  const auto& d = t.shape.dims;
  const auto fits = [](std::int64_t v) { return v >= 1 && v <= kernels::kMaxDimension; };
  if (d[0] != 1 || (planes != 0 && d[1] != planes) || d[1] < 1 || d[1] > kMaxTensorPlanes || !fits(d[2]) ||
      !fits(d[3])) {
    return std::unexpected(Refusal{
        RefusalCode::ShapeInvalid,
        std::format("{}: shape {}x{}x{}x{}, 1 x {} x h x w expected", what, d[0], d[1], d[2], d[3], planes)});
  }
  if (t.handle == 0)
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, std::format("{}: without a buffer", what)});
  const Precision precision = t.type == TensorType::F16 ? Precision::F16 : Precision::F32;
  const auto w = static_cast<std::uint32_t>(d[3]);
  const auto h = static_cast<std::uint32_t>(d[2]);
  const auto c = static_cast<std::uint32_t>(d[1]);
  return TensorView{
      .buffer = {.buffer = to_buffer(t.handle), .offset = t.offset, .size = tensor_bytes(w, h, c, precision)},
      .width = w,
      .height = h,
      .planes = c,
      .precision = precision};
}

void add_view(OpKey& key, const TensorView& v) {
  key.add(handle_bits(v.buffer.buffer)).add(v.buffer.offset).add(v.width).add(v.height);
  key.add(v.planes).add(static_cast<std::uint64_t>(v.precision));
}

}  // namespace detail

using detail::add_view;
using detail::tensor_view;

namespace {

// The CUDA backend's names for its two filters, so that the profiles compare.
std::string_view resample_stage(kernels::Filter filter) {
  switch (filter) {
    case kernels::Filter::Spline36:
      return "Spline36 upscale";
    case kernels::Filter::Area:
      return "Area reduction";
    case kernels::Filter::Bilinear:
      return "bilinear resampling";
  }
  return "resampling";
}

}  // namespace

// --- Object lifetime and submission ---

VulkanKernelOps::VulkanKernelOps(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                                 BackendQueue& queue, bool f16_math)
    : context_(context),
      memory_(memory),
      pipelines_(pipelines),
      queue_(queue),
      runner_(context, pipelines, f16_math),
      clock_(StageClock::create(context, memory, queue)),
      destroyed_(context.destroyed()),
      placed_gone_(context.destroyed()) {
  context_.before_flush([this] { return uploads_wait(); });
}

VulkanKernelOps::Cached* VulkanKernelOps::cached(const OpKey& key) {
  const auto found = std::ranges::find(recordings_, key, &Cached::key);
  return found == recordings_.end() ? nullptr : &*found;
}

void VulkanKernelOps::forget_destroyed() {
  retired_.collect();
  if (!destroyed_.advance()) return;
  // A key word equal by chance to a destroyed handle only costs a new recording.
  std::erase_if(recordings_, [&](Cached& cached) {
    const std::span<const std::uint64_t> words(cached.key.words.data(),
                                               std::min(cached.key.size, cached.key.words.size()));
    const bool gone = std::ranges::any_of(words, [&](std::uint64_t w) { return destroyed_.gone(w); });
    if (gone) retired_.retire(std::move(cached.recording));
    return gone;
  });
}

VulkanKernelOps::~VulkanKernelOps() {
  // The upload thread finishes its copies (the batch may be waiting for one) and stops; then everything the
  // queue has received completes before returning images, views and buffers; a stuck GPU keeps them.
  if (upload_thread_.joinable()) {
    upload_thread_.request_stop();
    upload_thread_.join();
  }
  context_.before_flush({});
  release_plane_views();
  if (!context_.settle(queue_.lasts())) return;
  for (const RingView& v : ring_views_) destroy_view(v.view);
}

// A destroyed view goes into the destruction log before leaving, like a buffer or an image: the driver
// readily gives its handle to the next view, and a recording keyed on the old one (ring, planes of a decoded
// frame) would be replayed towards a destroyed object.
void VulkanKernelOps::destroy_view(VkImageView view) {
  context_.destroyed().note(handle_word(view));
  context_.fn().vkDestroyImageView(context_.device(), view, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::submit(std::string_view stage, Recording& recording,
                                                     std::span<const TimelinePoint> waits,
                                                     std::span<const TimelinePoint> signals) {
  // When measured, the stage leaves with its end timestamp: the batch that its signals send waits for it to
  // be there (otherwise it would wait for the next submission, and the stage would count the interval).
  {
    const StageClock::Scope timed(clock_.get(), stage);
    if (auto ok = queue_.submit(recording, waits, signals, clock_ == nullptr); !ok) return ok;
  }
  if (clock_ != nullptr && !signals.empty()) {
    if (auto ok = queue_.flush(); !ok) return ok;
  }
  reclaim();
  return {};
}

void VulkanKernelOps::reclaim() {
  const auto completed = queue_.completed();
  if (!completed) return;
  std::erase_if(retained_, [&](const Retained& r) { return r.until <= *completed; });
  std::erase_if(ring_views_, [&](const RingView& v) {
    if (v.generation >= ring_generation_ || v.last_write > *completed) return false;
    destroy_view(v.view);
    return true;
  });
}

// --- Resampling and cropping ---

std::expected<void, Refusal> VulkanKernelOps::resample(const Tensor& in, kernels::Filter filter,
                                                       const Tensor& out) {
  auto src = tensor_view(in, 3, "resampling: source");
  if (!src) return std::unexpected(src.error());
  auto dst = tensor_view(out, 3, "resampling: target");
  if (!dst) return std::unexpected(dst.error());
  if (filter == kernels::Filter::Area && (dst->width > src->width || dst->height > src->height)) {
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "resampling: Area does not enlarge"});
  }
  OpKey key;
  key.add(OpCode::Resample);
  add_view(key, *src);
  add_view(key, *dst);
  key.add(static_cast<std::uint64_t>(filter));
  // At equal size a resampling is the identity: the held side of DistilDRBA, SPAN's anchor.
  const bool same =
      src->width == dst->width && src->height == dst->height && src->precision == dst->precision;
  auto rec = recording(key, [&](Recorder& r) {
    return same ? r.copy(src->buffer, dst->buffer) : runner_.resize(r, *src, *dst, filter);
  });
  if (!rec) return std::unexpected(rec.error());
  return submit(same ? "copy" : resample_stage(filter), **rec);
}

std::expected<void, Refusal> VulkanKernelOps::rife_crop(const Tensor& padded, const Tensor& out) {
  auto src = tensor_view(padded, 3, "RIFE crop: padded tensor");
  if (!src) return std::unexpected(src.error());
  auto dst = tensor_view(out, 3, "RIFE crop: output");
  if (!dst) return std::unexpected(dst.error());
  if (!kernels::rife_fits(static_cast<int>(dst->width), static_cast<int>(dst->height),
                          static_cast<int>(src->width), static_cast<int>(src->height))) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("RIFE crop: {}x{} padded, multiples of {} at least {}x{} expected", src->width,
                            src->height, kernels::kRifeAlign, dst->width, dst->height)});
  }
  OpKey key;
  key.add(OpCode::RifeCrop);
  add_view(key, *src);
  add_view(key, *dst);
  auto rec = recording(key, [&](Recorder& r) { return runner_.rife_crop(r, *src, *dst); });
  if (!rec) return std::unexpected(rec.error());
  return submit("RIFE crop", **rec);
}

// --- Warp and blend ---

std::expected<void, Refusal> VulkanKernelOps::warp_blend(const Tensor& a, const Tensor& b,
                                                         const Motion& motion, float t, const Tensor& out) {
  return warp(a, b, motion, {}, t, &out, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_poses(const Tensor& a, const Tensor& b,
                                                               const Motion& motion, const Motion* previous,
                                                               float t, const Tensor& out) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, {.keep = true, .previous = previous}, t, &out, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_ring(const Tensor& a, const Tensor& b,
                                                              const Motion& motion, float t,
                                                              const RingTarget& target) {
  return warp(a, b, motion, {}, t, nullptr, &target);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_poses_ring(const Tensor& a, const Tensor& b,
                                                                    const Motion& motion,
                                                                    const Motion* previous, float t,
                                                                    const RingTarget& target) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, {.keep = true, .previous = previous}, t, nullptr, &target);
}

std::expected<void, Refusal> VulkanKernelOps::check_previous(const Motion& motion, const Motion* previous) {
  const auto same_area = [&](const kernels::Window& w) {
    return w.x == motion.area.x && w.y == motion.area.y && w.width == motion.area.width &&
           w.height == motion.area.height;
  };
  if (previous != nullptr &&
      (previous->flow.shape.dims != motion.flow.shape.dims || !same_area(previous->area))) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, "poses: previous motion of other planes or of another window"});
  }
  return {};
}

std::expected<void, Refusal> VulkanKernelOps::warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                                   const Poses& poses, float t, const Tensor* out,
                                                   const RingTarget* ring) {
  if (!(t > 0.0F && t < 1.0F)) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, std::format("warp: instant {} outside ]0, 1[", t)});
  }
  auto va = tensor_view(a, 3, "warp: frame a");
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, "warp: frame b");
  if (!vb) return std::unexpected(vb.error());
  std::optional<TensorView> vo;
  VkImageView slot = VK_NULL_HANDLE;
  if (out != nullptr) {
    auto v = tensor_view(*out, 3, "warp: output");
    if (!v) return std::unexpected(v.error());
    vo = *v;
  } else {
    if (ring == nullptr || ring->slot == nullptr)
      return std::unexpected(Refusal{RefusalCode::InputMismatch, "warp: neither output nor ring slot"});
    auto view = ring_slot(*ring->slot, ring->sync, va->width, va->height);
    if (!view) return std::unexpected(view.error());
    slot = *view;
  }
  auto flow = tensor_view(motion.flow, 4, "warp: flow");
  if (!flow) return std::unexpected(flow.error());
  auto mask = tensor_view(motion.mask, 1, "warp: mask");
  if (!mask) return std::unexpected(mask.error());
  std::optional<TensorView> before;
  if (poses.previous != nullptr) {
    auto v = tensor_view(poses.previous->flow, 4, "poses: previous flow");
    if (!v) return std::unexpected(v.error());
    before = *v;
  }
  const MotionView mv{.flow = *flow,
                      .mask = *mask,
                      .area = motion.area,
                      .warp = motion.warp,
                      .pan_lock = motion.pan_lock,
                      .at_instant = motion.at_instant};
  const PoseView pv{.keep = poses.keep, .previous = before ? &*before : nullptr};
  OpKey key;
  key.add(OpCode::Warp);
  for (const TensorView* v : {&*va, &*vb, &*flow, &*mask}) add_view(key, *v);
  if (vo) add_view(key, *vo);
  key.add(detail::to_bits(slot));
  key.add(static_cast<std::uint64_t>(motion.area.x)).add(static_cast<std::uint64_t>(motion.area.y));
  key.add(static_cast<std::uint64_t>(motion.area.width)).add(static_cast<std::uint64_t>(motion.area.height));
  key.add(poses.keep ? 1 : 0);
  key.add(static_cast<std::uint64_t>(motion.warp));
  key.add(motion.pan_lock ? 1 : 0);
  key.add(motion.at_instant ? 1 : 0);
  if (before) add_view(key, *before);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  auto rec = recording_with(key, time, [&](Recorder& r) {
    return vo ? runner_.warp_blend(r, *va, *vb, mv, t, *vo, pv)
              : runner_.warp_blend_ring(r, *va, *vb, mv, t, slot, pv);
  });
  if (!rec) return std::unexpected(rec.error());
  if (vo) return submit("warp and blend", **rec);
  return submit_ring("warp and blend", **rec, slot, *ring->slot, ring->sync);
}

// --- Profile ---

std::vector<GpuStageSummary> VulkanKernelOps::gpu_profile() {
  return clock_ ? clock_->profile() : std::vector<GpuStageSummary>{};
}

}  // namespace kirari::gpu::vk
