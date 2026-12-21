// Decoded frames ready to read: the planes of FFmpeg's multiplane VkImage read in place (sampleable with
// mutable format: nothing to copy), otherwise a YUV buffer with tight layout, filled from host memory
// (software decoding, tests) by the upload thread, or by the GPU from the image, between begin_vulkan_access
// and end_vulkan_access; an image already copied is read again from its buffer (memo). Then the ingestion.
#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

#include "core/thread.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/io/reduce_weights.h"
#include "kernels/spec/color.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk {

// --- Formats and images ---

namespace detail {

std::expected<kernels::Format, Refusal> kernel_format(PixelFormat format) {
  switch (format) {
    case PixelFormat::Nv12:
      return kernels::Format::Nv12;
    case PixelFormat::P010:
      return kernels::Format::P010;
    case PixelFormat::P016:
      return kernels::Format::P016;
    case PixelFormat::Yuv420p:
      return kernels::Format::Yuv420p;
    case PixelFormat::Yuv420p10:
      return kernels::Format::Yuv420p10;
    case PixelFormat::Yuv444p16:
      return kernels::Format::Yuv444p16;
    default:
      return std::unexpected(
          Refusal{RefusalCode::FormatUnsupported, "decoded frame: RGB format, YUV expected"});
  }
}

std::expected<ColorSpec, Refusal> color_spec(const ColorInfo& color) {
  ColorSpec spec;
  switch (color.matrix) {
    case ColorMatrix::Bt601:
      spec.matrix = kernels::Matrix::Bt601;
      break;
    case ColorMatrix::Bt709:
      spec.matrix = kernels::Matrix::Bt709;
      break;
    case ColorMatrix::Bt2020Ncl:
      spec.matrix = kernels::Matrix::Bt2020Ncl;
      break;
    case ColorMatrix::Rgb:
      return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "decoded frame: RGB matrix on YUV"});
  }
  spec.range = color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited;
  spec.siting = color.siting == ChromaSiting::Center    ? kernels::Siting::Center
                : color.siting == ChromaSiting::TopLeft ? kernels::Siting::TopLeft
                                                        : kernels::Siting::Left;
  return spec;
}

VkImage to_image(std::uintptr_t handle) {
  return from_bits<VkImage>(handle);
}

VkSemaphore to_semaphore(std::uintptr_t handle) {
  return from_bits<VkSemaphore>(handle);
}

std::uint64_t image_bits(VkImage image) {
  return to_bits(image);
}

std::uint32_t plane_copies(const YuvView& v, std::array<PlaneCopy, 3>& out) {
  const kernels::FormatInfo info = kernels::info(v.format);
  const auto bytes = static_cast<std::uint32_t>(info.bytes);
  const std::uint32_t cw = chroma_width(v.format, v.width);
  const std::uint32_t ch = chroma_height(v.format, v.height);
  out[0] = {.width = v.width, .height = v.height, .texel = bytes, .dst = v.layout.luma};
  if (info.interleaved) {
    out[1] = {.width = cw, .height = ch, .texel = 2 * bytes, .dst = v.layout.cb};
    return 2;
  }
  out[1] = {.width = cw, .height = ch, .texel = bytes, .dst = v.layout.cb};
  out[2] = {.width = cw, .height = ch, .texel = bytes, .dst = v.layout.cr};
  return 3;
}

}  // namespace detail

namespace {

using detail::add_view;
using detail::handle_bits;
using detail::image_bits;
using detail::plane_copies;
using detail::PlaneCopy;
using detail::tensor_view;
using detail::to_semaphore;

std::unexpected<Refusal> refuse_frame(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

}  // namespace

// --- Transfer memory ---

std::expected<std::size_t, Refusal> VulkanKernelOps::staging_for(kernels::Format format, std::uint32_t width,
                                                                 std::uint32_t height, MemoryUse use,
                                                                 std::size_t avoid) {
  const auto completed = queue_.completed();
  if (!completed) return std::unexpected(completed.error());
  const std::uint64_t uploaded = uploads_done();
  ++staging_uses_;
  std::size_t same = 0;
  std::size_t oldest = SIZE_MAX;
  std::size_t held_free = SIZE_MAX;  // free, but its image still lives
  std::size_t spare = SIZE_MAX;      // free, of another shape and unused for a long time
  // Free: the queue has finished reading it, and the upload thread writing to it.
  const auto free = [&](const Staging& s) { return s.busy_until <= *completed && s.upload <= uploaded; };
  for (std::size_t k = 0; k < staging_.size(); ++k) {
    Staging& s = staging_[k];
    if (k == avoid) continue;
    if (s.format != format || s.width != width || s.height != height || s.buffer.use() != use) {
      if (spare == SIZE_MAX && free(s) && staging_uses_ - s.used > kStagingIdleUses) spare = k;
      continue;
    }
    ++same;
    if (free(s)) {
      // A free buffer whose image still lives keeps its memo for a reread: another free one goes first.
      if (s.held_ptr == nullptr || s.held.expired()) {
        s.used = staging_uses_;
        return k;
      }
      if (held_free == SIZE_MAX) held_free = k;
      continue;
    }
    if (oldest == SIZE_MAX || s.busy_until < staging_[oldest].busy_until) oldest = k;
  }
  if (held_free != SIZE_MAX) {
    staging_[held_free].used = staging_uses_;
    return held_free;
  }
  if (same >= kStagingSlots && oldest != SIZE_MAX) {
    // All busy: the oldest is freed first (host wait counted, rare), and its upload if one is left.
    if (auto ok = context_.wait_on_host(queue_.at(staging_[oldest].busy_until)); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = uploads_wait(); !ok) return std::unexpected(ok.error());
    staging_[oldest].used = staging_uses_;
    return oldest;
  }
  auto layout = tight_layout(format, width, height);
  if (!layout) return detail::contract_refusal(layout.error());
  auto buffer = Buffer::create(context_, memory_, layout->bytes, use);
  if (!buffer) return std::unexpected(buffer.error());
  Staging made{.format = format,
               .width = width,
               .height = height,
               .buffer = std::move(*buffer),
               .layout = *layout,
               .used = staging_uses_};
  if (spare != SIZE_MAX) {
    // A free buffer of another shape (previous file, other size) gives up its place: the transfer buffers do
    // not pile up from one file to the next. Its destruction goes into the log, which forgets the recordings
    // that tied it.
    staging_[spare] = std::move(made);
    return spare;
  }
  staging_.push_back(std::move(made));
  return staging_.size() - 1;
}

std::optional<std::size_t> VulkanKernelOps::memo_for(const DecodedFrame& frame, kernels::Format format,
                                                     std::uint32_t width, std::uint32_t height,
                                                     std::size_t avoid) const {
  for (std::size_t k = 0; k < staging_.size(); ++k) {
    const Staging& s = staging_[k];
    if (k == avoid || s.held_ptr != frame.data.get() || s.held.expired()) continue;
    if (s.format == format && s.width == width && s.height == height) return k;
  }
  return std::nullopt;
}

// --- Sources and uploads ---

std::expected<VulkanKernelOps::Source, Refusal> VulkanKernelOps::source(const DecodedFrame& frame,
                                                                        std::size_t avoid, bool direct) {
  if (frame.data == nullptr) return refuse_frame(RefusalCode::ShapeInvalid, "decoded frame without data");
  auto format = detail::kernel_format(frame.format);
  if (!format) return std::unexpected(format.error());
  if (!kernels::valid_frame_dimension(frame.width) || !kernels::valid_frame_dimension(frame.height)) {
    return refuse_frame(RefusalCode::ShapeInvalid,
                        std::format("decoded frame {}x{}: even dimensions in [2, {}] expected", frame.width,
                                    frame.height, kernels::kMaxDimension));
  }
  const auto w = static_cast<std::uint32_t>(frame.width);
  const auto h = static_cast<std::uint32_t>(frame.height);
  const FrameMemory memory = frame.data->memory();
  if (memory != FrameMemory::Host && memory != FrameMemory::Vulkan) {
    return refuse_frame(RefusalCode::FormatUnsupported, "decoded frame outside host or Vulkan memory");
  }
  Source src;
  if (memory == FrameMemory::Vulkan) {
    src.image = detail::to_image(frame.data->native_plane(0));
    if (src.image == VK_NULL_HANDLE)
      return refuse_frame(RefusalCode::ShapeInvalid, "Vulkan frame without a VkImage");
    if (const std::uintptr_t pool = frame.data->native_pool_id(); pool != pool_id_) {
      // New file, stream that changes size: the old pool is returned, its images can disappear and their
      // handles come back in the new one; its views go before it.
      release_plane_views();
      pool_ = frame.data->native_pool();
      pool_id_ = pool;
      ++pool_generation_;
    }
    src.pool = pool_generation_;
  }
  if (const std::optional<std::size_t> memo = memo_for(frame, *format, w, h, avoid)) {
    // The image is already in this buffer, which the queue reads in order: neither copy nor access.
    const Staging& s = staging_[*memo];
    staging_[*memo].used = ++staging_uses_;
    src.view = {.buffer = s.buffer.view(), .format = *format, .width = w, .height = h, .layout = s.layout};
    src.staging = *memo;
    src.image = VK_NULL_HANDLE;
    src.pool = 0;
    return src;
  }
  if (memory == FrameMemory::Vulkan) {
    auto access = frame.data->begin_vulkan_access();
    if (!access) return std::unexpected(access.error());
    src.access = *access;
    if (direct && reads_in_place(*access, *format)) {
      auto planes = plane_views_for(src.image, *format, w, h);
      if (planes) {
        src.planes = *planes;
        src.staging = SIZE_MAX;
        return src;
      }
      // The views cannot be created (rare: device short of memory): the copy takes over, access stays open
      // for it as for an image that cannot be read in place.
    }
  }
  const MemoryUse use = memory == FrameMemory::Host ? MemoryUse::Upload : MemoryUse::Device;
  auto slot = staging_for(*format, w, h, use, avoid);
  if (!slot) {
    if (src.access) frame.data->end_vulkan_access(src.access->state, false);
    return std::unexpected(slot.error());
  }
  Staging& s = staging_[*slot];
  s.held_ptr = nullptr;  // the buffer changes image: the memo drops until the submission
  s.held.reset();
  src.view = {.buffer = s.buffer.view(), .format = *format, .width = w, .height = h, .layout = s.layout};
  src.staging = *slot;
  if (memory == FrameMemory::Vulkan) return src;
  std::array<PlaneCopy, 3> planes{};
  const std::uint32_t count = plane_copies(src.view, planes);
  if (frame.data->plane_count() != static_cast<int>(count)) {
    return refuse_frame(RefusalCode::ShapeInvalid, "host frame: unexpected number of planes");
  }
  std::array<UploadPlane, 3> copies{};
  for (std::uint32_t p = 0; p < count; ++p) {
    const PlaneCopy& pc = planes[p];
    const std::span<const std::byte> in = frame.data->host_plane(static_cast<int>(p));
    const std::size_t stride = frame.data->host_stride(static_cast<int>(p));
    const std::size_t row = std::size_t{pc.width} * pc.texel;
    if (stride < row || in.size() < (stride * (pc.height - 1)) + row) {
      return refuse_frame(RefusalCode::ShapeInvalid, std::format("host frame: plane {} too short", p));
    }
    copies[p] = {.in = in.data(),
                 .stride = stride,
                 .out = s.buffer.mapped() + pc.dst.offset,
                 .pitch = pc.dst.pitch,
                 .row = static_cast<std::uint32_t>(row),
                 .rows = pc.height};
  }
  // The copy is done on the upload thread while this thread records what follows; the batch waits for it
  // before leaving (uploads_wait).
  if (auto ok = upload(frame, *slot, std::span(copies).first(count)); !ok) return std::unexpected(ok.error());
  return src;
}

std::expected<void, Refusal> VulkanKernelOps::upload(const DecodedFrame& frame, std::size_t slot,
                                                     std::span<const UploadPlane> planes) {
  if (!upload_thread_.joinable()) {
    auto thread = start_thread(
        "upload", ThreadReport([this](const Refusal& refusal) {
          const std::scoped_lock lock(uploads_mutex_);
          if (!upload_failure_) upload_failure_ = refusal;
          uploads_finished_.notify_all();
        }),
        [this](const std::stop_token& stop, const ThreadReport& /*report*/) { serve_uploads(stop); });
    if (!thread) return std::unexpected(std::move(thread.error()));
    upload_thread_ = std::move(*thread);
  }
  const auto job = [&] {
    Upload made{.frame = frame.data, .planes = {}, .count = static_cast<std::uint32_t>(planes.size())};
    std::ranges::copy(planes, made.planes.begin());
    return made;
  };
  if (!uploads_.try_push(job())) {
    // Full box: the queued uploads are waited for (the GPU thread is ahead), then ours goes in.
    if (auto ok = uploads_wait(); !ok) return ok;
    if (!uploads_.try_push(job()))
      return refuse_frame(RefusalCode::ThreadUnavailable, "upload thread: box full after the wait");
  }
  const std::scoped_lock lock(uploads_mutex_);
  if (upload_failure_) return std::unexpected(*upload_failure_);
  staging_[slot].upload = ++uploads_queued_;
  return {};
}

void VulkanKernelOps::serve_uploads(const std::stop_token& stop) {
  // Each queued upload is done, even when stopping: the batch may be waiting for it.
  while (std::optional<Inbox<Upload>::Message> message = uploads_.wait(stop)) {
    std::optional<Upload> job(std::get<Upload>(std::move(*message)));
    for (std::uint32_t p = 0; p < job->count; ++p) {
      const UploadPlane& plane = job->planes[p];
      for (std::uint32_t y = 0; y < plane.rows; ++y) {
        std::memcpy(plane.out + (std::size_t{y} * plane.pitch), plane.in + (std::size_t{y} * plane.stride),
                    plane.row);
      }
    }
    job.reset();  // the image is returned before announcing the upload done
    {
      const std::scoped_lock lock(uploads_mutex_);
      ++uploads_done_;
    }
    uploads_finished_.notify_all();
  }
}

std::expected<void, Refusal> VulkanKernelOps::uploads_wait() {
  std::unique_lock lock(uploads_mutex_);
  uploads_finished_.wait(lock, [&] { return uploads_done_ >= uploads_queued_ || upload_failure_; });
  if (upload_failure_) return std::unexpected(*upload_failure_);
  return {};
}

std::uint64_t VulkanKernelOps::uploads_done() const {
  const std::scoped_lock lock(uploads_mutex_);
  return uploads_done_;
}

std::uint64_t VulkanKernelOps::uploads_queued() const {
  const std::scoped_lock lock(uploads_mutex_);
  return uploads_queued_;
}

std::size_t VulkanKernelOps::uploads_pending() const {
  const std::scoped_lock lock(uploads_mutex_);
  // The upload thread can finish an upload before the sender has counted it (++uploads_queued_ follows
  // try_push): the difference briefly goes below zero.
  return uploads_queued_ > uploads_done_ ? static_cast<std::size_t>(uploads_queued_ - uploads_done_) : 0;
}

// --- Ingestion ---

std::expected<void, Refusal> VulkanKernelOps::submit_frames(Recording& recording, std::span<Source> sources,
                                                            std::span<const DecodedFrame* const> frames) {
  detail::AccessGuard guard;
  waits_.clear();
  signals_.clear();
  VulkanImageState after{.layout = VK_IMAGE_LAYOUT_GENERAL};
  for (std::size_t k = 0; k < sources.size(); ++k) {
    const std::optional<VulkanImageAccess>& access = sources[k].access;
    if (!access) continue;
    const VulkanImageAccess& a = *access;
    guard.hold(frames[k]->data.get(), a.state);
    waits_.push_back({.semaphore = to_semaphore(a.semaphore), .value = a.wait_value});
    signals_.push_back({.semaphore = to_semaphore(a.semaphore), .value = a.signal_value});
    if (a.state.queue_family != VK_QUEUE_FAMILY_IGNORED) after.queue_family = context_.queue_family();
  }
  std::expected<void, Refusal> ok;
  {  // the end timestamp leaves in the same batch as the ingestion (VulkanKernelOps::submit)
    const StageClock::Scope timed(clock_.get(), "ingestion");
    ok = queue_.submit(recording, waits_, signals_, clock_ == nullptr);
  }
  if (ok && clock_ != nullptr && !signals_.empty()) ok = queue_.flush();
  guard.release_all(after, ok.has_value());
  if (!ok) return ok;
  const std::uint64_t value = queue_.ticket();
  for (std::size_t k = 0; k < sources.size(); ++k) {
    retained_.push_back({.frame = frames[k]->data, .until = value});
    if (sources[k].staging == SIZE_MAX) continue;  // read in place
    Staging& s = staging_[sources[k].staging];
    s.busy_until = value;
    s.held_ptr = frames[k]->data.get();  // the copy is on its way: the next read reads it again
    s.held = frames[k]->data;
  }
  reclaim();
  return {};
}

void VulkanKernelOps::add_source(OpKey& key, const Source& src) {
  key.add(handle_bits(src.view.buffer.buffer)).add(image_bits(src.image)).add(src.pool);
  key.add(src.access ? src.access->state.layout : 0).add(src.access ? src.access->state.queue_family : 0);
  key.add(src.planes ? 1 : 0);  // the plane views follow (image, pool)
}

std::expected<void, Refusal> VulkanKernelOps::ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                                     const Tensor& rgb) {
  auto dst = tensor_view(rgb, 3, "ingestion: RGB tensor");
  if (!dst) return std::unexpected(dst.error());
  auto color = detail::color_spec(frame.color);
  if (!color) return std::unexpected(color.error());
  pair_levels_ = kernels::pair_levels(color->range);  // the pair measurements follow the source's range
  pair_k_ = kernels::coefficients(color->matrix);     // and its matrix
  const kernels::Filter chroma = spec.chroma;
  // Tensor smaller than the image: fused reduction, the whole image goes through an F32 tensor of the
  // recording then through the reduce_weights tables.
  const bool reduced =
      std::cmp_not_equal(dst->width, frame.width) || std::cmp_not_equal(dst->height, frame.height);
  if (std::cmp_greater(dst->width, frame.width) || std::cmp_greater(dst->height, frame.height)) {
    return refuse_frame(RefusalCode::ShapeInvalid,
                        std::format("ingestion: frame {}x{}, tensor {}x{} larger", frame.width, frame.height,
                                    dst->width, dst->height));
  }
  auto src = source(frame);
  if (!src) return std::unexpected(src.error());
  detail::AccessGuard pending;
  if (src->access) pending.hold(frame.data.get(), src->access->state);
  OpKey key;
  key.add(OpCode::Ingest);
  add_source(key, *src);
  add_view(key, *dst);
  key.add(static_cast<std::uint64_t>(color->matrix)).add(static_cast<std::uint64_t>(color->range));
  key.add(static_cast<std::uint64_t>(color->siting)).add(static_cast<std::uint64_t>(chroma));
  if (reduced) {
    key.add(static_cast<std::uint64_t>(spec.reduce.kind));
    key.add(std::bit_cast<std::uint32_t>(spec.reduce.b)).add(std::bit_cast<std::uint32_t>(spec.reduce.c));
  }
  key.add(spec.deband ? 1 : 0);
  auto rec = recording(key, [&](Recorder& r) -> Done {
    if (auto ok = prepare_image(r, *src); !ok) return ok;
    // Work of this run only (the chroma, the image before reduction, the image before debanding): one set for
    // all images of the pool.
    r.share_scratch(&ingest_scratch_);
    // Debanding: the image ingested into a work buffer, which the debanding writes into the tensor, in one
    // pass instead of two (KernelOps::deband debands in place, through a copy back).
    TensorView target = *dst;
    if (spec.deband) {
      auto work = r.scratch(tensor_bytes(dst->width, dst->height, 3, dst->precision));
      if (!work) return std::unexpected(work.error());
      target.buffer = *work;
    }
    const auto ingest = [&](const TensorView& out) {
      return src->planes ? runner_.ingest(r, *src->planes, *color, out, chroma)
                         : runner_.ingest(r, src->view, *color, out, chroma);
    };
    if (!reduced) {
      if (auto ok = ingest(target); !ok) return ok;
    } else {
      const auto w = static_cast<std::uint32_t>(frame.width);
      const auto h = static_cast<std::uint32_t>(frame.height);
      auto full = r.scratch(tensor_bytes(w, h, 3, Precision::F32));
      if (!full) return std::unexpected(full.error());
      const TensorView image{
          .buffer = *full, .width = w, .height = h, .planes = 3, .precision = Precision::F32};
      if (auto ok = ingest(image); !ok) return ok;
      // The reduction tables, only when the recording is made: computing them at each frame cost 0.33 ms and
      // some 3,000 allocations from 4K to 1080p, for a recording already cached.
      auto wx = reduction_weights(frame.width, static_cast<int>(dst->width), spec.reduce);
      if (!wx) return std::unexpected(wx.error());
      auto wy = reduction_weights(frame.height, static_cast<int>(dst->height), spec.reduce);
      if (!wy) return std::unexpected(wy.error());
      if (auto ok = runner_.resize(r, image, target, *wx, *wy); !ok) return ok;
    }
    return spec.deband ? runner_.deband_into(r, target, *dst) : Done{};
  });
  if (!rec) return std::unexpected(rec.error());
  pending.dismiss();  // submit_frames closes the access, submission made or not
  const std::array frames{&frame};
  std::array sources{*src};
  return submit_frames(**rec, sources, frames);
}

}  // namespace kirari::gpu::vk
