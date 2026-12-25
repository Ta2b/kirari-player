// The export rendered by libplacebo; the contract is in placebo_export.h. The Vulkan Video path is in
// placebo_export_vulkan.cpp.
#include "app/play/export/placebo_export.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <libplacebo/renderer.h>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
}

#include "app/play/export/frame_area.h"
#include "app/play/screen/placebo_impl.h"
#include "core/log.h"
#include "render/display_model.h"

namespace kirari::app::play {

// --- Planes and YUV coding ---

namespace {

// Memory alignment of a buffer: that of the host pointers Vulkan can import (VK_EXT_external_memory_host), so
// that the readback writes directly into it.
constexpr std::size_t kHostAlign = 4096;
// Minimal line pitch: that of FFmpeg's CUDA frames, which NVENC registers as is.
constexpr std::size_t kPitchAlign = 256;
// A device buffer's memory as CUDA imports it: POSIX descriptor, or NT HANDLE.
#if defined(_WIN32)
constexpr pl_handle_type kCudaHandle = PL_HANDLE_WIN32;
#else
constexpr pl_handle_type kCudaHandle = PL_HANDLE_FD;
#endif

std::size_t align_up(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// An output plane: its texture format, its components (Y = 0, Cb = 1, Cr = 2) and its subsampling.
struct PlaneFormat {
  const char* format;
  int components;
  std::array<int, 2> mapping;
  int divisor;  // 2 for 4:2:0 chroma
};

std::vector<PlaneFormat> planes_of(exporter::Layout layout) {
  switch (layout) {
    case exporter::Layout::P010:
      return {{"r16", 1, {0, 0}, 1}, {"rg16", 2, {1, 2}, 2}};
    case exporter::Layout::Nv12:
      return {{"r8", 1, {0, 0}, 1}, {"rg8", 2, {1, 2}, 2}};
    case exporter::Layout::Yuv420p10:
      return {{"r16", 1, {0, 0}, 1}, {"r16", 1, {1, 0}, 2}, {"r16", 1, {2, 0}, 2}};
  }
  return {};
}

// The output's YUV coding: matrix and levels of the frames' colour, depth of the layout (P010: 10 bits in the
// high bits of 16; packed: the texture places them there itself, rx10).
pl_color_repr repr_of(exporter::Layout layout, const ColorInfo& color, bool packed) {
  pl_color_repr repr{};
  switch (color.matrix) {
    case ColorMatrix::Bt601:
      repr.sys = PL_COLOR_SYSTEM_BT_601;
      break;
    case ColorMatrix::Bt2020Ncl:
      repr.sys = PL_COLOR_SYSTEM_BT_2020_NC;
      break;
    case ColorMatrix::Bt709:
    case ColorMatrix::Rgb:
      repr.sys = PL_COLOR_SYSTEM_BT_709;
      break;
  }
  repr.levels = color.range == ColorRange::Full ? PL_COLOR_LEVELS_FULL : PL_COLOR_LEVELS_LIMITED;
  repr.alpha = PL_ALPHA_NONE;
  switch (layout) {
    case exporter::Layout::P010:
      repr.bits = packed ? pl_bit_encoding{.sample_depth = 10, .color_depth = 10, .bit_shift = 0}
                         : pl_bit_encoding{.sample_depth = 16, .color_depth = 10, .bit_shift = 6};
      break;
    case exporter::Layout::Yuv420p10:
      repr.bits = {.sample_depth = 16, .color_depth = 10, .bit_shift = 0};
      break;
    case exporter::Layout::Nv12:
      repr.bits = {.sample_depth = 8, .color_depth = 8, .bit_shift = 0};
      break;
  }
  return repr;
}

pl_chroma_location chroma_of(ChromaSiting siting) {
  switch (siting) {
    case ChromaSiting::Left:
      return PL_CHROMA_LEFT;
    case ChromaSiting::Center:
      return PL_CHROMA_CENTER;
    case ChromaSiting::TopLeft:
      return PL_CHROMA_TOP_LEFT;
  }
  return PL_CHROMA_LEFT;
}

}  // namespace

// --- Opening and closing ---

int export_cuda_ordinal(const GpuDevice& device) {
  if (device.vendor() != GpuVendor::Nvidia) return -1;
  auto driver = media::CudaDriver::load();
  if (!driver) return -1;
  auto ordinal = (*driver)->ordinal_of(device.uuid);
  return ordinal ? *ordinal : -1;
}

FrameExport::FrameExport(PlaceboScreen& screen, const FrameExportSetup& setup)
    : screen_(screen),
      setup_(setup),
      buffers_(std::span(storage_).first(std::clamp<std::size_t>(setup.buffers, 1, kMaxBuffers))) {
  grain_->set_strength(std::clamp(setup.grain_percent, 0, 100) / 100.0);
}

std::expected<std::unique_ptr<FrameExport>, Refusal> FrameExport::open(PlaceboScreen& screen,
                                                                       const FrameExportSetup& setup) {
  std::unique_ptr<FrameExport> out(new FrameExport(screen, setup));
  const PlaceboScreen::Impl& s = *screen.impl_;
  const pl_gpu gpu = s.vk->gpu;
  out->renderer_ = pl_renderer_create(s.log, gpu);
  if (out->renderer_ == nullptr) return refuse(RefusalCode::VendorCallFailed, "export: pl_renderer_create");
  if (setup.grade) {
    if (auto opened = out->open_grade(gpu); !opened) return std::unexpected(std::move(opened.error()));
  }
  // Sharpening asked for and unreadable stops the export: the file would differ from playback.
  if (setup.sharpness > 0) {
    auto sharpen = render::Sharpen::create(gpu);
    if (!sharpen) return std::unexpected(std::move(sharpen.error()));
    sharpen->set_strength(std::clamp(setup.sharpness, 0, 100) / 100.0);
    out->sharpen_.emplace(std::move(*sharpen));
  }
  const std::vector<PlaneFormat> planes = planes_of(setup.layout);
  out->plane_count_ = static_cast<int>(planes.size());
  const std::size_t pitch_align = std::max(kPitchAlign, gpu->limits.align_tex_xfer_pitch);
  const std::size_t offset_align = std::max<std::size_t>(1, gpu->limits.align_tex_xfer_offset);
  std::size_t end = 0;
  for (std::size_t p = 0; p < planes.size(); ++p) {
    const PlaneFormat& plane = planes[p];
    const pl_fmt format = pl_find_named_fmt(gpu, plane.format);
    constexpr auto kNeeded = static_cast<pl_fmt_caps>(PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    if (format == nullptr || (format->caps & kNeeded) != kNeeded)
      return refuse(RefusalCode::FeatureUnavailable,
                    std::format("export: texture {} without render or readback on this GPU", plane.format));
    pl_tex_params params{};
    params.w = setup.width / plane.divisor;
    params.h = setup.height / plane.divisor;
    params.format = format;
    params.renderable = true;
    params.host_readable = true;
    for (auto& set : out->planes_) {
      set[p] = pl_tex_create(gpu, &params);
      if (set[p] == nullptr) return refuse(RefusalCode::VendorCallFailed, "export: pl_tex_create");
    }
    // The planes one after the other, at the same pitch (interleaved chroma has as many bytes per line as
    // luma): the layout of FFmpeg's CUDA frames, which NVENC reads with a single registration.
    if (end % offset_align != 0)
      return refuse(
          RefusalCode::FeatureUnavailable,
          std::format("export: plane {} at offset {}, multiple of {} expected", p, end, offset_align));
    out->offsets_[p] = end;
    out->row_bytes_[p] = static_cast<std::size_t>(params.w) * format->texel_size;
    out->rows_[p] = params.h;
    out->pitches_[p] = align_up(out->row_bytes_[p], pitch_align);
    end = out->offsets_[p] + out->pitches_[p] * static_cast<std::size_t>(params.h);
  }
  out->bytes_ = align_up(end, kHostAlign);
  out->async_ = gpu->limits.callbacks;
  const auto log = log_channel("export");
  if (setup.vulkan_frames != nullptr) {
    if (auto opened = out->open_vulkan(gpu, setup.vulkan_frames)) {
      log->info("export: frames rendered into the Vulkan Video encoder's frames, on the GPU");
      return out;
    } else {
      log->warn("export: host buffers, the encoder will upload its frames: {}", opened.error().detail);
      out->close_vulkan(gpu);
    }
  }
  if (setup.cuda_frames != nullptr) {
    if (auto opened = out->open_cuda(gpu, setup.cuda_frames)) {
      log->info("export: frames rendered in CUDA memory, copied on the GPU into the encoder's frames");
      return out;
    } else {
      log->warn("export: host buffers, the encoder will upload its frames: {}", opened.error().detail);
      out->close_cuda(gpu);
    }
  }
  for (Buffer& buffer : out->buffers_) {
    buffer.data =
        static_cast<std::uint8_t*>(::operator new[](out->bytes_, std::align_val_t{kHostAlign}, std::nothrow));
    if (buffer.data == nullptr)
      return refuse(RefusalCode::GpuMemoryExhausted, "export: host memory of the buffers");
  }
  return out;
}

namespace {

// The export's grade, its own (the screen keeps its own), with its LUT stack.
std::expected<render::Grade, Refusal> made_grade(pl_gpu gpu, const FrameExportSetup& setup) {
  auto grade = render::Grade::create(gpu, render::Grade::Target::Yuv);
  if (!grade) return std::unexpected(std::move(grade.error()));
  if (auto set = grade->set_looks(setup.looks); !set) return std::unexpected(std::move(set.error()));
  return grade;
}

}  // namespace

std::optional<Refusal> FrameExport::grade_problem(PlaceboScreen& screen, const FrameExportSetup& setup) {
  if (!setup.grade) return std::nullopt;
  auto grade = made_grade(screen.impl_->vk->gpu, setup);
  if (!grade) return std::move(grade.error());
  return std::nullopt;
}

// Its parameters and the exported frame rate. In PQ, the last pass compresses towards the file's peak as
// playback does towards the screen's, at the content's reference white (203 nits: PQ goes through as is, as
// under Windows).
std::expected<void, Refusal> FrameExport::open_grade(pl_gpu gpu) {
  if (!setup_.grade) return {};
  auto grade = made_grade(gpu, setup_);
  if (!grade) return std::unexpected(std::move(grade.error()));
  const render::GradeParams& params = *setup_.grade;
  grade->set_params(params);
  if (setup_.grade_pq) {
    grade->set_kwin_match(
        render::Grade::KwinMatch{.reference = render::kContentReferenceNits, .peak = params.peak});
    graded_color_ = pl_color_space_hdr10;
    graded_color_.hdr.max_luma = static_cast<float>(params.peak);
    graded_color_.hdr.max_cll = static_cast<float>(params.peak);
  } else {
    graded_color_ = pl_color_space_bt709;  // BT.1886: the SDR grade takes the 2.4 exponent there
  }
  grade_.emplace(std::move(*grade));
  log_channel("export")->info("export: anime HDR grade, output {} (peak {:.0f} nits)",
                              setup_.grade_pq ? "HDR10" : "SDR BT.709", params.peak);
  return {};
}

std::expected<void, Refusal> FrameExport::open_cuda(pl_gpu gpu, AVBufferRef* frames) {
  if ((gpu->export_caps.buf & kCudaHandle) == 0)
    return refuse(RefusalCode::FeatureUnavailable, "Vulkan buffers not exportable to CUDA");
  auto driver = media::CudaDriver::load();
  if (!driver) return std::unexpected(driver.error());
  auto ordinal = (*driver)->ordinal_of(screen_.device().uuid);
  if (!ordinal) return std::unexpected(ordinal.error());
  auto primary = (*driver)->retain_primary(*ordinal);
  if (!primary) return std::unexpected(primary.error());
  cuda_ = Cuda{.driver = *driver, .primary = *primary};
  auto stream = (*driver)->create_stream(primary->context);
  if (!stream) return std::unexpected(stream.error());
  cuda_->stream = *stream;
  cuda_->frames = av_buffer_ref(frames);
  if (cuda_->frames == nullptr) return refuse(RefusalCode::GpuMemoryExhausted, "encoder frames context");
  for (Buffer& buffer : buffers_) {
    pl_buf_params params{};
    params.size = bytes_;
    params.memory_type = PL_BUF_MEM_DEVICE;
    params.export_handle = kCudaHandle;
    buffer.buf = pl_buf_create(gpu, &params);
    if (buffer.buf == nullptr) return refuse(RefusalCode::GpuMemoryExhausted, "exported device buffer");
    const pl_shared_mem& mem = buffer.buf->shared_mem;
#if defined(_WIN32)
    const auto handle = std::bit_cast<std::uintptr_t>(mem.handle.handle);
#else
    const auto handle = static_cast<std::uintptr_t>(mem.handle.fd);
#endif
    // Non-dedicated allocation: libplacebo only reserves VkMemoryDedicatedAllocateInfo for images.
    auto memory = (*driver)->import_memory(primary->context, handle, mem.size, mem.offset, bytes_, false);
    if (!memory) return std::unexpected(memory.error());
    buffer.memory = std::move(*memory);
  }
  return {};
}

void FrameExport::close_cuda(pl_gpu gpu) {
  if (cuda_) {
    // The copies are all finished (deliver_cuda waits for them): the frames go back to the pool.
    cuda_->pending.clear();
    if (cuda_->stream != 0) cuda_->driver->destroy_stream(cuda_->primary.context, cuda_->stream);
    av_buffer_unref(&cuda_->frames);
  }
  for (Buffer& buffer : buffers_) {
    buffer.memory.owner.reset();  // CUDA returns the memory before Vulkan frees it
    pl_buf_destroy(gpu, &buffer.buf);
  }
  cuda_.reset();  // the primary context last
}

FrameExport::~FrameExport() {
  const pl_gpu gpu = screen_.impl_->vk->gpu;
  pl_gpu_finish(gpu);  // the copies in progress write into the buffers: finished before returning them
  for (const Buffer& buffer : buffers_) {
    if (buffer.data != nullptr) ::operator delete[](buffer.data, std::align_val_t{kHostAlign});
  }
  close_cuda(gpu);
  close_vulkan(gpu);
  for (auto& set : planes_) {
    for (pl_tex& tex : set) pl_tex_destroy(gpu, &tex);
  }
  pl_renderer_destroy(&renderer_);
}

// --- Rendering and readback ---

bool FrameExport::has_room() const {
  if (vulkan_) return vulkan_->pending.size() < buffers_.size();
  if (cuda_ && cuda_->pending.size() >= buffers_.size())
    return false;  // the writing takes no more: rendering suspended
  return std::ranges::any_of(buffers_, [](const Buffer& b) { return !b.in_flight && !b.held.load(); });
}

pl_render_params export_render_params() {
  pl_render_params params = pl_render_high_quality_params;
  // libplacebo's plain clear writes nothing in planes closed to transfers, and an encoder's own frames do not
  // promise more than rendering.
  params.border = PL_CLEAR_TILES;
  for (auto& tile : params.tile_colors) std::ranges::fill(tile, 0.0F);
  return params;
}

FrameExport::Converted FrameExport::render(const RingFrame& frame, double shape,
                                           std::span<const pl_tex> targets, bool packed) {
  PlaceboScreen::Impl& s = *screen_.impl_;
  const pl_gpu gpu = s.vk->gpu;
  const auto given_back = [&](std::optional<Refusal> failure) {
    return Converted{.freed = s.ring.retire(gpu, frame), .failure = std::move(failure)};
  };
  auto tex = s.ring.acquire(gpu, frame);
  if (!tex) return given_back(std::move(tex.error()));

  pl_frame image{};
  image.num_planes = 1;
  image.planes[0].texture = *tex;
  image.planes[0].components = 3;
  for (int c = 0; c < 3; ++c) image.planes[0].component_mapping[c] = c;
  image.repr = pl_color_repr_rgb;
  image.color = s.source;
  image.crop = {0, 0, static_cast<float>((*tex)->params.w), static_cast<float>((*tex)->params.h)};

  pl_frame target{};
  const std::vector<PlaneFormat> planes = planes_of(setup_.layout);
  target.num_planes = static_cast<int>(targets.size());
  for (std::size_t p = 0; p < targets.size() && p < planes.size(); ++p) {
    pl_plane& plane = target.planes[p];
    plane.texture = targets[p];
    plane.components = planes[p].components;
    for (int c = 0; c < planes[p].components; ++c)
      plane.component_mapping[c] = planes[p].mapping[static_cast<std::size_t>(c)];
  }
  target.repr = repr_of(setup_.layout, setup_.color, packed);
  // Without a grade, the ring's colour without conversion; with one, the grade's target (HDR10 or BT.709).
  target.color = grade_ ? graded_color_ : s.source;
  const FrameArea area = frame_area(static_cast<double>(pl_rect2df_aspect(&image.crop)) * shape,
                                    static_cast<double>(setup_.width) / setup_.height,
                                    {.width = setup_.width, .height = setup_.height});
  target.crop = {static_cast<float>(area.x0), static_cast<float>(area.y0), static_cast<float>(area.x1),
                 static_cast<float>(area.y1)};
  pl_frame_set_chroma_location(&target, chroma_of(setup_.color.siting));

  // Debanding as on screen (PlaceboScreen::Impl::compose): the Debanding box, on a frame the engine did not
  // deband, without grain under the grade, which would stretch it in dark flat areas.
  pl_render_params params = export_render_params();
  static const pl_deband_params kQuietDeband = [] {
    pl_deband_params quiet = pl_deband_default_params;
    quiet.grain = 0.0F;
    return quiet;
  }();
  params.deband_params = nullptr;
  if (setup_.deband && !frame.debanded && frame.graded == 0)
    params.deband_params = grade_ ? &kQuietDeband : &pl_deband_default_params;
  // Exported in the source's own space (no grade): nothing to tone map, and a measured peak above the
  // announced one must not compress the highlights the file carries as they are.
  if (pl_color_space_equal(&image.color, &target.color)) params.peak_detect_params = nullptr;
  // The screen's order (video_hooks): grain, Anime4K on MAIN, sharpening, then the grade on the output RGB
  // before YCbCr coding.
  std::array<const pl_hook*, 16> hooks{};
  std::size_t count = 0;
  const auto add = [&](std::span<const pl_hook* const> some) {
    for (const pl_hook* hook : some) {
      if (count < hooks.size()) hooks[count++] = hook;
    }
  };
  // AV1 grain first, on the clean frame, as on screen (placebo_screen.cpp); not on a frame already graded in
  // the ring.
  if (const pl_hook* grain = frame.graded ? nullptr : grain_->hook_for(frame.grain.get(), frame.grain_salt);
      grain != nullptr)
    add(std::array{grain});
  // Anime4K on an SDR source only, as on screen: an HDR one would reach its networks PQ-encoded (halos, wrong
  // contrast). The frame is then enlarged by libplacebo's scaling to the same size.
  const bool sdr_source = !pl_color_space_is_hdr(&image.color);
  if (const pl_hook* anime4k = sdr_source ? screen_.anime4k_hook() : nullptr; anime4k != nullptr)
    add(std::array{anime4k});
  if (const pl_hook* sharp = sharpen_ ? sharpen_->hook_for(sdr_source) : nullptr; sharp != nullptr)
    add(std::array{sharp});
  if (grade_) add(grade_->hooks());
  params.hooks = hooks.data();
  params.num_hooks = static_cast<int>(count);
  const bool rendered = pl_render_image(renderer_, &image, &target, &params);
  Converted out = given_back(std::nullopt);  // the copy reads the output textures, not the slot
  if (!rendered) out.failure = Refusal{RefusalCode::VendorCallFailed, "export: pl_render_image"};
  // libplacebo drops a hook that fails and renders all the same: the file would come out without its grade.
  if (grade_ && grade_->failed()) out.failure = Refusal{RefusalCode::VendorCallFailed, "export: HDR grade"};
  return out;
}

FrameExport::Converted FrameExport::convert(const RingFrame& frame, double shape) {
  if (vulkan_) return convert_vulkan(*vulkan_, frame, shape);
  PlaceboScreen::Impl& s = *screen_.impl_;
  const pl_gpu gpu = s.vk->gpu;
  const auto free =
      std::ranges::find_if(buffers_, [](const Buffer& b) { return !b.in_flight && !b.held.load(); });
  if (free == buffers_.end()) {
    return Converted{.freed = s.ring.retire(gpu, frame),
                     .failure = Refusal{RefusalCode::SequenceOrder, "export: no free buffer"}};
  }
  const std::size_t set = next_set_;
  next_set_ = (next_set_ + 1) % kPlaneSets;
  const std::array<pl_tex, 3>& targets = planes_[set];
  Converted out = render(
      frame, shape, std::span<const pl_tex>(targets.data(), static_cast<std::size_t>(plane_count_)), false);
  if (out.failure) return out;
  const std::vector<PlaneFormat> planes = planes_of(setup_.layout);

  Buffer& buffer = *free;
  buffer.set = set;
  buffer.planes_done = 0;
  buffer.in_flight = true;
  buffer.pts_us = frame.pts_us;
  const auto failed = [&](const char* what) {
    pl_gpu_finish(gpu);  // the copies already started still write into the buffer
    buffer.in_flight = false;
    out.failure = Refusal{RefusalCode::VendorCallFailed, std::format("export: {}", what)};
    return out;
  };
  for (std::size_t p = 0; p < planes.size(); ++p) {
    pl_tex_transfer_params download{};
    download.tex = targets[p];
    download.row_pitch = pitches_[p];
    if (buffer.buf != nullptr) {
      download.buf = buffer.buf;  // copy on the GPU; ready when the buffer is no longer in use
      download.buf_offset = offsets_[p];
    } else {
      download.ptr = buffer.data + offsets_[p];
      if (async_) {
        download.callback = [](void* priv) { ++static_cast<Buffer*>(priv)->planes_done; };
        download.priv = &buffer;
      }
    }
    if (!pl_tex_download(gpu, &download)) return failed("pl_tex_download");
  }
  // The buffer goes to CUDA (barrier to the external queue) until its next copy, which takes it back; the
  // encoder only reads it once ready(), and returns it before it is reused.
  if (buffer.buf != nullptr && !pl_buf_export(gpu, buffer.buf)) return failed("pl_buf_export");
  if (!async_ && buffer.buf == nullptr) buffer.planes_done = plane_count_;
  order_.push_back(static_cast<std::size_t>(free - buffers_.begin()));
  pl_gpu_flush(gpu);
  return out;
}

bool FrameExport::ready(Buffer& buffer) {
  const pl_gpu gpu = screen_.impl_->vk->gpu;
  if (buffer.buf != nullptr) return !pl_buf_poll(gpu, buffer.buf, 0);  // copy and export finished
  if (buffer.planes_done >= plane_count_) return true;
  // The callbacks of finished readbacks run during a libplacebo poll.
  static_cast<void>(pl_tex_poll(gpu, planes_[buffer.set][0], 0));
  return buffer.planes_done >= plane_count_;
}

// --- Handing over to the encoder ---

std::expected<bool, Refusal> FrameExport::deliver(const std::function<bool(exporter::Picture&&)>& push) {
  if (vulkan_) return deliver_vulkan(*vulkan_, push);
  if (cuda_) return deliver_cuda(*cuda_, push);
  if (order_.empty()) return false;
  Buffer& buffer = buffers_[order_.front()];
  if (!ready(buffer)) return false;
  exporter::Picture picture;
  for (int p = 0; p < plane_count_; ++p) {
    const auto i = static_cast<std::size_t>(p);
    picture.planes[i] = buffer.data + offsets_[i];
    picture.pitches[i] = static_cast<int>(pitches_[i]);
  }
  picture.bytes = bytes_;
  picture.pts_us = buffer.pts_us;
  picture.release = [&buffer] { buffer.held.store(false); };
  buffer.held.store(true);
  if (!push(std::move(picture))) {
    buffer.held.store(false);
    return false;
  }
  buffer.in_flight = false;
  order_.pop_front();
  return true;
}

std::expected<exporter::OwnedFrame, Refusal> FrameExport::copy_to_pool(const Cuda& c, const Buffer& buffer) {
  exporter::OwnedFrame frame(av_frame_alloc());
  if (!frame) return refuse(RefusalCode::GpuMemoryExhausted, "export: encoder frame");
  // The encoder's pool is unbounded (VideoEncoder): one frame per call, returned to the pool by the writing
  // after encoding.
  if (const int err = av_hwframe_get_buffer(c.frames, frame.get(), 0); err < 0) {
    return refuse(RefusalCode::GpuMemoryExhausted, std::format("export: av_hwframe_get_buffer: {}", err));
  }
  for (int p = 0; p < plane_count_; ++p) {
    const auto i = static_cast<std::size_t>(p);
    if (frame->data[p] == nullptr || frame->linesize[p] < 0 ||
        static_cast<std::size_t>(frame->linesize[p]) < row_bytes_[i]) {
      return refuse(RefusalCode::VendorCallFailed, std::format("export: plane {} of the encoder frame", p));
    }
    // In CUDA memory, data is the device address: FFmpeg does not dereference it.
    auto copied =
        c.driver->copy_2d(c.primary.context, c.stream, std::bit_cast<std::uintptr_t>(frame->data[p]),
                          static_cast<std::size_t>(frame->linesize[p]), buffer.memory.pointer + offsets_[i],
                          pitches_[i], row_bytes_[i], static_cast<std::size_t>(rows_[i]));
    if (!copied) return std::unexpected(copied.error());
  }
  // A few megabytes from device to device: waiting here costs less than an event per frame, and the source
  // buffer goes back free to rendering as soon as it returns.
  if (auto done = c.driver->synchronize(c.primary.context, c.stream); !done)
    return std::unexpected(done.error());
  return frame;
}

std::expected<bool, Refusal> FrameExport::deliver_cuda(Cuda& c,
                                                       const std::function<bool(exporter::Picture&&)>& push) {
  while (!order_.empty() && c.pending.size() < buffers_.size()) {
    Buffer& buffer = buffers_[order_.front()];
    if (!ready(buffer)) break;
    auto copied = copy_to_pool(c, buffer);
    if (!copied) return std::unexpected(copied.error());
    c.pending.push_back({.frame = std::move(*copied), .pts_us = buffer.pts_us});
    buffer.in_flight = false;
    order_.pop_front();
  }
  if (c.pending.empty()) return false;
  Pending& next = c.pending.front();
  exporter::Picture picture;
  picture.pts_us = next.pts_us;
  picture.frame = std::move(next.frame);
  if (!push(std::move(picture))) {
    // Refused: try_push only moves an accepted frame, this one still waits.
    next.frame = std::move(picture.frame);  // NOLINT(bugprone-use-after-move)
    return false;
  }
  c.pending.pop_front();
  return true;
}

}  // namespace kirari::app::play
