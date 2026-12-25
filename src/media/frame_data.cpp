// FFmpeg's decoded image as seen by the chain (frame_data.h): a FrameData over an AVFrame, its planes by
// device, Vulkan access under lock, and the swscale conversion of host images the chain does not read.
#include "media/frame_data.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/cpu.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vulkan.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include "media/av_util.h"
#include "media/color.h"
#include "media/film_grain_av.h"
#include "media/picture_crop.h"
#include "media/video_bounds.h"

namespace kirari::media {
namespace {

// --- Device and format of an image ---

std::optional<FrameMemory> memory_of(const AVFrame& frame) {
  if (frame.hw_frames_ctx == nullptr) return FrameMemory::Host;
  const auto& frames = *reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data);
  switch (frames.device_ctx->type) {
    case AV_HWDEVICE_TYPE_CUDA:
      return FrameMemory::Cuda;
    case AV_HWDEVICE_TYPE_VULKAN:
      return FrameMemory::Vulkan;
    case AV_HWDEVICE_TYPE_D3D11VA:
      return FrameMemory::D3d11;
    case AV_HWDEVICE_TYPE_VAAPI:
      return FrameMemory::VaApi;
    case AV_HWDEVICE_TYPE_VIDEOTOOLBOX:
      return FrameMemory::VideoToolbox;
    default:
      return std::nullopt;
  }
}

AVPixelFormat sw_format_of(const AVFrame& frame) {
  if (frame.hw_frames_ctx == nullptr) return static_cast<AVPixelFormat>(frame.format);
  return reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data)->sw_format;
}

template <class Handle>
std::uintptr_t handle_value(Handle handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<std::uintptr_t>(handle);
  } else {
    return static_cast<std::uintptr_t>(handle);
  }
}

// What a Vulkan image brings: its frames context, which carries the lock, and the AVVkFrame.
struct VulkanParts {
  AVHWFramesContext* frames = nullptr;
  AVVulkanFramesContext* context = nullptr;
  AVVkFrame* image = nullptr;

  void lock() const {
    if (context->lock_frame != nullptr) context->lock_frame(frames, image);
  }
  void unlock() const {
    if (context->unlock_frame != nullptr) context->unlock_frame(frames, image);
  }
};

VulkanParts vulkan_parts(const AVFrame& frame) {
  auto* frames = reinterpret_cast<AVHWFramesContext*>(frame.hw_frames_ctx->data);
  return {.frames = frames,
          .context = static_cast<AVVulkanFramesContext*>(frames->hwctx),
          .image = reinterpret_cast<AVVkFrame*>(frame.data[0])};
}

// --- The image held by an AVFrame ---

// Planes of a hardware image, by API: Cuda: one CUdeviceptr per plane, pitch in bytes in native_pitch;
// Vulkan: plane 0 = the AVVkFrame's multiplane VkImage (only one, otherwise refused), read between
// begin_vulkan_access and end_vulkan_access; D3D11: plane 0 = ID3D11Texture2D*, plane 1 = slice index;
// VA-API: plane 0 = VASurfaceID; VideoToolbox: plane 0 = CVPixelBufferRef.
class AvFrameData final : public FrameData {
 public:
  AvFrameData(FramePtr frame, FrameMemory memory, AVPixelFormat sw_format, ReadyEvent ready)
      : frame_(std::move(frame)), memory_(memory), sw_format_(sw_format), ready_(std::move(ready)) {}

  FrameMemory memory() const override { return memory_; }

  int plane_count() const override {
    switch (memory_) {
      case FrameMemory::Host:
      case FrameMemory::Cuda:
        return av_pix_fmt_count_planes(sw_format_);
      case FrameMemory::D3d11:
        return 2;
      case FrameMemory::Vulkan:
      case FrameMemory::VaApi:
      case FrameMemory::VideoToolbox:
        return 1;
    }
    return 0;
  }

  std::span<const std::byte> host_plane(int plane) const override {
    if (memory_ != FrameMemory::Host || plane < 0 || plane >= plane_count()) return {};
    const auto i = static_cast<std::size_t>(plane);
    const int rows = plane_rows(plane);
    const int row_bytes = av_image_get_linesize(sw_format_, frame_->width, plane);
    if (rows <= 0 || row_bytes <= 0) return {};
    const auto stride = static_cast<std::size_t>(frame_->linesize[i]);
    const std::size_t size =
        stride * static_cast<std::size_t>(rows - 1) + static_cast<std::size_t>(row_bytes);
    return std::as_bytes(std::span(frame_->data[i], size));
  }

  std::size_t host_stride(int plane) const override {
    if (memory_ != FrameMemory::Host || plane < 0 || plane >= plane_count()) return 0;
    return static_cast<std::size_t>(frame_->linesize[static_cast<std::size_t>(plane)]);
  }

  std::uintptr_t native_plane(int plane) const override {
    if (plane < 0 || plane >= plane_count()) return 0;
    const auto i = static_cast<std::size_t>(plane);
    switch (memory_) {
      case FrameMemory::Host:
        return 0;
      case FrameMemory::Cuda:
      case FrameMemory::D3d11:
        return reinterpret_cast<std::uintptr_t>(frame_->data[i]);
      case FrameMemory::Vulkan:
        return handle_value(reinterpret_cast<const AVVkFrame*>(frame_->data[0])->img[i]);
      case FrameMemory::VaApi:
      case FrameMemory::VideoToolbox:
        return reinterpret_cast<std::uintptr_t>(frame_->data[3]);
    }
    return 0;
  }

  std::size_t native_pitch(int plane) const override {
    if (memory_ != FrameMemory::Cuda || plane < 0 || plane >= plane_count()) return 0;
    return static_cast<std::size_t>(frame_->linesize[static_cast<std::size_t>(plane)]);
  }

  std::uintptr_t ready_event() const override { return ready_.handle; }
  std::uint64_t ready_value() const override { return ready_.value; }

  // The lock stays held until end_vulkan_access, as hwcontext_vulkan.h requires around a submission.
  std::expected<VulkanImageAccess, Refusal> begin_vulkan_access() const override {
    if (memory_ != FrameMemory::Vulkan) return FrameData::begin_vulkan_access();
    const VulkanParts vk = vulkan_parts(*frame_);
    vk.lock();
    const AVVkFrame& image = *vk.image;
    return VulkanImageAccess{
        .semaphore = handle_value(image.sem[0]),
        .wait_value = image.sem_value[0],
        .signal_value = image.sem_value[0] + 1,
        .state = {.layout = static_cast<std::uint32_t>(image.layout[0]),
                  .queue_family = image.queue_family[0]},
        .usage = static_cast<std::uint32_t>(vk.context->usage),
        .flags = static_cast<std::uint32_t>(vk.context->img_flags),
        .format = static_cast<std::uint32_t>(vk.context->format[0]),
    };
  }

  void end_vulkan_access(const VulkanImageState& after, bool submitted) const override {
    if (memory_ != FrameMemory::Vulkan) return;
    const VulkanParts vk = vulkan_parts(*frame_);
    if (submitted) {
      AVVkFrame& image = *vk.image;
      image.sem_value[0] += 1;
      image.layout[0] = static_cast<VkImageLayout>(after.layout);
      image.queue_family[0] = after.queue_family;
      image.access[0] = VK_ACCESS_2_NONE;  // the signaled submission makes everything visible
    }
    vk.unlock();
  }

  std::uintptr_t native_pool_id() const override {
    if (frame_->hw_frames_ctx == nullptr) return 0;
    return reinterpret_cast<std::uintptr_t>(frame_->hw_frames_ctx->data);
  }

  // A reference to FFmpeg's frames context, which carries the pool: the returned pointer is native_pool_id.
  std::shared_ptr<const void> native_pool() const override {
    if (frame_->hw_frames_ctx == nullptr) return nullptr;
    AVBufferRef* ref = av_buffer_ref(frame_->hw_frames_ctx);
    if (ref == nullptr) return nullptr;
    return {ref->data, [ref](const void* /*data*/) mutable { av_buffer_unref(&ref); }};
  }

  const AVFrame& av() const { return *frame_; }

 private:
  int plane_rows(int plane) const {
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(sw_format_);
    if (desc == nullptr) return 0;
    const bool chroma = plane == 1 || plane == 2;
    return chroma ? AV_CEIL_RSHIFT(frame_->height, desc->log2_chroma_h) : frame_->height;
  }

  FramePtr frame_;
  FrameMemory memory_;
  AVPixelFormat sw_format_;
  ReadyEvent ready_;
};

// The image's timeline semaphore and its end-of-decoding value, read under the AVVkFrame's lock as
// hwcontext_vulkan.h requires. A single VkImage: a single wait.
std::expected<ReadyEvent, Refusal> vulkan_ready(const AVFrame& frame) {
  const VulkanParts vk = vulkan_parts(frame);
  if (vk.image == nullptr) return refuse(RefusalCode::FormatUnsupported, "Vulkan frame without AVVkFrame");
  if (vk.image->img[1] != VK_NULL_HANDLE) {
    return refuse(RefusalCode::FormatUnsupported,
                  "Vulkan frame with several VkImage: one wait per image, outside the FrameData contract");
  }
  vk.lock();
  ReadyEvent ready{
      .handle = handle_value(vk.image->sem[0]), .value = vk.image->sem_value[0], .owner = nullptr};
  vk.unlock();
  return ready;
}

}  // namespace

bool device_format_readable(FrameMemory memory, AVPixelFormat sw_format) {
  const auto format = map_pixel_format(sw_format);
  if (!format) return false;
  const bool interleaved =
      *format == PixelFormat::Nv12 || *format == PixelFormat::P010 || *format == PixelFormat::P016;
  switch (memory) {
    case FrameMemory::Cuda:
      return interleaved;
    case FrameMemory::Vulkan:
      return interleaved || *format == PixelFormat::Yuv420p || *format == PixelFormat::Yuv420p10 ||
             *format == PixelFormat::Yuv444p16;
    default:
      return true;
  }
}

bool device_frame_readable(const AVFrame& frame) {
  if (frame.hw_frames_ctx == nullptr) return true;
  const std::optional<FrameMemory> memory = memory_of(frame);
  return memory && device_format_readable(*memory, sw_format_of(frame));
}

const AVFrame* av_frame_of(const FrameData& data) {
  const auto* own = dynamic_cast<const AvFrameData*>(&data);
  return own == nullptr ? nullptr : &own->av();
}

// --- Conversion to a format the chain reads ---

namespace {

struct SwsFree {
  void operator()(SwsContext* context) const { sws_freeContext(context); }
};

struct PoolFree {
  void operator()(AVBufferPool* pool) const { av_buffer_pool_uninit(&pool); }
};

// swscale threads for one image: the conversion runs on the source thread, which also decodes.
constexpr int kConvertThreads = 4;
constexpr int kConvertAlign = 64;

// Where swscale sites the chroma it downsamples: left in width, center in height, which the converted image
// announces (AVCHROMA_LOC_LEFT). Left to itself, it sites it at the center in width: a quarter chroma pixel
// off from what ingestion reads. A source already in 4:2:0 is not resampled, nothing is set.
bool place_chroma(SwsContext* ctx, AVPixelFormat from, AVPixelFormat to) {
  const AVPixFmtDescriptor* src = av_pix_fmt_desc_get(from);
  const AVPixFmtDescriptor* dst = av_pix_fmt_desc_get(to);
  if (src == nullptr || dst == nullptr) return false;
  const bool reduced = dst->log2_chroma_w > src->log2_chroma_w || dst->log2_chroma_h > src->log2_chroma_h;
  if (!reduced) return true;
  constexpr int kLeft = 0;
  constexpr int kCenter = 128;  // in 256ths of a luma pixel
  return (src->log2_chroma_w == 0 || av_opt_set_int(ctx, "src_h_chr_pos", kLeft, 0) >= 0) &&
         av_opt_set_int(ctx, "dst_h_chr_pos", kLeft, 0) >= 0 &&
         av_opt_set_int(ctx, "dst_v_chr_pos", kCenter, 0) >= 0;
}

// swscale takes gray for full range whatever it is told before its initialization (handle_jpeg): after it, a
// gray source gets back its own range (the frame's, limited unless it says otherwise, as color_info reads
// it), and so does the YUV it becomes. YUV sources keep swscale's handling.
bool set_range(SwsContext* ctx, const AVFrame& frame, AVPixelFormat from) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(from);
  if (desc == nullptr || desc->nb_components >= 3) return true;
  const int full = frame.color_range == AVCOL_RANGE_JPEG ? 1 : 0;
  int* inverse = nullptr;
  int* table = nullptr;
  int src_range = 0, dst_range = 0, brightness = 0, contrast = 0, saturation = 0;
  if (sws_getColorspaceDetails(ctx, &inverse, &src_range, &table, &dst_range, &brightness, &contrast,
                               &saturation) < 0)
    return false;
  return sws_setColorspaceDetails(ctx, inverse, full, table, full, brightness, contrast, saturation) >= 0;
}

// The conversion context and the pool of converted images, kept from one image to the next as long as the
// size and formats do not change: a 4K 4:4:4 image does not allocate a fresh 25 MB each time. A single source
// thread converts.
struct Converter {
  std::unique_ptr<SwsContext, SwsFree> context;
  std::unique_ptr<AVBufferPool, PoolFree> pool;
  int width = 0;
  int height = 0;
  AVPixelFormat from = AV_PIX_FMT_NONE;
  AVPixelFormat to = AV_PIX_FMT_NONE;
  bool full_range = false;
  int bytes = 0;

  bool ready_for(const AVFrame& frame, AVPixelFormat format, AVPixelFormat target) const {
    return context && pool && width == frame.width && height == frame.height && from == format &&
           to == target && full_range == (frame.color_range == AVCOL_RANGE_JPEG);
  }

  std::expected<void, Refusal> prepare(const AVFrame& frame, AVPixelFormat format, AVPixelFormat target) {
    if (ready_for(frame, format, target)) return {};
    pool.reset();
    context.reset(sws_alloc_context());
    if (!context) return refuse(RefusalCode::DecodeFailed, "conversion to 4:2:0: out of memory");
    SwsContext* ctx = context.get();
    const bool set = av_opt_set_int(ctx, "srcw", frame.width, 0) >= 0 &&
                     av_opt_set_int(ctx, "srch", frame.height, 0) >= 0 &&
                     av_opt_set_int(ctx, "src_format", format, 0) >= 0 &&
                     av_opt_set_int(ctx, "dstw", frame.width, 0) >= 0 &&
                     av_opt_set_int(ctx, "dsth", frame.height, 0) >= 0 &&
                     av_opt_set_int(ctx, "dst_format", target, 0) >= 0 &&
                     // Spline and exact rounding: when chroma is downsampled (4:2:2, or 4:4:4 without
                     // full_host_formats), bilinear is swscale's worst filter.
                     av_opt_set_int(ctx, "sws_flags", SWS_SPLINE | SWS_ACCURATE_RND, 0) >= 0 &&
                     av_opt_set_int(ctx, "threads", std::min(av_cpu_count(), kConvertThreads), 0) >= 0;
    if (!set || !place_chroma(ctx, format, target) || sws_init_context(ctx, nullptr, nullptr) < 0 ||
        !set_range(ctx, frame, format)) {
      context.reset();
      return refuse(RefusalCode::FormatUnsupported, "conversion to 4:2:0: swscale context refused");
    }
    bytes = av_image_get_buffer_size(target, frame.width, frame.height, kConvertAlign);
    if (bytes <= 0) return refuse(RefusalCode::FormatUnsupported, "conversion to 4:2:0: frame size");
    pool.reset(av_buffer_pool_init(static_cast<std::size_t>(bytes), nullptr));
    if (!pool) return refuse(RefusalCode::DecodeFailed, "conversion to 4:2:0: out of memory");
    width = frame.width;
    height = frame.height;
    from = format;
    to = target;
    full_range = frame.color_range == AVCOL_RANGE_JPEG;
    return {};
  }
};

// The format the chain reads for a YUV host image it does not read as is. Without full: 4:2:0 of the same
// depth or less, 8 bits in yuv420p, beyond in yuv420p10. With full (the chain reads Yuv444p16 and P016 in
// host memory): 4:4:4 keeps its whole chroma in 16 bits, and 4:2:0 over 10 bits keeps its depth in P016.
// 4:2:2 keeps its chroma in 16 bits if the chain reads Yuv422p16 (keep_422), otherwise it is reduced to
// 4:2:0.
AVPixelFormat chain_target(const AVPixFmtDescriptor& desc, bool full, bool keep_422) {
  const bool whole_chroma = desc.log2_chroma_w == 0 && desc.log2_chroma_h == 0;
  const bool half_chroma = desc.log2_chroma_w == 1 && desc.log2_chroma_h == 0;
  const bool quarter_chroma = desc.log2_chroma_w == 1 && desc.log2_chroma_h == 1;
  if (full && whole_chroma) return AV_PIX_FMT_YUV444P16LE;
  if (full && keep_422 && half_chroma) return AV_PIX_FMT_YUV422P16LE;
  if (full && quarter_chroma && desc.comp[0].depth > 10) return AV_PIX_FMT_P016LE;
  return desc.comp[0].depth > 8 ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P;
}

// What the chain reads as is in host memory: map_pixel_format's formats, except those full and keep_422 do
// not open (a source already in yuv444p16le without full, for example, is converted).
bool chain_reads(PixelFormat format, bool full, bool keep_422) {
  switch (format) {
    case PixelFormat::Yuv444p16:
    case PixelFormat::P016:
      return full;
    case PixelFormat::Yuv422p16:
      return full && keep_422;
    default:
      return true;
  }
}

// A YUV or gray host image the chain does not read (4:2:2, 4:4:4, 12 bits: H.264 High 4:4:4, VP9 profiles 1
// and 3, ProRes; monochrome) becomes a format it reads (chain_target). Same matrix and same range. Returns
// nullptr if the image is not such a case.
std::expected<FramePtr, Refusal> to_chain_yuv(const AVFrame& frame, AVPixelFormat format, bool full,
                                              bool keep_422) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  if (desc == nullptr ||
      (desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL)) != 0)
    return FramePtr{};
  // Gray (monochrome AV1, black and white shorts): 4:2:0 whose chroma swscale sets neutral.
  const bool gray = desc->nb_components < 3;
  const AVPixelFormat target = gray ? (desc->comp[0].depth > 8 ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P)
                                    : chain_target(*desc, full, keep_422);
  thread_local Converter converter;
  if (auto prepared = converter.prepare(frame, format, target); !prepared)
    return std::unexpected(prepared.error());
  FramePtr out(av_frame_alloc());
  if (!out) return refuse(RefusalCode::DecodeFailed, "conversion to 4:2:0: out of memory");
  out->format = target;
  out->width = frame.width;
  out->height = frame.height;
  out->buf[0] = av_buffer_pool_get(converter.pool.get());
  if (out->buf[0] == nullptr) return refuse(RefusalCode::DecodeFailed, "conversion to 4:2:0: buffer");
  if (const int err = av_image_fill_arrays(out->data, out->linesize, out->buf[0]->data, target, frame.width,
                                           frame.height, kConvertAlign);
      err < 0)
    return refuse_av(RefusalCode::DecodeFailed, "conversion to 4:2:0: buffer", err);
  out->extended_data = out->data;
  if (const int err = av_frame_copy_props(out.get(), &frame); err < 0)
    return refuse_av(RefusalCode::DecodeFailed, "conversion to 4:2:0: properties", err);
  // Same subsampling (4:2:0 in 10 bits or in P016, 4:2:2 kept in 16 bits): the chroma is not resampled, it
  // keeps its siting. Otherwise, the one swscale produces; in 4:4:4 it is not used.
  const AVPixFmtDescriptor* to = av_pix_fmt_desc_get(target);
  const bool kept = to != nullptr && to->log2_chroma_w == desc->log2_chroma_w &&
                    to->log2_chroma_h == desc->log2_chroma_h && desc->log2_chroma_w == 1;
  if (!kept) out->chroma_location = AVCHROMA_LOC_LEFT;
  // The yuvj formats (full range) come out in limited range: swscale converts it.
  if (std::string_view(desc->name).starts_with("yuvj")) out->color_range = AVCOL_RANGE_MPEG;
  // The frame-based interface: the only one where swscale splits the conversion among its threads.
  if (const int err = sws_scale_frame(converter.context.get(), out.get(), &frame); err < 0)
    return refuse_av(RefusalCode::DecodeFailed, "conversion to 4:2:0: sws_scale_frame", err);
  return out;
}

// Luma depth (8, 10, 12…); 8 if the format is unknown.
int luma_depth(AVPixelFormat format) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  return desc != nullptr ? desc->comp[0].depth : 8;
}

// To the pixel: by default FFmpeg rounds the left edge to its memory alignment.
std::expected<void, Refusal> hide_edges(AVFrame& frame, const PictureCrop& crop) {
  if (!crop.any()) return {};
  frame.crop_top = static_cast<std::size_t>(crop.top);
  frame.crop_bottom = static_cast<std::size_t>(crop.bottom);
  frame.crop_left = static_cast<std::size_t>(crop.left);
  frame.crop_right = static_cast<std::size_t>(crop.right);
  if (const int err = av_frame_apply_cropping(&frame, AV_FRAME_CROP_UNALIGNED); err < 0)
    return refuse_av(RefusalCode::DecodeFailed, "hiding the edges of a frame", err);
  return {};
}

}  // namespace

// --- Decoded image ---

std::expected<DecodedFrame, Refusal> to_decoded_frame(FramePtr frame, std::int64_t pts_us,
                                                      std::int64_t duration_us, ReadyEvent ready,
                                                      bool full_host_formats, bool host_422,
                                                      const ColorInfo* fallback_color,
                                                      bool* color_fallback_used) {
  // The edges to hide (ask_crop), kept for the end: the colour is guessed from the size of the whole picture.
  const PictureCrop crop{.top = static_cast<int>(frame->crop_top),
                         .bottom = static_cast<int>(frame->crop_bottom),
                         .left = static_cast<int>(frame->crop_left),
                         .right = static_cast<int>(frame->crop_right)};
  // The container's size was checked at the opening; a stream that changes its size midway is checked here.
  if (auto refused = video_out_of_bounds(frame->width, frame->height)) return std::unexpected(*refused);
  const std::optional<FrameMemory> memory = memory_of(*frame);
  if (!memory) return refuse(RefusalCode::FormatUnsupported, "frame from an unknown device type");
  // The grain counts in the decoder's bits, which a conversion for the chain may widen to 16.
  const int coded_depth = luma_depth(sw_format_of(*frame));
  const auto native = map_pixel_format(static_cast<AVPixelFormat>(frame->format));
  if (*memory == FrameMemory::Host && (!native || !chain_reads(*native, full_host_formats, host_422))) {
    auto converted =
        to_chain_yuv(*frame, static_cast<AVPixelFormat>(frame->format), full_host_formats, host_422);
    if (!converted) return std::unexpected(converted.error());
    if (*converted) frame = std::move(*converted);
  }
  const AVPixelFormat sw_format = sw_format_of(*frame);
  auto format = map_pixel_format(sw_format);
  if (!format) return std::unexpected(format.error());
  if (*memory == FrameMemory::Host) {
    for (int i = 0; i < av_pix_fmt_count_planes(sw_format); ++i) {
      if (frame->linesize[static_cast<std::size_t>(i)] <= 0) {
        return refuse(RefusalCode::FormatUnsupported, "flipped frame (negative line pitch)");
      }
    }
  }
  auto color = color_info(*frame, sw_format);
  if (!color && fallback_color != nullptr && color.error().code == RefusalCode::FormatUnsupported) {
    color = *fallback_color;
    if (color_fallback_used != nullptr) *color_fallback_used = true;
  }
  if (!color) return std::unexpected(color.error());
  if (*memory == FrameMemory::Vulkan) {
    auto own = vulkan_ready(*frame);
    if (!own) return std::unexpected(own.error());
    ready = std::move(*own);
  }
  if (auto cropped = hide_edges(*frame, crop); !cropped) return std::unexpected(cropped.error());

  const bool shaped = frame->sample_aspect_ratio.num > 0 && frame->sample_aspect_ratio.den > 0;
  DecodedFrame decoded{
      .width = chain_dimension(frame->width),
      .height = chain_dimension(frame->height),
      .format = *format,
      .color = *color,
      .pts_us = pts_us,
      .duration_us = duration_us,
      .sar_num = shaped ? frame->sample_aspect_ratio.num : 0,
      .sar_den = shaped ? frame->sample_aspect_ratio.den : 1,
      .corrupt = (frame->flags & AV_FRAME_FLAG_CORRUPT) != 0 || frame->decode_error_flags != 0,
      .grain = exported_grain(*frame, ExportedGrainFrame{.width = chain_dimension(frame->width),
                                                         .height = chain_dimension(frame->height),
                                                         .bit_depth = coded_depth,
                                                         .matrix = color->matrix,
                                                         .range = color->range}),
  };
  decoded.data = std::make_shared<const AvFrameData>(std::move(frame), *memory, sw_format, std::move(ready));
  return decoded;
}

}  // namespace kirari::media
