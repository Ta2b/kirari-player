// The color of images and tracks (color.h): FFmpeg's pixel format, matrix, primaries, transfer, siting and
// HDR10 translated into core/frame.h, approximated with a warning or refused.
//
// The guessing rules for unset fields are taken from the-database's mpv, video/mp_image.c:998-1019 (matrix,
// range, primaries, transfer), 1054-1058 (HDR10 ignored in SDR), 1060-1069 (chroma siting) and
// video/csputils.c:192-214 (mp_csp_guess_colorspace, mp_csp_guess_primaries). Behavior pinned by
// tests/unit/media/color_test.cpp.
#include "media/color.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <utility>

extern "C" {
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixdesc.h>
#include <libavutil/rational.h>
}

#include "av/input_whitelist.h"
#include "kernels/spec/color.h"
#include "media/av_util.h"
#include "media/log.h"
#include "media/track.h"

namespace kirari::media {
namespace {

// --- Matrix, primaries, transfer, siting ---

std::string name_or_number(const char* name, int value) {
  return name != nullptr ? std::string(name) : std::to_string(value);
}

bool is_rgb(AVPixelFormat format) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  return desc != nullptr && (desc->flags & AV_PIX_FMT_FLAG_RGB) != 0;
}

bool is_subsampled(AVPixelFormat format) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  return desc != nullptr && (desc->log2_chroma_w > 0 || desc->log2_chroma_h > 0);
}

// A matrix close to one of the vocabulary replaces it, with one warning per matrix and per process (the color
// is read at every image): a slight hue difference is better than a refused file. The others (Dolby Vision's
// ICtCp and IPT, YCgCo) would give wrong colors: refused.
ColorMatrix stand_in(AVColorSpace space, ColorMatrix used) {
  static std::atomic<std::uint64_t> warned{0};
  const std::uint64_t bit = std::uint64_t{1} << (static_cast<unsigned>(space) & 63U);
  if ((warned.fetch_or(bit) & bit) == 0) {
    make_logger()->warn("matrix {} read as {}: approximate colours",
                        name_or_number(av_color_space_name(space), static_cast<int>(space)),
                        used == ColorMatrix::Bt2020Ncl ? "BT.2020 NCL"
                        : used == ColorMatrix::Bt709   ? "BT.709"
                                                       : "BT.601");
  }
  return used;
}

// A field close to a value of the vocabulary replaces it, warned once per kind, per value and per process:
// primaries, transfer and siting are not worth a refused file.
void approximated(std::atomic<std::uint64_t>& warned, int value, const char* kind, const std::string& name,
                  const char* used) {
  const std::uint64_t bit = std::uint64_t{1} << (static_cast<unsigned>(value) & 63U);
  if ((warned.fetch_or(bit) & bit) == 0)
    make_logger()->warn("{} {} read as {}: approximate colours", kind, name, used);
}

// Without a tagged matrix, the size guesses it (like mpv), except when BT.2020 primaries or a PQ or HLG
// transfer indicate BT.2020 content: an HDR10 whose VUI omits the matrix.
std::expected<ColorMatrix, Refusal> map_matrix(AVColorSpace space, AVColorPrimaries primaries,
                                               AVColorTransferCharacteristic transfer, int width,
                                               int height) {
  const bool wide =
      primaries == AVCOL_PRI_BT2020 || transfer == AVCOL_TRC_SMPTE2084 || transfer == AVCOL_TRC_ARIB_STD_B67;
  const ColorMatrix guessed = wide                              ? ColorMatrix::Bt2020Ncl
                              : kernels::sd_size(width, height) ? ColorMatrix::Bt601
                                                                : ColorMatrix::Bt709;
  switch (space) {
    case AVCOL_SPC_BT709:
      return ColorMatrix::Bt709;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
      return ColorMatrix::Bt601;
    case AVCOL_SPC_BT2020_NCL:
      return ColorMatrix::Bt2020Ncl;
    case AVCOL_SPC_RGB:  // on YUV pixels (color_info), a wrong tag
      return stand_in(space, guessed);
    case AVCOL_SPC_UNSPECIFIED:
    case AVCOL_SPC_RESERVED:  // a value an old encoder wrote: guessed, like primaries and siting
      return guessed;
    case AVCOL_SPC_BT2020_CL:  // same coefficients, applied to linear light
      return stand_in(space, ColorMatrix::Bt2020Ncl);
    case AVCOL_SPC_SMPTE240M:  // Kr 0.212 and Kb 0.087 against 0.2126 and 0.0722
      return stand_in(space, ColorMatrix::Bt709);
    case AVCOL_SPC_FCC:  // Kr 0.30 and Kb 0.11 against 0.299 and 0.114
      return stand_in(space, ColorMatrix::Bt601);
    case AVCOL_SPC_CHROMA_DERIVED_NCL:  // derived from the primaries: the matrix that goes with them
    case AVCOL_SPC_CHROMA_DERIVED_CL:
      return stand_in(space, primaries == AVCOL_PRI_BT2020  ? ColorMatrix::Bt2020Ncl
                             : primaries == AVCOL_PRI_BT709 ? ColorMatrix::Bt709
                                                            : guessed);
    default:
      return refuse(RefusalCode::FormatUnsupported,
                    "matrix " + name_or_number(av_color_space_name(space), static_cast<int>(space)));
  }
}

std::expected<Primaries, Refusal> map_primaries(AVColorPrimaries primaries, ColorMatrix matrix, int width,
                                                int height) {
  switch (primaries) {
    case AVCOL_PRI_BT709:
      return Primaries::Bt709;
    case AVCOL_PRI_BT470BG:
      return Primaries::Bt601_625;
    case AVCOL_PRI_SMPTE170M:
    case AVCOL_PRI_SMPTE240M:  // same primaries, see pixfmt.h
      return Primaries::Bt601_525;
    case AVCOL_PRI_BT2020:
      return Primaries::Bt2020;
    case AVCOL_PRI_SMPTE431:
      return Primaries::DciP3;
    case AVCOL_PRI_SMPTE432:
      return Primaries::DisplayP3;
    case AVCOL_PRI_UNSPECIFIED:
    case AVCOL_PRI_RESERVED0:
    case AVCOL_PRI_RESERVED:
      if (matrix == ColorMatrix::Bt2020Ncl) return Primaries::Bt2020;
      if (matrix != ColorMatrix::Bt601 || !kernels::sd_size(width, height)) return Primaries::Bt709;
      if (height == 576) return Primaries::Bt601_625;
      if (height == 480 || height == 486) return Primaries::Bt601_525;
      return Primaries::Bt709;
    default: {  // BT.470M, FILM, SMPTE428, EBU3213: the closest
      static std::atomic<std::uint64_t> warned{0};
      const bool p3 = primaries == AVCOL_PRI_SMPTE428;
      const Primaries used = p3                               ? Primaries::DciP3
                             : primaries == AVCOL_PRI_EBU3213 ? Primaries::Bt601_625
                             : primaries == AVCOL_PRI_BT470M  ? Primaries::Bt601_525
                                                              : Primaries::Bt709;
      approximated(warned, static_cast<int>(primaries), "primaries",
                   name_or_number(av_color_primaries_name(primaries), static_cast<int>(primaries)),
                   p3                             ? "DCI-P3"
                   : used == Primaries::Bt601_625 ? "BT.601 625"
                   : used == Primaries::Bt601_525 ? "BT.601 525"
                                                  : "BT.709");
      return used;
    }
  }
}

std::expected<Transfer, Refusal> map_transfer(AVColorTransferCharacteristic trc, ColorRange range) {
  switch (trc) {
    // Camera SDR curves: all displayed as BT.1886.
    case AVCOL_TRC_BT709:
    case AVCOL_TRC_SMPTE170M:
    case AVCOL_TRC_BT2020_10:  // BT.709's curve, at 10 and 12 bits: nothing to warn about
    case AVCOL_TRC_BT2020_12:
      return Transfer::Bt1886;
    // The vocabulary has no pure gamma. The sRGB curve is the closest to a 2.2 (a rip of an sRGB master,
    // common): BT.1886 (2.4) would crush the shadows. A 2.8 (historical PAL) has no closer neighbor than
    // BT.1886, a little brighter than it. Both are logged.
    case AVCOL_TRC_GAMMA22: {
      static std::atomic<std::uint64_t> warned{0};
      approximated(warned, static_cast<int>(trc), "transfer",
                   name_or_number(av_color_transfer_name(trc), static_cast<int>(trc)), "sRGB");
      return Transfer::Srgb;
    }
    case AVCOL_TRC_GAMMA28: {
      static std::atomic<std::uint64_t> warned{0};
      approximated(warned, static_cast<int>(trc), "transfer",
                   name_or_number(av_color_transfer_name(trc), static_cast<int>(trc)), "BT.1886");
      return Transfer::Bt1886;
    }
    case AVCOL_TRC_IEC61966_2_1:
      return Transfer::Srgb;
    case AVCOL_TRC_LINEAR:
      return Transfer::Linear;
    case AVCOL_TRC_SMPTE2084:
      return Transfer::Pq;
    case AVCOL_TRC_ARIB_STD_B67:
      return Transfer::Hlg;
    case AVCOL_TRC_UNSPECIFIED:
    case AVCOL_TRC_RESERVED0:  // reserved values an old encoder wrote: guessed, not refused
    case AVCOL_TRC_RESERVED:
      return range == ColorRange::Limited ? Transfer::Bt1886 : Transfer::Srgb;
    case AVCOL_TRC_SMPTE240M:  // close to BT.709: the difference barely shows
    case AVCOL_TRC_IEC61966_2_4:
    case AVCOL_TRC_BT1361_ECG: {
      static std::atomic<std::uint64_t> warned{0};
      approximated(warned, static_cast<int>(trc), "transfer",
                   name_or_number(av_color_transfer_name(trc), static_cast<int>(trc)), "BT.1886");
      return Transfer::Bt1886;
    }
    default:  // LOG, LOG_SQRT, SMPTE428: a wrong curve would change the whole image
      return refuse(RefusalCode::FormatUnsupported,
                    "transfer " + name_or_number(av_color_transfer_name(trc), static_cast<int>(trc)));
  }
}

std::expected<ChromaSiting, Refusal> map_siting(AVChromaLocation location, ColorRange range) {
  switch (location) {
    case AVCHROMA_LOC_UNSPECIFIED:  // MPEG-2/4 and H.264 in limited range, JPEG in full range
      return range == ColorRange::Full ? ChromaSiting::Center : ChromaSiting::Left;
    case AVCHROMA_LOC_LEFT:
      return ChromaSiting::Left;
    case AVCHROMA_LOC_CENTER:
      return ChromaSiting::Center;
    case AVCHROMA_LOC_TOPLEFT:
      return ChromaSiting::TopLeft;
    default: {  // TOP, BOTTOM, BOTTOMLEFT: half a chroma pixel off, at most
      static std::atomic<std::uint64_t> warned{0};
      const bool left = location == AVCHROMA_LOC_BOTTOMLEFT;
      approximated(warned, static_cast<int>(location), "siting",
                   name_or_number(av_chroma_location_name(location), static_cast<int>(location)),
                   left ? "left" : "center");
      return left ? ChromaSiting::Left : ChromaSiting::Center;
    }
  }
}

float to_float(AVRational value) {
  return static_cast<float>(av_q2d(value));
}

constexpr float kMaxNits = 10000.0F;  // PQ's ceiling

bool within(float value, float lo, float hi) {
  return std::isfinite(value) && lo <= value && value <= hi;
}

Refusal unsupported_format(AVPixelFormat format) {
  return Refusal{RefusalCode::FormatUnsupported,
                 "pixel format " + name_or_number(av_get_pix_fmt_name(format), static_cast<int>(format))};
}

}  // namespace

// --- Color of an image ---

std::expected<PixelFormat, Refusal> map_pixel_format(AVPixelFormat format) {
  switch (format) {
    case AV_PIX_FMT_NV12:
      return PixelFormat::Nv12;
    case AV_PIX_FMT_P010LE:
      return PixelFormat::P010;
    // P012 (NVDEC and Vulkan Video surfaces of a 12-bit 4:2:0 stream) keeps its samples in the high bits of
    // 16-bit words, with the planes of P016: read as P016, the low four bits at zero.
    case AV_PIX_FMT_P012LE:
    case AV_PIX_FMT_P016LE:
      return PixelFormat::P016;
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
      return PixelFormat::Yuv420p;
    case AV_PIX_FMT_YUV420P10LE:
      return PixelFormat::Yuv420p10;
    case AV_PIX_FMT_YUV444P16LE:
      return PixelFormat::Yuv444p16;
    case AV_PIX_FMT_YUV422P16LE:
      return PixelFormat::Yuv422p16;
    case AV_PIX_FMT_RGBA64LE:
      return PixelFormat::Rgba16Unorm;
    case AV_PIX_FMT_RGBA:
      return PixelFormat::Rgba8Unorm;
    default:
      return std::unexpected(unsupported_format(format));
  }
}

std::expected<ColorInfo, Refusal> color_info(const AVFrame& frame, AVPixelFormat sw_format) {
  ColorInfo color;
  const bool rgb = is_rgb(sw_format);
  if (frame.color_range == AVCOL_RANGE_JPEG || sw_format == AV_PIX_FMT_YUVJ420P || rgb) {
    color.range = ColorRange::Full;
  }
  if (rgb) {
    color.matrix = ColorMatrix::Rgb;  // RGB pixels have no YUV matrix
  } else {
    auto matrix =
        map_matrix(frame.colorspace, frame.color_primaries, frame.color_trc, frame.width, frame.height);
    if (!matrix) return std::unexpected(matrix.error());
    color.matrix = *matrix;
  }
  auto primaries = map_primaries(frame.color_primaries, color.matrix, frame.width, frame.height);
  if (!primaries) return std::unexpected(primaries.error());
  color.primaries = *primaries;
  auto transfer = map_transfer(frame.color_trc, color.range);
  if (!transfer) return std::unexpected(transfer.error());
  color.transfer = *transfer;
  if (is_subsampled(sw_format)) {
    auto siting = map_siting(frame.chroma_location, color.range);
    if (!siting) return std::unexpected(siting.error());
    color.siting = *siting;
  } else {
    color.siting = ChromaSiting::Center;  // without subsampling, chroma and luma coincide
  }
  // An SDR source sometimes keeps its master's HDR10 metadata: it does not describe its pixels and is
  // ignored, like mpv (mp_image.c:1054-1058).
  if (color.transfer != Transfer::Pq && color.transfer != Transfer::Hlg) return color;
  color.hdr = hdr_metadata(frame);
  return color;
}

// --- HDR10 metadata ---

namespace {

// An aberrant field stays unknown: the image, and the other fields, stay readable without it. Said once per
// process, the metadata coming back at every image.
template <class... Args>
void hdr_field_ignored(std::format_string<const Args&...> field, const Args&... values) {
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true))
    make_logger()->warn("HDR10 metadata: {} ignored", std::format(field, values...));
}

void read_mastering(const AVMasteringDisplayMetadata& display, HdrMetadata& hdr) {
  if (display.has_primaries != 0) {
    std::array<float, 8> xy{};  // R, G, B, white
    for (std::size_t i = 0; i < 3; ++i) {
      xy[2 * i] = to_float(display.display_primaries[i][0]);
      xy[2 * i + 1] = to_float(display.display_primaries[i][1]);
    }
    xy[6] = to_float(display.white_point[0]);
    xy[7] = to_float(display.white_point[1]);
    const auto wrong = std::ranges::find_if_not(xy, [](float v) { return within(v, 0.0F, 1.0F); });
    if (wrong == xy.end()) {
      std::copy_n(xy.begin(), 6, hdr.primaries_xy.begin());
      hdr.white_xy = {xy[6], xy[7]};
    } else {
      hdr_field_ignored("mastering primaries (coordinate {})", *wrong);
    }
  }
  if (display.has_luminance != 0) {
    const float high = to_float(display.max_luminance);
    const float low = to_float(display.min_luminance);
    if (within(high, 0.0F, kMaxNits) && within(low, 0.0F, kMaxNits) && (high == 0.0F || low < high)) {
      hdr.max_luminance = high;
      hdr.min_luminance = low;
    } else {
      hdr_field_ignored("mastering luminance [{}, {}] nits", low, high);
    }
  }
}

float light_level(unsigned nits, std::string_view name) {
  if (static_cast<float>(nits) <= kMaxNits) return static_cast<float>(nits);
  hdr_field_ignored("{} {} nits", name, nits);
  return 0.0F;
}

}  // namespace

std::optional<HdrMetadata> hdr_metadata(const AVFrame& frame) {
  HdrMetadata hdr;
  if (const AVFrameSideData* data = av_frame_get_side_data(&frame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA))
    read_mastering(*reinterpret_cast<const AVMasteringDisplayMetadata*>(data->data), hdr);
  if (const AVFrameSideData* data = av_frame_get_side_data(&frame, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)) {
    const auto& level = *reinterpret_cast<const AVContentLightMetadata*>(data->data);
    hdr.max_cll = light_level(level.MaxCLL, "MaxCLL");
    hdr.max_fall = light_level(level.MaxFALL, "MaxFALL");
  }
  if (hdr == HdrMetadata{}) return std::nullopt;
  return hdr;
}

// --- Color of a track ---

namespace {

// An empty image that carries the track's color, as the decoder will set it.
FramePtr track_frame(const AVCodecParameters& par) {
  FramePtr frame(av_frame_alloc());
  if (!frame) return frame;
  frame->width = par.width;
  frame->height = par.height;
  frame->colorspace = par.color_space;
  frame->color_range = par.color_range;
  frame->color_primaries = par.color_primaries;
  frame->color_trc = par.color_trc;
  frame->chroma_location = par.chroma_location;
  // The stream's HDR10 metadata, when the container gives it: the same the decoder will set on the images.
  static constexpr std::pair<AVPacketSideDataType, AVFrameSideDataType> kHdrData[] = {
      {AV_PKT_DATA_MASTERING_DISPLAY_METADATA, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA},
      {AV_PKT_DATA_CONTENT_LIGHT_LEVEL, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL}};
  for (const auto& [packet_type, frame_type] : kHdrData) {
    const AVPacketSideData* data =
        av_packet_side_data_get(par.coded_side_data, par.nb_coded_side_data, packet_type);
    if (data == nullptr) continue;
    if (AVFrameSideData* copy = av_frame_new_side_data(frame.get(), frame_type, data->size))
      std::memcpy(copy->data, data->data, data->size);
  }
  return frame;
}

}  // namespace

std::optional<ColorInfo> track_color(const TrackInfo& track) {
  if (track.frame_color) return track.frame_color;
  if (track.kind != TrackKind::Video || !track.parameters) return std::nullopt;
  const AVCodecParameters& par = track.parameters->av();
  const FramePtr frame = track_frame(par);
  if (!frame) return std::nullopt;
  auto color = color_info(*frame, static_cast<AVPixelFormat>(par.format));
  if (!color) return std::nullopt;
  return *color;
}

std::optional<PixelFormat> software_planar_format(const TrackInfo& track) {
  if (track.kind != TrackKind::Video || !track.parameters) return std::nullopt;
  const AVCodecParameters& par = track.parameters->av();
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par.format));
  if (desc == nullptr || desc->nb_components < 3 || (desc->flags & AV_PIX_FMT_FLAG_RGB) != 0)
    return std::nullopt;
  if (desc->log2_chroma_w == 0 && desc->log2_chroma_h == 0) return PixelFormat::Yuv444p16;
  if (desc->log2_chroma_w == 1 && desc->log2_chroma_h == 1 &&
      (par.codec_id == AV_CODEC_ID_H264 || track.crop.needs_host()) && desc->comp[0].depth > 8)
    return PixelFormat::Yuv420p10;
  return std::nullopt;
}

std::optional<Refusal> unreadable_video(const TrackInfo& track) {
  if (track.kind != TrackKind::Video || !track.parameters) return std::nullopt;
  const AVCodecParameters& par = track.parameters->av();
  if (!av::decoder_allowed(par.codec_id))
    return Refusal{RefusalCode::DecoderUnavailable,
                   std::format("no decoder for \"{}\"", avcodec_get_name(par.codec_id))};
  const auto format = static_cast<AVPixelFormat>(par.format);
  if (format == AV_PIX_FMT_NONE) return std::nullopt;  // the container does not say: the first image will
  // The chain reads YUV only: RGBA has its place in the vocabulary (map_pixel_format), not in the ingestion.
  if (is_rgb(format)) return unsupported_format(format);
  auto mapped = map_pixel_format(format);
  if (!mapped) {
    // YUV or gray the chain does not read is converted (to_chain_yuv); the rest is refused.
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
    const bool convertible =
        desc != nullptr && (desc->flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL)) == 0;
    if (!convertible) return mapped.error();
  }
  const FramePtr frame = track_frame(par);
  if (!frame) return std::nullopt;
  if (auto color = color_info(*frame, format); !color) return color.error();
  return std::nullopt;
}

}  // namespace kirari::media
