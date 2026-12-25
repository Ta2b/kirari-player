// Pins the color rules taken from the-database-mpv video/mp_image.c:998-1019 and 1060-1069,
// video/csputils.c:192-214, and the refusals of what core/frame.h cannot express.
#include "media/color.h"

#include <array>
#include <cstring>
#include <memory>
#include <string>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixdesc.h>
}

#include "media/av_util.h"

using namespace kirari::media;
using kirari::ChromaSiting;
using kirari::ColorMatrix;
using kirari::ColorRange;
using kirari::PixelFormat;
using kirari::Primaries;
using kirari::RefusalCode;
using kirari::Transfer;

namespace {

FramePtr frame(int width, int height, AVPixelFormat format = AV_PIX_FMT_YUV420P) {
  FramePtr f(av_frame_alloc());
  f->width = width;
  f->height = height;
  f->format = format;
  return f;
}

std::optional<RefusalCode> refusal_of(const AVFrame& f) {
  auto color = color_info(f, static_cast<AVPixelFormat>(f.format));
  return color ? std::nullopt : std::optional(color.error().code);
}

AVMasteringDisplayMetadata* add_mastering(AVFrame& f) {
  return av_mastering_display_metadata_create_side_data(&f);
}

}  // namespace

TEST_CASE("color: pixel formats of the vocabulary, others refused", "[media][color]") {
  CHECK(map_pixel_format(AV_PIX_FMT_NV12) == PixelFormat::Nv12);
  CHECK(map_pixel_format(AV_PIX_FMT_P010LE) == PixelFormat::P010);
  CHECK(map_pixel_format(AV_PIX_FMT_P016LE) == PixelFormat::P016);
  // NVDEC and Vulkan Video surfaces of a 12-bit 4:2:0 stream (F28-01): high bits, P016's planes.
  CHECK(map_pixel_format(AV_PIX_FMT_P012LE) == PixelFormat::P016);
  CHECK(map_pixel_format(AV_PIX_FMT_YUV420P) == PixelFormat::Yuv420p);
  CHECK(map_pixel_format(AV_PIX_FMT_YUVJ420P) == PixelFormat::Yuv420p);
  CHECK(map_pixel_format(AV_PIX_FMT_YUV420P10LE) == PixelFormat::Yuv420p10);
  CHECK(map_pixel_format(AV_PIX_FMT_YUV444P16LE) == PixelFormat::Yuv444p16);
  CHECK(map_pixel_format(AV_PIX_FMT_RGBA64LE) == PixelFormat::Rgba16Unorm);
  CHECK(map_pixel_format(AV_PIX_FMT_RGBA) == PixelFormat::Rgba8Unorm);
  auto refused = map_pixel_format(AV_PIX_FMT_YUV422P);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FormatUnsupported);
  CHECK(refused.error().detail.find("yuv422p") != std::string::npos);
}

TEST_CASE("color: an untagged source is guessed by its size, like mpv", "[media][color]") {
  const auto guess = [](int w, int h) { return *color_info(*frame(w, h), AV_PIX_FMT_YUV420P); };
  CHECK(guess(1920, 1080).matrix == ColorMatrix::Bt709);
  CHECK(guess(1920, 1080).primaries == Primaries::Bt709);
  CHECK(guess(1280, 400).matrix == ColorMatrix::Bt709);  // HD width
  CHECK(guess(720, 576).matrix == ColorMatrix::Bt601);
  CHECK(guess(720, 576).primaries == Primaries::Bt601_625);
  CHECK(guess(720, 480).primaries == Primaries::Bt601_525);
  CHECK(guess(720, 486).primaries == Primaries::Bt601_525);
  CHECK(guess(640, 360).primaries == Primaries::Bt709);  // neither PAL nor NTSC
  CHECK(guess(720, 480).transfer == Transfer::Bt1886);
  CHECK(guess(720, 480).range == ColorRange::Limited);
  CHECK(guess(720, 480).siting == ChromaSiting::Left);
}

TEST_CASE("color: siting guessed from the range, centered without subsampling", "[media][color]") {
  // mp_image.c:1060-1069: left in limited range (MPEG), centered in full range (JPEG).
  CHECK(color_info(*frame(64, 48), AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Left);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUVJ420P), AV_PIX_FMT_YUVJ420P)->siting == ChromaSiting::Center);
  FramePtr full = frame(64, 48);
  full->color_range = AVCOL_RANGE_JPEG;
  CHECK(color_info(*full, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Center);
  full->chroma_location = AVCHROMA_LOC_LEFT;  // an explicit tag wins
  CHECK(color_info(*full, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Left);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUV444P16LE), AV_PIX_FMT_YUV444P16LE)->siting ==
        ChromaSiting::Center);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_RGBA), AV_PIX_FMT_RGBA)->siting == ChromaSiting::Center);
}

TEST_CASE("color: HDR10 read in PQ and HLG, ignored in SDR even when invalid", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  AVMasteringDisplayMetadata* mastering = add_mastering(*f);
  mastering->has_luminance = 1;
  mastering->max_luminance = av_make_q(1000, 1);
  mastering->min_luminance = av_make_q(1, 10000);
  f->color_trc = AVCOL_TRC_BT709;  // leftover from an HDR master on an SDR source
  CHECK_FALSE(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());
  f->color_trc = AVCOL_TRC_SMPTE2084;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr->max_luminance == 1000.0F);
  f->color_trc = AVCOL_TRC_ARIB_STD_B67;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());

  // A wrong light level leaves the mastering display.
  AVContentLightMetadata* light = av_content_light_metadata_create_side_data(f.get());
  light->MaxCLL = 65535;
  f->color_trc = AVCOL_TRC_SMPTE2084;
  const auto kept = color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr;
  CHECK((kept && kept->max_luminance == 1000.0F && kept->max_cll == 0.0F));

  mastering->max_luminance = av_make_q(-5, 1);  // invalid: ignored, the image stays readable
  CHECK(refusal_of(*f) == std::nullopt);
  CHECK_FALSE(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());
}

TEST_CASE("color: primaries guessed from the matrix", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  f->colorspace = AVCOL_SPC_BT2020_NCL;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::Bt2020);
  f->colorspace = AVCOL_SPC_SMPTE170M;
  f->height = 576;
  f->width = 720;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::Bt601_625);
}

TEST_CASE("color: full range for YUVJ and RGB, RGB in sRGB without a matrix", "[media][color]") {
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUVJ420P), AV_PIX_FMT_YUVJ420P)->range == ColorRange::Full);
  FramePtr jpeg = frame(64, 48);
  jpeg->color_range = AVCOL_RANGE_JPEG;
  const auto full = *color_info(*jpeg, AV_PIX_FMT_YUV420P);
  CHECK(full.range == ColorRange::Full);
  CHECK(full.transfer == Transfer::Srgb);  // unknown transfer in full range

  FramePtr rgb = frame(64, 48, AV_PIX_FMT_RGBA);
  rgb->colorspace = AVCOL_SPC_BT709;  // a YUV tag on RGB pixels is meaningless
  const auto color = *color_info(*rgb, AV_PIX_FMT_RGBA);
  CHECK(color.matrix == ColorMatrix::Rgb);
  CHECK(color.range == ColorRange::Full);
  CHECK(color.transfer == Transfer::Srgb);
}

TEST_CASE("color: recognized tags", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  f->colorspace = AVCOL_SPC_BT2020_NCL;
  f->color_primaries = AVCOL_PRI_BT2020;
  f->color_trc = AVCOL_TRC_ARIB_STD_B67;
  f->chroma_location = AVCHROMA_LOC_CENTER;
  const auto hlg = *color_info(*f, AV_PIX_FMT_YUV420P10LE);
  CHECK(hlg.transfer == Transfer::Hlg);
  CHECK(hlg.siting == ChromaSiting::Center);
  f->color_trc = AVCOL_TRC_GAMMA28;  // BT.470 BG, common on PAL DVDs
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Bt1886);
  f->color_trc = AVCOL_TRC_GAMMA22;  // rip of an sRGB master, closer to the sRGB curve than to BT.1886
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Srgb);
  f->color_trc = AVCOL_TRC_BT2020_10;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Bt1886);
  f->color_trc = AVCOL_TRC_LINEAR;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Linear);
  f->color_primaries = AVCOL_PRI_SMPTE431;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->primaries == Primaries::DciP3);
}

TEST_CASE("color: a matrix close to one of the vocabulary replaces it", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  const auto matrix = [&](AVColorSpace space) {
    f->colorspace = space;
    return color_info(*f, AV_PIX_FMT_YUV420P10LE)->matrix;
  };
  CHECK(matrix(AVCOL_SPC_BT2020_CL) == ColorMatrix::Bt2020Ncl);
  CHECK(matrix(AVCOL_SPC_SMPTE240M) == ColorMatrix::Bt709);
  CHECK(matrix(AVCOL_SPC_FCC) == ColorMatrix::Bt601);
  f->color_primaries = AVCOL_PRI_BT2020;
  CHECK(matrix(AVCOL_SPC_CHROMA_DERIVED_NCL) == ColorMatrix::Bt2020Ncl);
  f->color_primaries = AVCOL_PRI_BT709;
  CHECK(matrix(AVCOL_SPC_CHROMA_DERIVED_CL) == ColorMatrix::Bt709);
  FramePtr sd = frame(720, 480);
  sd->colorspace = AVCOL_SPC_CHROMA_DERIVED_NCL;
  sd->color_primaries = AVCOL_PRI_SMPTE170M;
  CHECK(color_info(*sd, AV_PIX_FMT_YUV420P)->matrix == ColorMatrix::Bt601);
}

TEST_CASE("color: an RGB matrix on YUV pixels is a wrong tag, guessed like mpv", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  f->colorspace = AVCOL_SPC_RGB;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->matrix == ColorMatrix::Bt709);
  f->color_primaries = AVCOL_PRI_BT2020;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->matrix == ColorMatrix::Bt2020Ncl);
  FramePtr sd = frame(720, 480);
  sd->colorspace = AVCOL_SPC_RGB;
  CHECK(color_info(*sd, AV_PIX_FMT_YUV420P)->matrix == ColorMatrix::Bt601);
}

TEST_CASE("color: what core/frame.h cannot express is refused or approximated", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  for (const AVColorSpace space : {AVCOL_SPC_ICTCP, AVCOL_SPC_IPT_C2, AVCOL_SPC_YCGCO, AVCOL_SPC_SMPTE2085}) {
    f->colorspace = space;
    CHECK(refusal_of(*f) == RefusalCode::FormatUnsupported);
  }
  // Reserved VUI values an old encoder wrote are read as unset, not refused (F28-07).
  f->colorspace = AVCOL_SPC_RESERVED;
  f->color_trc = AVCOL_TRC_RESERVED;
  f->color_primaries = AVCOL_PRI_RESERVED;
  REQUIRE(refusal_of(*f) == std::nullopt);
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->matrix == ColorMatrix::Bt709);
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->transfer == Transfer::Bt1886);
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::Bt709);
  f->color_trc = AVCOL_TRC_RESERVED0;
  f->color_primaries = AVCOL_PRI_RESERVED0;
  CHECK(refusal_of(*f) == std::nullopt);
  f->color_primaries = AVCOL_PRI_UNSPECIFIED;
  f->colorspace = AVCOL_SPC_BT709;
  f->color_trc = AVCOL_TRC_LOG;
  CHECK(refusal_of(*f) == RefusalCode::FormatUnsupported);
  f->color_trc = AVCOL_TRC_BT709;
  f->color_primaries = AVCOL_PRI_SMPTE432;  // P3 D65: Display P3, not DCI-P3 (another white)
  CHECK(refusal_of(*f) == std::nullopt);
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::DisplayP3);
  f->color_primaries = AVCOL_PRI_BT709;
  f->color_trc = AVCOL_TRC_SMPTE240M;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->transfer == Transfer::Bt1886);
  f->color_trc = AVCOL_TRC_BT709;
  f->chroma_location = AVCHROMA_LOC_BOTTOM;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Center);
  // Without subsampling, siting is meaningless.
  FramePtr full = frame(1920, 1080, AV_PIX_FMT_YUV444P16LE);
  full->chroma_location = AVCHROMA_LOC_BOTTOM;
  CHECK(refusal_of(*full) == std::nullopt);
}

TEST_CASE("color: HDR10 metadata read, a value outside physical bounds is unknown", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  CHECK_FALSE(hdr_metadata(*f));

  AVContentLightMetadata* light = av_content_light_metadata_create_side_data(f.get());
  light->MaxCLL = 800;
  light->MaxFALL = 200;
  auto only_light = hdr_metadata(*f);
  REQUIRE(only_light);
  CHECK(only_light->max_cll == 800.0F);
  CHECK(only_light->max_luminance == 0.0F);  // unknown

  AVMasteringDisplayMetadata* mastering = add_mastering(*f);
  mastering->has_luminance = 1;
  mastering->max_luminance = av_make_q(4000, 1);
  mastering->min_luminance = av_make_q(5, 1000);
  mastering->has_primaries = 1;
  for (auto& primary : mastering->display_primaries) primary[0] = primary[1] = av_make_q(3, 10);
  mastering->white_point[0] = mastering->white_point[1] = av_make_q(1, 3);
  const auto whole = hdr_metadata(*f);
  REQUIRE(whole);
  CHECK(whole->max_luminance == 4000.0F);
  CHECK(whole->white_xy[0] > 0.0F);

  // Each fault drops its own field, and the others stay: a wrong MaxCLL says nothing of the mastering
  // display.
  light->MaxCLL = 65535;
  auto read = hdr_metadata(*f);
  REQUIRE(read);
  CHECK(read->max_cll == 0.0F);
  CHECK(read->max_fall == 200.0F);
  CHECK(read->max_luminance == 4000.0F);
  CHECK(read->primaries_xy == whole->primaries_xy);

  light->MaxCLL = 800;
  mastering->display_primaries[0][0] = av_make_q(3, 2);  // x > 1
  read = hdr_metadata(*f);
  REQUIRE(read);
  CHECK(read->primaries_xy == std::array<float, 6>{});
  CHECK(read->white_xy == std::array<float, 2>{});
  CHECK(read->max_luminance == 4000.0F);
  CHECK(read->max_cll == 800.0F);

  mastering->display_primaries[0][0] = av_make_q(3, 10);
  mastering->min_luminance = av_make_q(5000, 1);  // above the maximum: neither can be trusted
  read = hdr_metadata(*f);
  REQUIRE(read);
  CHECK(read->max_luminance == 0.0F);
  CHECK(read->min_luminance == 0.0F);
  CHECK(read->max_cll == 800.0F);
  CHECK(read->primaries_xy == whole->primaries_xy);

  // Nothing left to read: none.
  mastering->has_primaries = 0;
  light->MaxCLL = light->MaxFALL = 20000;
  CHECK_FALSE(hdr_metadata(*f));
}

TEST_CASE("track_color: the stream's color, guessed like a frame's", "[media][color]") {
  const auto track_of = [](int width, int height, AVPixelFormat format, AVColorSpace space,
                           AVColorPrimaries primaries, AVColorTransferCharacteristic trc) {
    AVCodecParameters* par = avcodec_parameters_alloc();
    par->codec_type = AVMEDIA_TYPE_VIDEO;
    par->width = width;
    par->height = height;
    par->format = format;
    par->color_space = space;
    par->color_primaries = primaries;
    par->color_trc = trc;
    auto copy = CodecParameters::copy_of(*par);
    avcodec_parameters_free(&par);
    REQUIRE(copy);
    return TrackInfo{.kind = TrackKind::Video, .width = width, .height = height, .parameters = *copy};
  };

  const auto hdr = track_color(track_of(3840, 2160, AV_PIX_FMT_YUV420P10LE, AVCOL_SPC_BT2020_NCL,
                                        AVCOL_PRI_BT2020, AVCOL_TRC_SMPTE2084));
  REQUIRE(hdr);
  CHECK(hdr->transfer == Transfer::Pq);
  CHECK(hdr->primaries == Primaries::Bt2020);
  CHECK(hdr->matrix == ColorMatrix::Bt2020Ncl);

  // An untagged standard definition: BT.601, as for a decoded image.
  const auto dvd = track_color(track_of(720, 480, AV_PIX_FMT_YUV420P, AVCOL_SPC_UNSPECIFIED,
                                        AVCOL_PRI_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED));
  REQUIRE(dvd);
  CHECK(dvd->matrix == ColorMatrix::Bt601);
  CHECK(dvd->primaries == Primaries::Bt601_525);
  CHECK(dvd->transfer == Transfer::Bt1886);

  // Not a video track, or no parameters: nothing.
  CHECK_FALSE(track_color(TrackInfo{.kind = TrackKind::Audio}));
  CHECK_FALSE(track_color(TrackInfo{.kind = TrackKind::Video}));
}

TEST_CASE("software_planar_format: only the tracks NVDEC does not take", "[media][color]") {
  const auto format_of = [](AVCodecID codec, AVPixelFormat format, PictureCrop crop = {}) {
    AVCodecParameters* par = avcodec_parameters_alloc();
    par->codec_type = AVMEDIA_TYPE_VIDEO;
    par->codec_id = codec;
    par->format = format;
    auto copy = CodecParameters::copy_of(*par);
    avcodec_parameters_free(&par);
    REQUIRE(copy);
    return software_planar_format(TrackInfo{.kind = TrackKind::Video, .crop = crop, .parameters = *copy});
  };
  CHECK(format_of(AV_CODEC_ID_H264, AV_PIX_FMT_YUV420P10LE) == PixelFormat::Yuv420p10);  // Hi10P
  CHECK(format_of(AV_CODEC_ID_H264, AV_PIX_FMT_YUV444P) == PixelFormat::Yuv444p16);
  CHECK(format_of(AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV444P10LE) == PixelFormat::Yuv444p16);
  CHECK_FALSE(format_of(AV_CODEC_ID_H264, AV_PIX_FMT_YUV420P));
  CHECK_FALSE(format_of(AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV420P10LE));
  CHECK_FALSE(format_of(AV_CODEC_ID_AV1, AV_PIX_FMT_YUV420P10LE));
  CHECK_FALSE(format_of(AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV422P10LE));
  CHECK_FALSE(format_of(AV_CODEC_ID_AV1, AV_PIX_FMT_GRAY10LE));
  CHECK_FALSE(format_of(AV_CODEC_ID_FFV1, AV_PIX_FMT_GBRP));
  CHECK_FALSE(format_of(AV_CODEC_ID_H264, AV_PIX_FMT_NONE));
  CHECK_FALSE(software_planar_format(TrackInfo{.kind = TrackKind::Audio}));
  // The file hides the top or the left edge: decoded in software.
  CHECK(format_of(AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV420P10LE, {.top = 140}) == PixelFormat::Yuv420p10);
  CHECK_FALSE(format_of(AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV420P10LE, {.bottom = 140, .right = 8}));
}

TEST_CASE("unreadable_video: a codec without an allowed decoder is refused before the chain",
          "[media][color]") {
  const auto refused = [](AVCodecID codec) {
    AVCodecParameters* par = avcodec_parameters_alloc();
    par->codec_type = AVMEDIA_TYPE_VIDEO;
    par->codec_id = codec;
    par->width = 640;
    par->height = 480;
    par->format = AV_PIX_FMT_YUV420P;
    auto copy = CodecParameters::copy_of(*par);
    avcodec_parameters_free(&par);
    REQUIRE(copy);
    return unreadable_video(TrackInfo{.kind = TrackKind::Video, .parameters = *copy});
  };
  CHECK_FALSE(refused(AV_CODEC_ID_H264));
  CHECK_FALSE(refused(AV_CODEC_ID_WMV3));
  const auto wmv2 = refused(AV_CODEC_ID_WMV2);
  REQUIRE(wmv2);
  CHECK(wmv2->code == RefusalCode::DecoderUnavailable);
  CHECK(wmv2->detail.contains("wmv2"));
}

// RGBA has a pixel format in core/frame.h, which let it through to the chain: the video closed on its first
// image, with an error that named a matrix.
TEST_CASE("unreadable_video: RGB pixels are refused before the chain, packed or planar", "[media][color]") {
  const auto refused = [](AVPixelFormat format) {
    AVCodecParameters* par = avcodec_parameters_alloc();
    par->codec_type = AVMEDIA_TYPE_VIDEO;
    par->codec_id = AV_CODEC_ID_FFV1;
    par->width = 640;
    par->height = 480;
    par->format = format;
    auto copy = CodecParameters::copy_of(*par);
    avcodec_parameters_free(&par);
    REQUIRE(copy);
    return unreadable_video(TrackInfo{.kind = TrackKind::Video, .parameters = *copy});
  };
  for (const AVPixelFormat format :
       {AV_PIX_FMT_RGBA, AV_PIX_FMT_RGBA64LE, AV_PIX_FMT_BGRA, AV_PIX_FMT_GBRP}) {
    INFO(av_get_pix_fmt_name(format));
    const auto refusal = refused(format);
    REQUIRE(refusal);
    CHECK(refusal->code == RefusalCode::FormatUnsupported);
    CHECK(refusal->detail == "pixel format " + std::string(av_get_pix_fmt_name(format)));
  }
  CHECK_FALSE(refused(AV_PIX_FMT_YUV444P16LE));
}

TEST_CASE("color: without a matrix, BT.2020 primaries or a PQ or HLG transfer give BT.2020 (A15-08)",
          "[media][color]") {
  const auto matrix = [](AVColorPrimaries primaries, AVColorTransferCharacteristic transfer) {
    FramePtr f = frame(3840, 2160, AV_PIX_FMT_YUV420P10LE);
    f->color_primaries = primaries;
    f->color_trc = transfer;
    return color_info(*f, AV_PIX_FMT_YUV420P10LE).value().matrix;
  };
  CHECK(matrix(AVCOL_PRI_BT2020, AVCOL_TRC_SMPTE2084) == ColorMatrix::Bt2020Ncl);
  CHECK(matrix(AVCOL_PRI_BT2020, AVCOL_TRC_UNSPECIFIED) == ColorMatrix::Bt2020Ncl);
  CHECK(matrix(AVCOL_PRI_UNSPECIFIED, AVCOL_TRC_ARIB_STD_B67) == ColorMatrix::Bt2020Ncl);
  CHECK(matrix(AVCOL_PRI_BT709, AVCOL_TRC_BT709) == ColorMatrix::Bt709);
  CHECK(matrix(AVCOL_PRI_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED) == ColorMatrix::Bt709);
}
