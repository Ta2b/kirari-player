// Fixe les règles de couleur reprises de the-database-mpv video/mp_image.c:998-1019
// et 1060-1069, video/csputils.c:192-214, et les refus de ce que core/frame.h ne sait pas dire.
#include "media/color.h"

#include <cstring>
#include <memory>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavutil/mastering_display_metadata.h>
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

TEST_CASE("color : formats de pixel du vocabulaire, les autres refusés", "[media][color]") {
  CHECK(map_pixel_format(AV_PIX_FMT_NV12) == PixelFormat::Nv12);
  CHECK(map_pixel_format(AV_PIX_FMT_P010LE) == PixelFormat::P010);
  CHECK(map_pixel_format(AV_PIX_FMT_P016LE) == PixelFormat::P016);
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

TEST_CASE("color : une source non étiquetée est devinée par sa taille, comme mpv", "[media][color]") {
  const auto guess = [](int w, int h) { return *color_info(*frame(w, h), AV_PIX_FMT_YUV420P); };
  CHECK(guess(1920, 1080).matrix == ColorMatrix::Bt709);
  CHECK(guess(1920, 1080).primaries == Primaries::Bt709);
  CHECK(guess(1280, 400).matrix == ColorMatrix::Bt709);  // largeur HD
  CHECK(guess(720, 576).matrix == ColorMatrix::Bt601);
  CHECK(guess(720, 576).primaries == Primaries::Bt601_625);
  CHECK(guess(720, 480).primaries == Primaries::Bt601_525);
  CHECK(guess(720, 486).primaries == Primaries::Bt601_525);
  CHECK(guess(640, 360).primaries == Primaries::Bt709);  // ni PAL ni NTSC
  CHECK(guess(720, 480).transfer == Transfer::Bt1886);
  CHECK(guess(720, 480).range == ColorRange::Limited);
  CHECK(guess(720, 480).siting == ChromaSiting::Left);
}

TEST_CASE("color : siting deviné d'après la plage, centré sans sous-échantillonnage", "[media][color]") {
  // mp_image.c:1060-1069 : gauche en plage limitée (MPEG), centré en plage pleine (JPEG).
  CHECK(color_info(*frame(64, 48), AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Left);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUVJ420P), AV_PIX_FMT_YUVJ420P)->siting == ChromaSiting::Center);
  FramePtr full = frame(64, 48);
  full->color_range = AVCOL_RANGE_JPEG;
  CHECK(color_info(*full, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Center);
  full->chroma_location = AVCHROMA_LOC_LEFT;  // une étiquette explicite l'emporte
  CHECK(color_info(*full, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Left);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUV444P16LE), AV_PIX_FMT_YUV444P16LE)->siting ==
        ChromaSiting::Center);
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_RGBA), AV_PIX_FMT_RGBA)->siting == ChromaSiting::Center);
}

TEST_CASE("color : HDR10 lu en PQ et HLG, ignoré en SDR même invalide", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  AVMasteringDisplayMetadata* mastering = add_mastering(*f);
  mastering->has_luminance = 1;
  mastering->max_luminance = av_make_q(1000, 1);
  mastering->min_luminance = av_make_q(1, 10000);
  f->color_trc = AVCOL_TRC_BT709;  // reste d'un master HDR sur une source SDR
  CHECK_FALSE(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());
  f->color_trc = AVCOL_TRC_SMPTE2084;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr->max_luminance == 1000.0F);
  f->color_trc = AVCOL_TRC_ARIB_STD_B67;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());

  mastering->max_luminance = av_make_q(-5, 1);  // invalide : ignoré, l'image reste lisible
  CHECK(refusal_of(*f) == std::nullopt);
  CHECK_FALSE(color_info(*f, AV_PIX_FMT_YUV420P10LE)->hdr.has_value());
}

TEST_CASE("color : primaires devinées d'après la matrice", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  f->colorspace = AVCOL_SPC_BT2020_NCL;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::Bt2020);
  f->colorspace = AVCOL_SPC_SMPTE170M;
  f->height = 576;
  f->width = 720;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::Bt601_625);
}

TEST_CASE("color : plage pleine pour YUVJ et RGB, RGB en sRGB sans matrice", "[media][color]") {
  CHECK(color_info(*frame(64, 48, AV_PIX_FMT_YUVJ420P), AV_PIX_FMT_YUVJ420P)->range == ColorRange::Full);
  FramePtr jpeg = frame(64, 48);
  jpeg->color_range = AVCOL_RANGE_JPEG;
  const auto full = *color_info(*jpeg, AV_PIX_FMT_YUV420P);
  CHECK(full.range == ColorRange::Full);
  CHECK(full.transfer == Transfer::Srgb);  // transfert inconnu en plage pleine

  FramePtr rgb = frame(64, 48, AV_PIX_FMT_RGBA);
  rgb->colorspace = AVCOL_SPC_BT709;  // une étiquette YUV sur des pixels RGB est sans objet
  const auto color = *color_info(*rgb, AV_PIX_FMT_RGBA);
  CHECK(color.matrix == ColorMatrix::Rgb);
  CHECK(color.range == ColorRange::Full);
  CHECK(color.transfer == Transfer::Srgb);
}

TEST_CASE("color : étiquettes reconnues", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  f->colorspace = AVCOL_SPC_BT2020_NCL;
  f->color_primaries = AVCOL_PRI_BT2020;
  f->color_trc = AVCOL_TRC_ARIB_STD_B67;
  f->chroma_location = AVCHROMA_LOC_CENTER;
  const auto hlg = *color_info(*f, AV_PIX_FMT_YUV420P10LE);
  CHECK(hlg.transfer == Transfer::Hlg);
  CHECK(hlg.siting == ChromaSiting::Center);
  f->color_trc = AVCOL_TRC_GAMMA28;  // BT.470 BG, courant sur les DVD PAL
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Bt1886);
  f->color_trc =
      AVCOL_TRC_GAMMA22;  // B15-05 : rip d'un master sRGB, plus près de la courbe sRGB que de BT.1886
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Srgb);
  f->color_trc = AVCOL_TRC_BT2020_10;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Bt1886);
  f->color_trc = AVCOL_TRC_LINEAR;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->transfer == Transfer::Linear);
  f->color_primaries = AVCOL_PRI_SMPTE431;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P10LE)->primaries == Primaries::DciP3);
}

TEST_CASE("color : une matrice voisine de celles du vocabulaire la remplace", "[media][color]") {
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

TEST_CASE("color : ce que core/frame.h ne sait pas dire est refusé ou approché", "[media][color]") {
  FramePtr f = frame(1920, 1080);
  for (const AVColorSpace space : {AVCOL_SPC_ICTCP, AVCOL_SPC_IPT_C2, AVCOL_SPC_YCGCO, AVCOL_SPC_SMPTE2085}) {
    f->colorspace = space;
    CHECK(refusal_of(*f) == RefusalCode::FormatUnsupported);
  }
  f->colorspace = AVCOL_SPC_BT709;
  f->color_trc = AVCOL_TRC_LOG;
  CHECK(refusal_of(*f) == RefusalCode::FormatUnsupported);
  f->color_trc = AVCOL_TRC_BT709;
  f->color_primaries = AVCOL_PRI_SMPTE432;  // P3 D65 : Display P3, pas DCI-P3 (autre blanc)
  CHECK(refusal_of(*f) == std::nullopt);
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->primaries == Primaries::DisplayP3);
  f->color_primaries = AVCOL_PRI_BT709;
  f->color_trc = AVCOL_TRC_SMPTE240M;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->transfer == Transfer::Bt1886);
  f->color_trc = AVCOL_TRC_BT709;
  f->chroma_location = AVCHROMA_LOC_BOTTOM;
  CHECK(color_info(*f, AV_PIX_FMT_YUV420P)->siting == ChromaSiting::Center);
  // Sans sous-échantillonnage, le siting est sans objet.
  FramePtr full = frame(1920, 1080, AV_PIX_FMT_YUV444P16LE);
  full->chroma_location = AVCHROMA_LOC_BOTTOM;
  CHECK(refusal_of(*full) == std::nullopt);
}

TEST_CASE("color : métadonnées HDR10 lues, valeurs hors bornes physiques refusées", "[media][color]") {
  FramePtr f = frame(3840, 2160);
  auto none = hdr_metadata(*f);
  REQUIRE(none.has_value());
  CHECK_FALSE(none->has_value());

  AVContentLightMetadata* light = av_content_light_metadata_create_side_data(f.get());
  light->MaxCLL = 800;
  light->MaxFALL = 200;
  auto only_light = hdr_metadata(*f);
  REQUIRE(only_light.has_value());
  REQUIRE(only_light->has_value());
  CHECK((*only_light)->max_cll == 800.0F);
  CHECK((*only_light)->max_luminance == 0.0F);  // inconnu

  AVMasteringDisplayMetadata* mastering = add_mastering(*f);
  mastering->has_luminance = 1;
  mastering->max_luminance = av_make_q(4000, 1);
  mastering->min_luminance = av_make_q(5, 1000);
  CHECK((*hdr_metadata(*f))->max_luminance == 4000.0F);

  mastering->min_luminance = av_make_q(5000, 1);  // au-dessus du maximum
  CHECK_FALSE(hdr_metadata(*f));
  mastering->min_luminance = av_make_q(0, 1);
  mastering->has_primaries = 1;
  mastering->display_primaries[0][0] = av_make_q(3, 2);  // x > 1
  auto refused = hdr_metadata(*f);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FormatUnsupported);
  mastering->display_primaries[0][0] = av_make_q(708, 1000);
  light->MaxCLL = 20000;
  CHECK_FALSE(hdr_metadata(*f));
}

TEST_CASE("track_color : la couleur du flux, devinée comme celle d'une image", "[media][color]") {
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

  // Une définition standard sans étiquette : BT.601, comme pour une image décodée.
  const auto dvd = track_color(track_of(720, 480, AV_PIX_FMT_YUV420P, AVCOL_SPC_UNSPECIFIED,
                                        AVCOL_PRI_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED));
  REQUIRE(dvd);
  CHECK(dvd->matrix == ColorMatrix::Bt601);
  CHECK(dvd->primaries == Primaries::Bt601_525);
  CHECK(dvd->transfer == Transfer::Bt1886);

  // Pas une piste vidéo, ou pas de paramètres : rien.
  CHECK_FALSE(track_color(TrackInfo{.kind = TrackKind::Audio}));
  CHECK_FALSE(track_color(TrackInfo{.kind = TrackKind::Video}));
}

TEST_CASE("color : sans matrice, des primaires BT.2020 ou un transfert PQ ou HLG donnent BT.2020 (A15-08)",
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
