// The AV1 grain exported by the decoder (media/film_grain_av.h): copied as is, ignored if it changes nothing
// or if it is not AV1.
#include "media/film_grain_av.h"

#include <memory>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavutil/film_grain_params.h>
#include <libavutil/frame.h>
}

namespace kirari::media {

namespace {

struct FrameFree {
  void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};
using OwnedFrame = std::unique_ptr<AVFrame, FrameFree>;

// An image carrying an AV1 grain: two luma scaling points, chroma derived from luma, order-1 template.
OwnedFrame grained_frame(int y_points) {
  OwnedFrame frame(av_frame_alloc());
  AVFilmGrainParams* params = av_film_grain_params_create_side_data(frame.get());
  REQUIRE(params != nullptr);
  params->type = AV_FILM_GRAIN_PARAMS_AV1;
  params->seed = 7391;
  AVFilmGrainAOMParams& aom = params->codec.aom;
  aom.num_y_points = y_points;
  aom.y_points[0][0] = 0;
  aom.y_points[0][1] = 20;
  aom.y_points[1][0] = 255;
  aom.y_points[1][1] = 40;
  aom.chroma_scaling_from_luma = y_points > 0 ? 1 : 0;
  aom.scaling_shift = 11;
  aom.ar_coeff_lag = 1;
  aom.ar_coeffs_y[0] = -3;
  aom.ar_coeffs_y[3] = 12;
  aom.ar_coeffs_uv[1][24] = 5;
  aom.ar_coeff_shift = 7;
  aom.uv_mult[0] = 128;
  aom.uv_mult_luma[1] = 192;
  aom.uv_offset[1] = 256;
  aom.overlap_flag = 1;
  return frame;
}

}  // namespace

TEST_CASE("AV1 grain: the exported parameters are copied as they are", "[media][grain]") {
  const OwnedFrame frame = grained_frame(2);
  const std::shared_ptr<const Av1Grain> grain = exported_grain(*frame);
  REQUIRE(grain);
  CHECK(grain->seed == 7391);
  CHECK(grain->num_y_points == 2);
  CHECK(grain->y_points[1][0] == 255);
  CHECK(grain->y_points[1][1] == 40);
  CHECK(grain->chroma_scaling_from_luma);
  CHECK(grain->scaling_shift == 11);
  CHECK(grain->ar_coeff_lag == 1);
  CHECK(grain->ar_coeffs_y[0] == -3);
  CHECK(grain->ar_coeffs_y[3] == 12);
  CHECK(grain->ar_coeffs_uv[1][24] == 5);
  CHECK(grain->ar_coeff_shift == 7);
  CHECK(grain->uv_mult[0] == 128);
  CHECK(grain->uv_mult_luma[1] == 192);
  CHECK(grain->uv_offset[1] == 256);
  CHECK(grain->overlap);
  CHECK_FALSE(grain->limit_output_range);
}

TEST_CASE("AV1 grain: nothing without visible grain, without exported grain or for an H.274 grain",
          "[media][grain]") {
  CHECK_FALSE(exported_grain(*grained_frame(0)));  // no scaling point: synthesis adds nothing
  const OwnedFrame bare(av_frame_alloc());
  CHECK_FALSE(exported_grain(*bare));
  OwnedFrame h274 = grained_frame(2);
  reinterpret_cast<AVFilmGrainParams*>(
      av_frame_get_side_data(h274.get(), AV_FRAME_DATA_FILM_GRAIN_PARAMS)->data)
      ->type = AV_FILM_GRAIN_PARAMS_H274;
  CHECK_FALSE(exported_grain(*h274));
}

}  // namespace kirari::media
