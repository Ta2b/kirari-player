// Le grain AV1 exporté par le décodeur ; le contrat est dans film_grain_av.h.
#include "media/film_grain_av.h"

#include <algorithm>
#include <cstddef>

extern "C" {
#include <libavutil/film_grain_params.h>
#include <libavutil/frame.h>
}

namespace kirari::media {

namespace {

void copy_chroma(const AVFilmGrainAOMParams& aom, Av1Grain& out) {
  for (std::size_t c = 0; c < 2; ++c) {
    out.num_uv_points[c] = aom.num_uv_points[c];
    for (std::size_t i = 0; i < 10; ++i)
      out.uv_points[c][i] = {aom.uv_points[c][i][0], aom.uv_points[c][i][1]};
    std::copy_n(aom.ar_coeffs_uv[c], 25, out.ar_coeffs_uv[c].begin());
    out.uv_mult[c] = aom.uv_mult[c];
    out.uv_mult_luma[c] = aom.uv_mult_luma[c];
    out.uv_offset[c] = aom.uv_offset[c];
  }
}

}  // namespace

std::optional<Av1Grain> av1_grain_of(const AVFilmGrainParams& params) {
  if (params.type != AV_FILM_GRAIN_PARAMS_AV1) return std::nullopt;
  const AVFilmGrainAOMParams& aom = params.codec.aom;
  Av1Grain out;
  out.seed = params.seed;
  out.num_y_points = aom.num_y_points;
  for (std::size_t i = 0; i < 14; ++i) out.y_points[i] = {aom.y_points[i][0], aom.y_points[i][1]};
  out.chroma_scaling_from_luma = aom.chroma_scaling_from_luma != 0;
  out.scaling_shift = aom.scaling_shift;
  out.ar_coeff_lag = aom.ar_coeff_lag;
  std::copy_n(aom.ar_coeffs_y, 24, out.ar_coeffs_y.begin());
  out.ar_coeff_shift = aom.ar_coeff_shift;
  out.grain_scale_shift = aom.grain_scale_shift;
  out.overlap = aom.overlap_flag != 0;
  out.limit_output_range = aom.limit_output_range != 0;
  copy_chroma(aom, out);
  return out;
}

std::shared_ptr<const Av1Grain> exported_grain(const AVFrame& frame, const ExportedGrainFrame& decoded) {
  const AVFrameSideData* side = av_frame_get_side_data(&frame, AV_FRAME_DATA_FILM_GRAIN_PARAMS);
  if (side == nullptr || side->size < sizeof(AVFilmGrainParams)) return nullptr;
  auto grain = av1_grain_of(*reinterpret_cast<const AVFilmGrainParams*>(side->data));
  if (!grain || !grain_visible(*grain)) return nullptr;
  grain->width = decoded.width;
  grain->height = decoded.height;
  grain->bit_depth = decoded.bit_depth;
  grain->matrix = decoded.matrix;
  grain->range = decoded.range;
  return std::make_shared<const Av1Grain>(*grain);
}

}  // namespace kirari::media
