// The AV1 grain a decoder exports (AV_FRAME_DATA_FILM_GRAIN_PARAMS) instead of applying it, copied into
// core's type (core/film_grain.h): nothing from FFmpeg leaves media (docs/av1-grain.md).
#pragma once

#include <memory>
#include <optional>

#include "core/film_grain.h"
#include "core/frame.h"

extern "C" {
struct AVFilmGrainParams;
struct AVFrame;
}

namespace kirari::media {

// The AV1 parameters, nothing for another kind of grain (H.274).
std::optional<Av1Grain> av1_grain_of(const AVFilmGrainParams& params);

// What the grain assumes about the decoded image (Av1Grain::width…).
struct ExportedGrainFrame {
  int width = 0;
  int height = 0;
  int bit_depth = 8;
  ColorMatrix matrix = ColorMatrix::Bt709;
  ColorRange range = ColorRange::Limited;
};

// The grain exported with the image, if it changes the image (grain_visible): nothing otherwise, nor without
// exported grain.
std::shared_ptr<const Av1Grain> exported_grain(const AVFrame& frame, const ExportedGrainFrame& decoded = {});

}  // namespace kirari::media
