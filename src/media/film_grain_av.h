// Le grain AV1 qu'un décodeur exporte (AV_FRAME_DATA_FILM_GRAIN_PARAMS) au lieu de l'appliquer, recopié dans
// le type de core (core/film_grain.h) : rien de FFmpeg ne sort de media (docs/grain-av1.md).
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

// Les paramètres AV1, rien pour un autre type de grain (H.274).
std::optional<Av1Grain> av1_grain_of(const AVFilmGrainParams& params);

// Ce que le grain suppose de l'image décodée (Av1Grain::width…).
struct ExportedGrainFrame {
  int width = 0;
  int height = 0;
  int bit_depth = 8;
  ColorMatrix matrix = ColorMatrix::Bt709;
  ColorRange range = ColorRange::Limited;
};

// Le grain exporté avec l'image, s'il change l'image (grain_visible) : rien sinon, ni sans grain exporté.
std::shared_ptr<const Av1Grain> exported_grain(const AVFrame& frame, const ExportedGrainFrame& decoded = {});

}  // namespace kirari::media
