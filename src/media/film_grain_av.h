// Le grain AV1 qu'un décodeur exporte (AV_FRAME_DATA_FILM_GRAIN_PARAMS) au lieu de l'appliquer, recopié dans
// le type de core (core/film_grain.h) : rien de FFmpeg ne sort de media (docs/grain-av1.md).
#pragma once

#include <memory>
#include <optional>

#include "core/film_grain.h"

extern "C" {
struct AVFilmGrainParams;
struct AVFrame;
}

namespace kirari::media {

// Les paramètres AV1, rien pour un autre type de grain (H.274).
std::optional<Av1Grain> av1_grain_of(const AVFilmGrainParams& params);

// Le grain exporté avec l'image, s'il change l'image (grain_visible) : rien sinon, ni sans grain exporté.
std::shared_ptr<const Av1Grain> exported_grain(const AVFrame& frame);

}  // namespace kirari::media
