// The mpv hooks embedded in render (src/render/shaders/), byte for byte. The .cpp that defines them is
// generated at build time by embed_shaders.cmake.
#pragma once

#include <string_view>

namespace kirari::render::shaders {

// The grade's //!PARAM (the anime pass is read behind them).
extern const std::string_view anime_hdr_params;
// The grade's three passes: 1/8 local map, ~2.5% smoothed area, then the "anime" pass (anchored surfaces,
// only emitters rise, local map guided by the pixel).
extern const std::string_view anime_hdr_anime;
// The look: a 3D .cube LUT (cube_lut.h) blended into the image after the grade, before the true black. The
// //!TEXTURE AJG_LUT block is appended behind this text at run time.
extern const std::string_view anime_hdr_look;
// Tenth pass, specific to this repository: OLED true black (smoothstep toe below black_hi).
extern const std::string_view anime_hdr_black;
// Sharpening (render/sharpen.h): an adaptive unsharp mask on SCALED.
extern const std::string_view sharpen;

}  // namespace kirari::render::shaders
