// The mpv hooks embedded in render (src/render/shaders/), byte for byte. The .cpp that defines them is
// generated at build time by embed_shaders.cmake.
#pragma once

#include <string_view>

namespace kirari::render::shaders {

// The grade's //!PARAM (the anime pass is read behind them).
extern const std::string_view anime_hdr_params;
// The grade's passes: the emitter detector (twelve passes at 1/4: features, blurs, scene ambience, mask),
// then the "anime" pass (anchored surfaces, deep blacks, contrast, saturation, emitter mask in alpha).
extern const std::string_view anime_hdr_anime;
// The look: a 3D .cube LUT (cube_lut.h) blended into the image after the grade, before the true black. The
// //!TEXTURE AJG_LUT block is appended behind this text at run time.
extern const std::string_view anime_hdr_look;
// The end of the grade, specific to this repository: OLED true black (smoothstep toe below black_hi, on an
// 8x8 local max), compression toward the display, SDR output of the anime method.
extern const std::string_view anime_hdr_black;
// Sharpening (render/sharpen.h): an adaptive unsharp mask on SCALED.
extern const std::string_view sharpen;

}  // namespace kirari::render::shaders
