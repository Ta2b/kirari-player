// The shaders embedded in render (src/render/shaders/), byte for byte. The .cpp that defines them is
// generated at build time by embed_shaders.cmake.
#pragma once

#include <string_view>

namespace kirari::render::shaders {

// The HDR grade (render/grade_pass.h): what its two shaders share, the table of the look and of the
// compression toward the display, then the pass that reads it.
extern const std::string_view grade_common;
extern const std::string_view grade_table;
extern const std::string_view grade_pass;
// The emitter detector: thirteen passes that put the mask of lights in the image's alpha, in front of the
// grade's pass.
extern const std::string_view emitters;
// Sharpening (render/sharpen.h): an adaptive unsharp mask on SCALED.
extern const std::string_view sharpen;

}  // namespace kirari::render::shaders
