// The light of the image the grade's pass receives (grade_pass.h), as GLSL: vec3 kg_source(vec3 code), the
// nits of BT.2020 of a pixel.
//
// In the renderer (a hook), the image is already encoded for the target. A source image read directly goes
// through what pl_render_image would have done before the grade, without its encoding nor its extra pass: the
// same rules and the same numbers as libplacebo (shaders/colorspace.c: linearize, color map, delinearize).
#pragma once

#include <optional>
#include <string>

#include <libplacebo/colorspace.h>

namespace kirari::render {

// The image encoded for the target: PQ BT.2020, or SDR BT.709 (`sdr`: kg_sdr_gamma and kg_sdr_white).
std::string encoded_light_glsl(bool sdr);

// A source image, on its way to `target` (PQ BT.2020, or SDR BT.709). Nothing if the renderer would do more
// than curves and a matrix: HDR source, tone or gamut mapping, unusual transfer.
std::optional<std::string> source_light_glsl(pl_color_space source, pl_color_space target);

}  // namespace kirari::render
