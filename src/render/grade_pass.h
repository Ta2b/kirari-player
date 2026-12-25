// The HDR grade on the GPU: one compute pass (shaders/grade-pass.glsl) and the 3D table it reads
// (shaders/grade-table.glsl). Internal to render: Grade (grade.h) gives it its values and hands it out, as a
// hook of the renderer or from one image to another.
//
// The table holds what follows from the light of a pixel alone: the look (up to nineteen LUTs and their
// softened toe) and the compression toward the display, or the light and the saturation of colors drawn from
// their curve of grays (GradeParams::an_vivid). It is filled at the first render that needs it, then again
// after a change of LUT, strength or display. An approximation: 0.06 dE ITP on average against the same grade
// in double precision, 0.6 for one color in a hundred.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include <libplacebo/colorspace.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/gpu.h>
#include <libplacebo/shaders/custom.h>

#include "core/types.h"
#include "render/cube_lut.h"
#include "render/grade_params.h"
#include "render/output_tune.h"

namespace kirari::render {

class GradePass {
 public:
  // Refusal if the GPU has no compute shaders with tiles of 16 pixels, or no format for the table.
  static std::expected<std::unique_ptr<GradePass>, Refusal> create(pl_gpu gpu, pl_hook_stage stage);
  ~GradePass();
  GradePass(const GradePass&) = delete;
  GradePass& operator=(const GradePass&) = delete;
  GradePass(GradePass&&) = delete;
  GradePass& operator=(GradePass&&) = delete;

  // The LUT of each slot (nullptr: none): their textures are made again. A refusal leaves the old ones.
  std::expected<void, Refusal> set_looks(const std::array<const CubeLut*, kLookSlots>& luts);
  // The values of the next render; `tune`: the compression toward the display (nothing: skipped).
  void set(const GradeParams& params, const std::optional<OutputTune>& tune);

  // The pass on an image encoded for the target, for pl_render_image.
  const pl_hook* hook() const;
  // The same from a source image straight to its graded codes, both of the same size (`out`: storable). Where
  // takes() is false, the renderer has to convert the image: pl_render_image and the hook.
  bool takes(const pl_color_space& source, const pl_color_space& target);
  bool draw(pl_dispatch dispatch, pl_tex in, pl_tex out);

  // The fills of the table since creation (tests).
  std::uint64_t fills() const;
  // The GPU refused the last pass: libplacebo drops the hook, and images come out without their grade until
  // the renderer's errors are cleared or the settings change.
  bool failed() const;

 private:
  struct Impl;
  explicit GradePass(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::render
