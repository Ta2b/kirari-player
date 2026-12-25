// Dimming of dangerous flashes at display time (media/flash_dimmer.h, docs/flash-limiter.md): a libplacebo
// hook on RGB, before Anime4K, sharpening and the grade, that multiplies the light of the image by one gain.
//
// The gain applies in linear light (pl_shader_linearize on the image's space at this step: SDR, PQ or HLG),
// the same on R, G and B: hue, lines and grain keep their shape, only the light goes down.
//
// The gain is computed on the source's light (media/flash_dimmer.h). A frame graded before the warp has the
// grade's: the gain goes through the curve of that grade (grade_curve.h), and the light that remains is the
// one the grade gives the dimmed source.
#pragma once

#include <cstdint>
#include <optional>

#include <libplacebo/shaders/custom.h>

#include "render/grade_curve.h"

namespace kirari::render {

// What the gains of media/flash_dimmer.h leave of a flash: `source` nits between its dark and its bright
// frames, over a dark one of `darkest` nits at most, for a gain near `floor`. `shown`: the most they may
// become on screen.
struct FlashStep {
  double source = 10.0;
  double darkest = 32.0;
  double floor = 0.2;
  double shown = 14.0;
};
// The gain of a frame whose light goes through the HDR10 grade of `curve`, before or after. The grade
// stretches dark grays, so that the step left in the source is shown up to twice as tall: the gain goes down
// until it is not, by that much up to twice the floor, by less above, not at all at 1.
float graded_flash_gain(float gain, const GradeCurve& curve, const FlashStep& step);

class FlashDimHook {
 public:
  FlashDimHook() = default;
  FlashDimHook(const FlashDimHook&) = delete;
  FlashDimHook& operator=(const FlashDimHook&) = delete;
  FlashDimHook(FlashDimHook&&) = delete;
  FlashDimHook& operator=(FlashDimHook&&) = delete;
  ~FlashDimHook() = default;

  // The hook of the coming frame, for its gain, from 0 to 1; nullptr at 1. graded: the curve of the HDR10
  // grade the frame already carries; nothing for a frame in its source's light.
  const pl_hook* hook_for(float gain, const std::optional<GradeCurve>& graded = std::nullopt);

  // Successful and failed passes, for the log.
  std::uint64_t applied() const { return applied_; }
  std::uint64_t failed() const { return failed_; }

 private:
  static pl_hook_res run(void* priv, const pl_hook_params* params);
  pl_hook_res apply(const pl_hook_params& params);

  pl_hook hook_{};
  float gain_ = 1.0F;
  std::optional<GradeCurve> curve_;
  std::uint64_t applied_ = 0;
  std::uint64_t failed_ = 0;
};

}  // namespace kirari::render
