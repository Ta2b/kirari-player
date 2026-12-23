// Dimming of dangerous flashes at display time (media/flash_dimmer.h, docs/flash-limiter.md): a libplacebo
// hook on RGB, before Anime4K, sharpening and the grade, that multiplies the light of each point by its
// cell's gain, interpolated between cells.
//
// The gain applies in linear light (pl_shader_linearize on the image's space at this step: SDR, PQ or HLG),
// the same on R, G and B: hue, lines and grain keep their shape, only the light goes down. The grid is small
// (16 × 9 cells at most): an array of variables, without a texture.
//
// The gains are computed on the source's light (media/flash_dimmer.h). A frame graded before the warp has the
// grade's: the gain goes through the curve of that grade (grade_curve.h), and the light that remains is the
// one the grade gives the dimmed source.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include <libplacebo/shaders/custom.h>

#include "render/grade_curve.h"

namespace kirari::render {

inline constexpr int kFlashDimMaxCells = 16 * 9;

class FlashDimHook {
 public:
  FlashDimHook() = default;
  FlashDimHook(const FlashDimHook&) = delete;
  FlashDimHook& operator=(const FlashDimHook&) = delete;
  FlashDimHook(FlashDimHook&&) = delete;
  FlashDimHook& operator=(FlashDimHook&&) = delete;
  ~FlashDimHook() = default;

  // The hook of the coming frame, for its gains (w × h cells, row by row, from 0 to 1); nullptr if no gain is
  // below 1, or if the grid exceeds kFlashDimMaxCells. graded: the curve of the HDR10 grade the frame already
  // carries; nothing for a frame in its source's light.
  const pl_hook* hook_for(int w, int h, std::span<const float> gains,
                          const std::optional<GradeCurve>& graded = std::nullopt);

  // Successful and failed passes, for the log.
  std::uint64_t applied() const { return applied_; }
  std::uint64_t failed() const { return failed_; }

 private:
  static pl_hook_res run(void* priv, const pl_hook_params* params);
  pl_hook_res apply(const pl_hook_params& params);

  pl_hook hook_{};
  int w_ = 0;
  int h_ = 0;
  std::array<float, kFlashDimMaxCells> gains_{};
  std::optional<GradeCurve> curve_;
  std::uint64_t applied_ = 0;
  std::uint64_t failed_ = 0;
};

}  // namespace kirari::render
