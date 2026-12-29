// The panes of glass (ui/glass_shape.h) drawn from the picture behind them: the picture reduced to half its
// size, blurred by a dual Kawase filter (Bjørge, "Bandwidth-Efficient Rendering", SIGGRAPH 2015), then one
// pass per pane, which bends it at the rim as a convex lens does, lowers its luminance under white text and
// adds the light on the edge.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include <libplacebo/dispatch.h>
#include <libplacebo/renderer.h>

#include "app/play/ui/glass_shape.h"
#include "core/types.h"

namespace kirari::app::play {

// Half the size, then one more half at each step: a blur of 5 steps spreads over some 60 pixels.
inline constexpr std::size_t kGlassLevels = 6;

// How a blur is made: `steps` halvings, and the spacing of the samples, around 1.
struct GlassBlur {
  std::size_t steps = 1;
  float spacing = 1.0F;
};
GlassBlur glass_blur(float spread);

class GlassPass {
 public:
  explicit GlassPass(pl_gpu gpu) : gpu_(gpu) {}
  GlassPass(const GlassPass&) = delete;
  GlassPass& operator=(const GlassPass&) = delete;
  ~GlassPass();

  // What lies behind: the picture, of the target's size and encoding, and what the interface drew under the
  // panes (premultiplied, in the same encoding); null: nothing.
  struct Behind {
    pl_tex picture = nullptr;
    pl_tex under = nullptr;
  };
  // Whether a picture can be read by draw(): not flipped, sampled with a linear filter.
  static bool readable(pl_tex picture, const pl_frame& target);
  // The panes drawn on target.planes[0]. ui: the interface's colours.
  std::expected<void, Refusal> draw(pl_dispatch dispatch, std::span<const GlassShape> shapes,
                                    const Behind& behind, const pl_frame& target, const pl_color_space& ui);
  // A pane that reads nothing: its plain colour, its rim and its shadow. Returns what it covers.
  std::expected<pl_rect2d, Refusal> draw_plain(pl_dispatch dispatch, const GlassShape& shape, pl_tex into,
                                               const pl_frame& target, const pl_color_space& ui) const;
  void release();

 private:
  std::expected<void, Refusal> make_levels(pl_tex like);
  std::expected<void, Refusal> read_behind(pl_dispatch dispatch, const Behind& behind,
                                           const pl_rect2d& region, const pl_frame& target,
                                           const pl_color_space& ui) const;
  // From level `from` to level `to`, one apart: down when `to` is the smaller picture.
  std::expected<void, Refusal> blur_step(pl_dispatch dispatch, std::size_t from, std::size_t to,
                                         const pl_rect2d& region, float spacing) const;
  std::expected<pl_rect2d, Refusal> draw_pane(pl_dispatch dispatch, const GlassShape& shape, pl_tex into,
                                              const pl_frame& target, const pl_color_space& ui,
                                              bool plain) const;

  pl_gpu gpu_;
  std::array<pl_tex, kGlassLevels> levels_{};
};

}  // namespace kirari::app::play
