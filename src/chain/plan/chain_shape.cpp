// The shape of the chain (ring, warp order) and its notices; the contract is in chain_shape.h.
#include "chain/plan/chain_shape.h"

#include <algorithm>

#include "chain/plan/free_engines.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

int top_factor(const ChainSettings& settings, double display_hz, double source_fps) {
  if (settings.rife_factor < 2) return 1;
  if (!settings.rife_auto) return settings.rife_factor / std::max(settings.rife_factor_den, 1);
  // Auto: what the display (or the chosen cap) shows; rife_factor is only a switch there.
  const int ceiling = core::auto_ceiling(core::auto_limit_hz(display_hz, settings.auto_cap), source_fps);
  // The warp and the ring follow the display, not the requested factor (6 to 165 Hz on 23.976 fps).
  return std::max(ceiling, 1);
}

int order_factor(const ChainSettings& settings, double display_hz, double source_fps) {
  if (settings.rife_factor < 2 || !settings.rife_auto) return top_factor(settings, display_hz, source_fps);
  // The chosen cap (auto_cap) does not decide: changing it during playback does not reopen the chain.
  return std::max(core::auto_ceiling(display_hz, source_fps), 1);
}

static_assert(kMaxRingSlots >= 8 && kMaxRingSlots >= kGmfssRingSlots);

std::uint32_t ring_depth(const ChainSettings& settings, Factor factor, double display_hz, double source_fps) {
  if (settings.rife_auto && factor.num > factor.den) {
    if (display_hz <= 0.0 || source_fps <= 0.0) return 8U;
    factor = Factor{.num = top_factor(settings, display_hz, source_fps), .den = 1};
  }
  const int den = std::max(factor.den, 1);
  // Beyond ×4 (×4.5 included, 9/2), 8; beyond ×10, 8 for ten outputs.
  const auto lead = static_cast<std::uint32_t>(((8 * factor.num) + (10 * den) - 1) / (10 * den));
  const std::uint32_t depth = factor.num > 4 * den
                                  ? std::clamp(lead, 8U, static_cast<std::uint32_t>(kMaxRingSlots))
                              : factor.num >= 3 * den ? 6U
                                                      : 4U;
  // GMFSS (gmfss_wanted): a strong pair costs more than a source period, a held pair almost nothing. Ten
  // frames ahead (167 ms at 60 fps) let the costly frames be prepared in advance.
  const bool gmfss = factor.num > den && settings.motion_engine == MotionEngine::Gmfss;
  return gmfss ? std::max(depth, kGmfssRingSlots) : depth;
}

ChainShape chain_shape(const ChainSettings& settings, const OpenedChain& at) {
  return {
      .ring =
          ring_depth(settings, at.rife_loaded ? factor_of(settings) : Factor{}, at.display_hz, at.source_fps),
      .warp_after_span = at.span && warp_after_span(settings.span_order, at.output_height,
                                                    order_factor(settings, at.display_hz, at.source_fps))};
}

OpenedChain::Loaded loaded_by(const ChainSettings& settings) {
  return {.motion_engine = settings.motion_engine,
          .rife_model = settings.rife_model,
          .gmfss_version = settings.gmfss_version,
          .span_order = settings.span_order,
          .rife_fused = settings.rife_fused,
          .drba_fused = settings.drba_fused,
          .smooth_drawings = settings.smooth_drawings,
          .cubic_warp = settings.cubic_warp};
}

bool fits(const OpenedChain& opened, const ChainSettings& wanted) {
  if (wanted.rife_factor < 2 || !opened.rife_loaded) return true;
  const ChainShape shape = chain_shape(wanted, opened);
  return shape.ring <= opened.shape.ring && shape.warp_after_span == opened.shape.warp_after_span;
}

}  // namespace kirari::app::play
