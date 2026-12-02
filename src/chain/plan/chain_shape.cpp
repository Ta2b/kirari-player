// La forme de la chaîne (anneau, ordre du warp) et ses avis ; le contrat est dans chain_shape.h.
#include "chain/plan/chain_shape.h"

#include <algorithm>

#include "app/play/settings/settings.h"  // label(MotionEngine) : le refus se dit dans l'interface
#include "chain/plan/free_engines.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

int top_factor(const ChainSettings& settings, double display_hz, double source_fps) {
  if (settings.rife_factor < 2) return 1;
  if (!settings.rife_auto) return settings.rife_factor / std::max(settings.rife_factor_den, 1);
  // Auto : jusqu'à rife_factor, et pas au-delà de ce que l'écran (ou le plafond choisi) affiche.
  const int ceiling = core::auto_ceiling(core::auto_limit_hz(display_hz, settings.auto_cap), source_fps);
  // Le warp et l'anneau suivent l'écran, pas le facteur demandé (6 à 165 Hz sur 23,976 i/s).
  return std::max(ceiling, 1);
}

int order_factor(const ChainSettings& settings, double display_hz, double source_fps) {
  if (settings.rife_factor < 2 || !settings.rife_auto) return top_factor(settings, display_hz, source_fps);
  // Le plafond choisi (auto_cap) ne décide pas : le changer en lecture ne rouvre pas la chaîne (B22-03).
  return std::max(core::auto_ceiling(display_hz, source_fps), 1);
}

static_assert(kMaxRingSlots >= 8 && kMaxRingSlots >= kGmfssRingSlots);

std::uint32_t ring_depth(const ChainSettings& settings, Factor factor, double display_hz, double source_fps) {
  if (settings.rife_auto && factor.num > factor.den) {
    if (display_hz <= 0.0 || source_fps <= 0.0) return 8U;
    factor = Factor{.num = top_factor(settings, display_hz, source_fps), .den = 1};
  }
  const int den = std::max(factor.den, 1);
  const std::uint32_t depth = factor.num >= 5 * den ? 8U : factor.num >= 3 * den ? 6U : 4U;
  // GMFSS (gmfss_wanted) : une paire forte coûte plus qu'une période de source, une paire tenue presque rien.
  // Dix images d'avance (167 ms à 60 i/s) permettent de préparer les images coûteuses en avance.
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
          .motion_precision = settings.motion_precision,
          .span_order = settings.span_order,
          .rife_fused = settings.rife_fused,
          .drba_fused = settings.drba_fused,
          .smooth_drawings = settings.smooth_drawings,
          .cubic_warp = settings.cubic_warp,
          .motion_720p = settings.motion_720p,
          .pan_lock = settings.pan_lock,
          .pair_scale = settings.pair_scale,
          .gmfss_half_flow = settings.gmfss_half_flow};
}

bool fits(const OpenedChain& opened, const ChainSettings& wanted) {
  if (wanted.rife_factor < 2) return true;
  const ChainShape shape = chain_shape(wanted, opened);
  return shape.ring <= opened.shape.ring && shape.warp_after_span == opened.shape.warp_after_span;
}

std::string free_refusal(MotionEngine engine) {
  if (free_instants_limit(engine) == 0)
    return i18n::tr_format("{} cannot compute at a free instant", label(engine));
  return {};
}

}  // namespace kirari::app::play
