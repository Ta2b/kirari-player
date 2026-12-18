// Guarding interpolation during playback: the contract is in motion_cut.h.
#include "app/play/live/motion_cut.h"

#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_stats.h"
#include "app/play/session/session.h"
#include "app/play/ui/ui.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

bool MotionGuard::held(Chain& chain) {
  if (cut_ && *cut_ != interpolation_choice(chain.running)) {
    log_channel("app")->info("interpolation rendered: its choice changed in the settings");
    cut_.reset();
    watch_.reset();
    chain.live.set_rife_factor(factor_of(chain.running));
    chain.ui.set_motion_note({});
  }
  return cut_.has_value();
}

// A chosen GMFSS that does not hold one interpolated frame per pair for about 10 s (the same rule as the
// cut-off, counted even when "Turn off if the card cannot keep up" is off): say so once per video, without
// cutting anything or changing the choice. GMFSS still produces a few interpolated frames while dropping
// frames on screen: the cut-off, which waits until it produces none, would not trigger.
void MotionGuard::watch_gmfss(Chain& chain, bool counting, std::int64_t now_us) {
  if (gmfss_told_ || chain.running.motion_engine != MotionEngine::Gmfss) return;
  if (!gmfss_watch_.note(now_us, chain.live.motion_tally(), counting)) return;
  gmfss_told_ = true;
  log_channel("app")->warn("GMFSS has not kept up with the cadence for {} s ({})", gmfss_watch_.behind(),
                           free_status_text(chain.live.free_info(now_us)));
  chain.ui.controls().warn(
      i18n::ui_tr("GMFSS is too heavy for this graphics card at this frame rate: DistilDRBA keeps up"),
      now_us);
}

bool MotionGuard::watch(Chain& chain, double room_hz, double source_fps, std::int64_t now_us) {
  if (cut_) return false;
  const bool active = chain.live.free_active() && !chain.session.view().paused && !chain.live.hidden() &&
                      room_hz >= 2.0 * source_fps;
  if (!chain.running.auto_off) watch_gmfss(chain, active, now_us);  // otherwise the cut-off says it
  const bool counting = chain.running.auto_off && active;
  if (!watch_.note(now_us, chain.live.motion_tally(), counting)) return false;
  log_channel("app")->warn("interpolation off: less than one interpolated frame per pair for {} s ({})",
                           watch_.behind(), free_status_text(chain.live.free_info(now_us)));
  cut_ = interpolation_choice(chain.running);
  chain.live.set_rife_factor(Factor{.num = 1, .den = 1});  // the card returned to SPAN; the engine stays
                                                           // loaded
  chain.ui.controls().warn(chain.running.motion_engine == MotionEngine::Gmfss
                               ? i18n::ui_tr("GMFSS is too heavy for this graphics card at this frame rate: "
                                             "DistilDRBA keeps up")
                               : i18n::ui_tr("Interpolation off: the graphics card cannot keep up"),
                           now_us);
  chain.ui.set_motion_note(
      i18n::tr("Interpolation is off for this video: the graphics card could not keep up. It comes back with "
               "the next video, with Retry, or when an interpolation setting changes."));
  return true;
}

}  // namespace kirari::app::play
