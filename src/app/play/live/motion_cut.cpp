// Guarding interpolation during playback: the contract is in motion_cut.h.
#include "app/play/live/motion_cut.h"

#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_stats.h"
#include "app/play/session/session.h"
#include "app/play/ui/ui.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

void MotionGuard::turn_off(Chain& chain) {
  off_ = true;
  chain.live.set_rife_factor(Factor{.num = 1, .den = 1});  // the engine stays loaded
  chain.ui.set_motion_note(
      i18n::tr("Interpolation is off for this video: the graphics card could not keep up. It comes back with "
               "the next video, with Retry, or when an interpolation setting changes."));
}

bool MotionGuard::held(Chain& chain) {
  if (!memory_.cut) return false;
  if (*memory_.cut != interpolation_choice(chain.running)) {
    log_channel("app")->info("interpolation back: its choice or the chain changed in the settings");
    memory_.cut.reset();
    watch_.reset();
    if (std::exchange(off_, false)) {
      chain.live.set_rife_factor(factor_of(chain.running));
      chain.ui.set_motion_note({});
    }
    return false;
  }
  if (!off_) {
    log_channel("app")->info("interpolation stays off: it was cut earlier in this video");
    turn_off(chain);
  }
  return true;
}

// A chosen GMFSS that does not hold one interpolated frame per pair for about 10 s (the same rule as the
// cut-off, counted even when "Turn off if the card cannot keep up" is off): say so once per video, without
// cutting anything or changing the choice. GMFSS still produces a few interpolated frames while dropping
// frames on screen: the cut-off, which waits until it produces none, would not trigger.
void MotionGuard::watch_gmfss(Chain& chain, bool counting, std::int64_t now_us) {
  if (memory_.gmfss_told || chain.running.motion_engine != MotionEngine::Gmfss) return;
  if (!gmfss_watch_.note(now_us, chain.live.motion_tally(), counting)) return;
  memory_.gmfss_told = true;
  log_channel("app")->warn("GMFSS has not kept up with the cadence for {} s ({})", gmfss_watch_.behind(),
                           free_status_text(chain.live.free_info(now_us)));
  chain.ui.controls().warn(
      i18n::ui_tr("GMFSS is too heavy for this graphics card at this frame rate: DistilDRBA keeps up"),
      now_us);
}

bool MotionGuard::watch(Chain& chain, bool room, std::int64_t now_us) {
  if (memory_.cut) return false;
  const bool active =
      chain.live.free_active() && !chain.session.view().paused && !chain.live.hidden() && room;
  if (!chain.running.auto_off) watch_gmfss(chain, active, now_us);  // otherwise the cut-off says it
  const bool counting = chain.running.auto_off && active;
  if (!watch_.note(now_us, chain.live.motion_tally(), counting)) return false;
  log_channel("app")->warn("interpolation off: less than one interpolated frame per pair for {} s ({})",
                           watch_.behind(), free_status_text(chain.live.free_info(now_us)));
  memory_.cut = interpolation_choice(chain.running);
  turn_off(chain);
  chain.ui.controls().warn(chain.running.motion_engine == MotionEngine::Gmfss
                               ? i18n::ui_tr("Interpolation off: GMFSS is too heavy for this graphics card; "
                                             "try DistilDRBA")
                               : i18n::ui_tr("Interpolation off: the graphics card cannot keep up"),
                           now_us);
  return true;
}

}  // namespace kirari::app::play
