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

i18n::Translated cut_notice(const OpenedChain& /*opened*/) {
  return i18n::ui_tr("Interpolation off: the graphics card cannot keep up");
}

void MotionGuard::turn_off(Chain& chain) {
  off_ = true;
  chain.live.set_rife_factor(Factor{.num = 1, .den = 1});  // the engine stays loaded
  chain.ui.set_motion_note(
      i18n::tr("Interpolation is off for this video: the graphics card could not keep up. It comes back with "
               "the next video, with Retry, or when an interpolation setting changes."));
}

bool MotionGuard::held(Chain& chain) {
  if (!cut_holds(memory_, chain.running)) {
    if (memory_.cut || off_) {
      log_channel("app")->info("interpolation back: asked again, or its settings changed");
      memory_.cut.reset();
      watch_.reset();
    }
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

bool MotionGuard::watch(Chain& chain, bool room, std::int64_t now_us) {
  if (memory_.cut || !chain.running.auto_off) return false;
  const bool counting =
      chain.live.free_active() && !chain.session.view().paused && !chain.live.hidden() && room;
  if (!watch_.note(now_us, chain.live.motion_tally(), counting)) return false;
  log_channel("app")->warn("interpolation off: less than one interpolated frame per pair for {} s ({})",
                           watch_.behind(), free_status_text(chain.live.free_info(now_us)));
  memory_.cut = interpolation_choice(chain.running);
  turn_off(chain);
  chain.ui.controls().warn(cut_notice(chain.opened), now_us);
  return true;
}

}  // namespace kirari::app::play
