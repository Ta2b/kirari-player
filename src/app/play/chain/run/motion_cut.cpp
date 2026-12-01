// La garde de l'interpolation pendant la lecture : le contrat est dans motion_cut.h.
#include "app/play/chain/run/motion_cut.h"

#include "app/play/chain/run/chain.h"
#include "app/play/chain/run/chain_stats.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/session.h"
#include "app/play/ui/ui.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

bool MotionGuard::held(Chain& chain) {
  if (cut_ && *cut_ != interpolation_choice(chain.running)) {
    log_channel("app")->info("interpolation rendue : son choix a changé dans les réglages");
    cut_.reset();
    watch_.reset();
    chain.live.set_rife_factor(factor_of(chain.running));
    chain.ui.set_motion_note({});
  }
  return cut_.has_value();
}

// GMFSS choisi qui ne tient pas une image interpolée par paire pendant environ 10 s (la même règle que la
// coupure, comptée même quand « Couper si la carte ne suit pas » est éteint) : le dire une fois par vidéo,
// sans rien couper ni changer le choix. GMFSS sort encore quelques images interpolées en perdant des images
// à l'écran : la coupure, qui attend qu'il n'en sorte plus, ne se déclencherait pas.
void MotionGuard::watch_gmfss(Chain& chain, bool counting, std::int64_t now_us) {
  if (gmfss_told_ || chain.running.motion_engine != MotionEngine::Gmfss) return;
  if (!gmfss_watch_.note(now_us, chain.live.motion_tally(), counting)) return;
  gmfss_told_ = true;
  log_channel("app")->warn("GMFSS ne tient pas la cadence depuis {} s ({})", gmfss_watch_.behind(),
                           free_status_text(chain.live.free_info(now_us)));
  chain.ui.controls().warn(
      i18n::ui_tr("GMFSS is too heavy for this graphics card at this frame rate: DistilDRBA keeps up"),
      now_us);
}

bool MotionGuard::watch(Chain& chain, double room_hz, double source_fps, std::int64_t now_us) {
  if (cut_) return false;
  const bool active = chain.live.free_active() && !chain.session.view().paused && !chain.live.hidden() &&
                      room_hz >= 2.0 * source_fps;
  if (!chain.running.auto_off) watch_gmfss(chain, active, now_us);  // sinon la coupure le dit
  const bool counting = chain.running.auto_off && active;
  if (!watch_.note(now_us, chain.live.motion_tally(), counting)) return false;
  log_channel("app")->warn("interpolation coupée : moins d'une image interpolée par paire depuis {} s ({})",
                           watch_.behind(), free_status_text(chain.live.free_info(now_us)));
  cut_ = interpolation_choice(chain.running);
  chain.live.set_rife_factor(Factor{.num = 1, .den = 1});  // la carte rendue à SPAN ; le moteur reste chargé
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
