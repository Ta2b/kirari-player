// The loop round after a gap in time (sleep, freeze): the contract and its references are in after_gap.h.
#include "app/play/player/after_gap.h"

#include <cstdint>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/loop_watch.h"
#include "app/play/session/frame_stats.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

AfterGap after_gap(Session& session, const ChainEngines& c, PlayerUi& ui, SleepWatch& watch,
                   const WindowEvents& window, bool& announced) {
  loop_turned();
  const std::optional<std::int64_t> gap_us = watch.turn(sleep_unaware_now_us(), suspend_aware_now_us());
  if (!gap_us) return {};
  std::optional<std::expected<void, Refusal>> health;
  if (c.backend) health = c.backend->kernels()->health();
  return after_gap_seen(session, ui.controls(), *gap_us,
                        watch.last_kind(window.last_aware_us()) == GapKind::Sleep, health, announced,
                        host_now_us());
}

AfterGap after_gap_seen(Session& session, Controls& controls, std::int64_t gap_us, bool sleep_seen,
                        const std::optional<std::expected<void, Refusal>>& health, bool& announced,
                        std::int64_t now_us) {
  const auto log = log_channel("app");
  const std::int64_t at = session.view().position_us;
  const bool was_announced = std::exchange(announced, false);
  const bool sleep = was_announced || sleep_seen;
  // A sleep only seen on waking (logind lock refused, missed signal) reopens the chain like an announced
  // sleep: its lost buffers say nothing either.
  AfterGap out{.reopen = sleep, .paused = sleep};
  log->warn("{:.1f} s gap ({}): resync to {}", static_cast<double>(gap_us) / 1e6,
            was_announced ? "sleep announced, pause"
            : sleep       ? "sleep, pause, chain reopened"
                          : "loop frozen, no pause",
            format_position(at));
  if (health && !*health) {
    // The restart keeps the sleep's pause.
    if (health->error().code == RefusalCode::DeviceLost) return {.lost = health->error(), .paused = sleep};
    log->warn("GPU on wake-up: {}; the chain reopens", health->error().detail);
    out.reopen = true;
  }
  if (sleep) session.command(cmd::Pause{});
  // Inside the source on screen: from its very start, a seek may land on the one before.
  if (const std::int64_t target = session.kept_target_us(); target != kNoPts && !out.reopen)
    session.command(cmd::Seek{.target_us = target, .exact = true});
  // A reopening chain shows "Loading" for seconds: the message waits for its first frame, or it would expire
  // before anyone sees why the video is paused.
  if (sleep && out.reopen) {
    controls.defer(i18n::ui_tr("Paused after sleep"));
  } else if (sleep) {
    controls.notify(i18n::ui_tr("Paused after sleep"), now_us);
  }
  return out;
}

bool pause_for_sleep(Session& session) {
  const bool playing = !session.paused();
  session.command(cmd::Pause{});
  return playing;
}

void after_announced_sleep(Session& session, bool& announced, bool was_playing) {
  // The flag left raised would make a freeze of the loop, ten minutes later, read as a sleep.
  if (!std::exchange(announced, false) || !was_playing) return;
  log_channel("app")->info("the announced sleep did not happen: playback goes on");
  session.command(cmd::Play{});
}

}  // namespace kirari::app::play
