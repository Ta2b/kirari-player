// A gap in time realigns the clocks by an exact seek to the frame before; a sleep also pauses playback, with
// a message. A freeze of the loop (title bar held under Windows, SIGSTOP) is not a sleep: neither pause nor
// message. A device lost during the gap stops playback on DeviceLost (restart paused). After a sleep,
// announced (sleep_notice.h) or only seen on waking, the chain reopens: under Linux, video memory is not
// always kept (NVreg_PreserveVideoMemoryAllocations=0) and its lost buffers say nothing. Another GPU refusal
// on waking reopens the chain too, instead of stopping the video.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "app/play/live/chain_setup.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/session/session.h"
#include "app/play/ui/ui.h"
#include "core/types.h"

namespace kirari::app::play {

struct AfterGap {
  std::optional<Refusal> lost;  // the device is lost: the restart
  bool reopen = false;
  bool paused = false;  // a sleep: playback is paused, including in the restart that follows
};
// The loop round after a gap. announced: a sleep announced before the gap (reset to false here).
AfterGap after_gap(Session& session, const ChainEngines& c, PlayerUi& ui, SleepWatch& watch,
                   const WindowEvents& window, bool& announced);
// The same round, the gap already measured (tested alone): gap_us, its duration; sleep_seen: SleepWatch saw a
// sleep in it; health: the GPU's state on waking (nothing: no backend); now_us, the message's instant.
AfterGap after_gap_seen(Session& session, Controls& controls, std::int64_t gap_us, bool sleep_seen,
                        const std::optional<std::expected<void, Refusal>>& health, bool& announced,
                        std::int64_t now_us);

// Before a sleep the system announces (sleep_notice.h): playback pauses. True if it was playing.
bool pause_for_sleep(Session& session);
// The system wakes, or gives up the announced sleep (another program refused it, lid reopened): announced is
// still true when no gap came, and a playback the announcement alone paused goes on.
void after_announced_sleep(Session& session, bool& announced, bool was_playing);

}  // namespace kirari::app::play
