// The end of a chain, playback's and an export's, on the window's thread: what bounds it, and what the window
// shows meanwhile. Its threads are joined and its engines destroyed without a limit of their own: a card that
// no longer answers, or a file on a silent network share, would hold the player forever.
#pragma once

#include <optional>

#include "app/play/player/chain_end.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/player_run.h"
#include "app/play/player/relaunch_target.h"

namespace kirari::app::play {

// The end of the chain stuck for a minute exits the process. tell: the user did not ask to quit (a reopening,
// a failure, the end of the video) and the run is not scripted; it then relaunches on the video wanted in
// place of this one, or received meanwhile, and otherwise says so.
void guard_chain_end(std::optional<CloseWatch>& guard, const Player& p, bool tell,
                     std::optional<RelaunchTarget> wanted);

// The teardown begins, guarded as above. A player leaving for good (closing, relaunch) stops taking the files
// of other launches: nobody would read them (single_instance.h).
void guard_teardown(std::optional<CloseWatch>& guard, const Player& p, AfterChain after,
                    const std::optional<Reopen>& reopen);

// The teardown that follows takes seconds (joining threads, waiting for the GPU, engines): window visible and
// frozen, Windows marks it "Not responding" after five seconds (chain_end.h: what replaces its last frame).
void mask_before_teardown(Player& p, AfterChain after);

}  // namespace kirari::app::play
