// Screenshots during playback: the frame read back by the screen after "s" is written in the background to
// the Pictures folder (screenshot_files.h), and a brief message says where, or why it was not. Internal to
// player_run.cpp.
#pragma once

#include "app/play/live/chain.h"
#include "app/play/player/player_engines.h"

namespace kirari::app::play {

void follow_screenshots(Player& p, Chain& chain);

}  // namespace kirari::app::play
