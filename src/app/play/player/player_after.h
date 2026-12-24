// After the loop of one opening of the chain (player_run.cpp): what makes it reopen without the user asking.
// Internal to player_run.cpp.
#pragma once

#include <optional>
#include <string>

#include "app/play/live/chain.h"
#include "app/play/player/disk_question.h"  // kFolderIoLimit
#include "app/play/player/player_engines.h"
#include "app/play/session/episodes.h"
#include "app/play/session/session.h"
#include "core/types.h"

namespace kirari::app::play {

class Pipeline;

// The source changed size (source_resize.h; too often: a refusal, stored in `failure`), the file is still
// growing, or the video is finished and the folder's next episode is requested: marks chain.reopen (and
// chain.next_file). Nothing when the chain is already reopening or playback failed.
void plan_follow_up(Player& p, Chain& chain, const Session& session, const Pipeline& pipeline,
                    const GrowingFile& opened_file, std::optional<Refusal>& failure);

// The folder's neighbouring episodes, once it answers, given to the bar: the ⏮ and ⏭ buttons, the end
// announcement (its countdown only if continuous playback will start the next one), and the episode to
// compare this one with to find its opening and ending (Player::theme_neighbour). Then the step a key asked
// for. Once per round of the loop, never waits.
void follow_episodes(Player& p, Chain& chain);
// A video opens: the bar forgets the previous one's neighbours. Those of a video whose chain reopens stay.
void clear_episodes(const Player& p);

// The video's series on AniList (Player::series), requested as soon as a setting wants it (online credits,
// Discord, anime lists) and requested again at each new video.
void follow_series(Player& p, const Chain& chain);

// The anime lists (Player::lists): the position given to tracking, and the advanced lists announced on
// screen.
void follow_lists(Player& p, const Chain& chain);

// The episode shown on Discord (Player::discord) when the setting wants it; cleared otherwise.
void follow_discord(Player& p, const Chain& chain);

// The opening and ending of a video without credits chapters: the background search started if the setting
// wants it (Player::themes), then its result set in the playback's chapters as soon as it arrives.
void follow_themes(Player& p, Chain& chain);

}  // namespace kirari::app::play
