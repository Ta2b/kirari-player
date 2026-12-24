// The settings and the command-line options, one inside the other: an option replaces the setting for the
// playback, without writing it to play.toml. Apart from settings.h, so that the chain plan reads the settings
// without seeing the command line.
#pragma once

#include <span>
#include <string>
#include <vector>

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

// The settings of this playback: those of play.toml, replaced by the given options.
PlaySettings settings_for(const PlaySettings& saved, const PlayOptions& options);
// What play.toml must keep: the current settings, except those an option gave for this playback and that the
// menu has not changed since (started: those at the start of playback); those keep the file's value. A trial
// option never enters it.
PlaySettings settings_to_save(const PlaySettings& running, const PlaySettings& from_file,
                              const PlaySettings& started, const PlayOptions& options);
// The options whose setting the player has changed since (as settings_to_save tells), those left earlier
// first (PlayOptions::left). play.toml keeps the new value: replayed for the next video or by a restart, the
// option would undo it.
std::vector<std::string> options_left(const PlaySettings& running, const PlaySettings& started,
                                      const PlayOptions& options);
// The options as if these had not been given.
PlayOptions without_options(PlayOptions options, std::span<const std::string> left);
// The playback options that follow from them (model, height, RIFE, HDR).
PlayOptions options_for(const PlayOptions& options, const PlaySettings& settings);

}  // namespace kirari::app::play
