// One opening of the chain (player_run.cpp): engines, HDR, threads, session and main loop, until the end of
// the file, q, or a setting that asks to reopen it. Internal to the player: player.cpp chains the openings;
// stopped_preparation is in ui/loading_settings.cpp.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/engines/engine_switch.h"
#include "app/play/export/export_job.h"
#include "app/play/player/player_engines.h"
#include "app/play/settings/settings.h"
#include "core/types.h"

namespace kirari::app::play {

// End of one opening of the chain: playback is finished (nothing), or the menu asks to reopen it with these
// settings at this position.
struct Reopen {
  PlaySettings settings;
  std::int64_t position_us = 0;
  bool paused = false;                  // playback was paused: it stays so
  std::optional<EngineChange> engines;  // Engines tab: to do before reopening
  std::optional<ExportJob> export_job;  // Export tab: to do before reopening
  bool calibrate = false;               // "Calibrate now": the calibration before reopening
  bool restart = false;  // a setting applied at launch (RestartPlayer): play.toml written, then the relaunch
  std::optional<std::filesystem::path> next_file;  // file dropped on the window: play it instead
                                                   // (empty: the home screen)
  std::optional<std::int64_t> next_start_us;       // the instant to open it at (follow_wizard); nothing: the
                                                   // resume point
  bool next_paused = false;                        // open it paused (follow_wizard)
  // The wizard wrote play.toml: nothing to rewrite there, the reopened video reads it again.
  bool settings_written = false;
  // The window has changed screen, or the source its size; the preset rebuilds the chain for it (work height,
  // multiplier) before reopening.
  bool rederive = false;
};

// A preparation stopped without a stage refusal (player_engines.h: preparation_stopped): the reopening that
// follows, to the dropped video or with the menu's settings (loading_settings.h); nothing otherwise.
std::optional<Reopen> stopped_preparation(Player& p, const Refusal& refusal, const PlaySettings& settings,
                                          std::int64_t start_us, bool start_paused);

// What play.toml keeps of the settings that play (with_kept_choices, settings_to_save). The options they go
// against no longer hold (set_options_left).
PlaySettings settings_kept(const Player& p, const KeptChoices& kept, const PlaySettings& settings);

// One opening of the chain: engines, HDR, threads, session and main loop, until the end of the file, q, or a
// setting that asks to reopen it. start_paused: the reopened playback waits for the user on its first frame.
std::expected<std::optional<Reopen>, Refusal> run_chain(Player& p, PlaySettings settings,
                                                        std::int64_t start_us, bool start_paused = false);

}  // namespace kirari::app::play
