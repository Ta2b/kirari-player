// The settings menu during a preparation (engine build): engine, model or resolution can be changed there
// without waiting for the end. A live setting (colours, sound) waits for playback to start, then applies; a
// setting that requires reloading stops the preparation, and the video reopens at once with it, at the same
// place (player_run.cpp: run_chain).
#pragma once

#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

class PlayerUi;
struct Reopen;  // player_run.h

// What the menu requested during the current preparation.
struct LoadingChange {
  std::optional<PlaySettings> live;  // live: applied as soon as playback starts (replay)
  PlaySettings shown;  // the settings the menu started from: what live changed is counted from them
  std::optional<PlaySettings> reopen;   // "Apply (reloads the video)"
  std::optional<EngineChange> engines;  // another engine, or the engines screen
  std::optional<PlaySettings> restart;  // "Apply (restarts the player)"
  // "Calibrate now": the preparation stops, the calibration runs, then the video reopens (Reopen::calibrate)
  bool calibrate = false;
  bool stops() const { return reopen || engines || restart || calibrate; }
  // The preparation of a chain with these settings begins: a live setting kept from a chain given up on the
  // way (moved to Vulkan) goes over to the new one. Returns what the menu shows.
  const PlaySettings& begin(const PlaySettings& settings);
  // The settings to apply once playback has started, emptied; nothing if the menu touched none. Only what it
  // changed: the opening has settled the rest since (HDR output, the chain).
  std::optional<PlaySettings> replay(const PlaySettings& opened);
  // The window closes before the asked chain is open: what to write all the same, the settings of a requested
  // reopening (unsaved, Player::unsaved) with what the menu changed since; nothing if the user changed none.
  // Emptied, like replay.
  std::optional<PlaySettings> left_by_close(const std::optional<PlaySettings>& unsaved,
                                            const PlaySettings& asked);
  // The settings to reopen with: those of "Apply", otherwise the last live ones, otherwise `current`.
  PlaySettings settings_or(const PlaySettings& current) const;
};

// What a stopped preparation reopens: the video with what the menu asked, or the video dropped meanwhile.
// Either way with the settings changed since, which are then written before the next video.
Reopen reopen_stopped(const LoadingChange& change, const PlaySettings& settings,
                      std::optional<std::filesystem::path> dropped);

// The refusal key of a preparation stopped by a menu setting: nothing is held against the stage.
inline constexpr std::string_view kSettingsChangedKey = "engine.settings-changed";

// The inputs of a preparation round that concern the menu: p (or the "Settings" button) opens or closes it,
// its settings and "Calibrate now" go into `change`. The other inputs stay in `actions`.
void take_loading_inputs(PlayerUi& ui, std::vector<Input>& actions, LoadingChange& change);

}  // namespace kirari::app::play
