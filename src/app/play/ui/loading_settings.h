// The settings menu during a preparation (engine build): engine, model or resolution can be changed there
// without waiting for the end. A live setting (colours, sound) waits for playback to start, then applies; a
// setting that requires reloading stops the preparation, and the video reopens at once with it, at the same
// place (player_run.cpp: run_chain).
#pragma once

#include <optional>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

class PlayerUi;

// What the menu requested during the current preparation.
struct LoadingChange {
  std::optional<PlaySettings> live;     // live: applied as soon as playback starts
  std::optional<PlaySettings> reopen;   // "Apply (reloads the video)"
  std::optional<EngineChange> engines;  // another engine, or the engines screen
  std::optional<PlaySettings> restart;  // "Apply (restarts the player)"
  // "Calibrate now": the preparation stops, the calibration runs, then the video reopens (Reopen::calibrate)
  bool calibrate = false;
  bool stops() const { return reopen || engines || restart || calibrate; }
  // The settings to reopen with: those of "Apply", otherwise the last live ones, otherwise `current`.
  PlaySettings settings_or(const PlaySettings& current) const;
};

// The refusal key of a preparation stopped by a menu setting: nothing is held against the stage.
inline constexpr std::string_view kSettingsChangedKey = "engine.settings-changed";

// The inputs of a preparation round that concern the menu: p (or the "Settings" button) opens or closes it,
// its settings and "Calibrate now" go into `change`. The other inputs stay in `actions`.
void take_loading_inputs(PlayerUi& ui, std::vector<Input>& actions, LoadingChange& change);

}  // namespace kirari::app::play
