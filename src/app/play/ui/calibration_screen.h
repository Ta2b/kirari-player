// The calibration screen in the player's window (calibration_view.h): the startup question when this
// display's profile is not up to date (bench/calibration_offer.h), and "Calibrate now" from Video > General.
// Nothing is measured without the user's go-ahead; the measure shows its progress and can be stopped; its
// end says what was kept. The result is this display's calibration file, which Auto plays.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include "app/play/bench/auto_bench_run.h"
#include "app/play/bench/calibration_offer.h"
#include "app/play/player/player.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "core/settings.h"

namespace kirari::app::play {

// The calibration runs on this window's display, in the data folder. engines: the engines the runs play
// (the assistant's choice, not yet in settings.toml); nothing: those of settings.toml.
BenchPlan calibration_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                           const std::filesystem::path& data_dir,
                           const std::optional<core::Settings>& engines = std::nullopt);

// How the screen opens.
enum class CalibrationEntry : unsigned char {
  Startup,       // the startup question first, with why and "Don't offer again"
  StartupVideo,  // the same, a video given at launch waiting: "Later" plays it
  Settings,      // "Calibrate now" in the settings: the measure starts at once
};

// What the screen leaves: the settings as they should be written (the choices edited on the question, the
// calibrated Auto after a measure or the user's Custom settings if they keep them, "Don't offer again"; base
// as it is after "Later", a stop or a failure), and whether the window closed, after which the player
// writes them and quits.
struct CalibrationOutcome {
  PlaySettings settings;
  bool closed = false;
};

// The calibration on this window. base: the settings of play.toml.
CalibrationOutcome calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings base,
                                       CalibrationEntry entry, std::string why = {});

// The startup question (calibration_offer.h), asked when it is due, once per launch; play.toml
// (settings_path) is written again when the screen changed chosen. False if the window closed.
bool offer_calibration_at_startup(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                  const std::filesystem::path& settings_path, PlaySettings& chosen,
                                  const CalibrationHost& host, StartupFacts facts);

}  // namespace kirari::app::play
