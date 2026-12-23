// The calibration screen in the player's window (calibration_view.h), opened by "Calibrate now" (Video >
// General, the home screen): the measure starts at once, shows its progress and can be stopped; its end says
// what was kept and can copy the trials. The result is this display's calibration file, which Auto plays.
// The first-launch assistant measures with the same run (calibration_run.h) on its own screen.
#pragma once

#include <filesystem>
#include <optional>

#include "app/play/bench/auto_bench_run.h"
#include "app/play/player/player.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "core/settings.h"

namespace kirari::app::play {

// The calibration runs on this window's display, in the data folder. display_hdr: the output a playback will
// ask for (hdr_wanted), not the one the window has now: the home screen can still be in HDR10 after the
// setting changed. engines: the engines the runs play (the assistant's choice, not yet in settings.toml);
// nothing: those of settings.toml.
BenchPlan calibration_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                           const std::filesystem::path& data_dir, bool display_hdr,
                           const std::optional<core::Settings>& engines = std::nullopt);

// What the screen leaves: the settings as they should be written (the calibrated Auto after a measure, or
// the user's Custom settings if they keep them; base as it is after a stop or a failure), and whether the
// window closed, after which the player writes them and quits.
struct CalibrationOutcome {
  PlaySettings settings;
  bool closed = false;
};

// The calibration on this window. base: the settings of play.toml; forced_sdr: --sdr.
CalibrationOutcome calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings base,
                                       bool forced_sdr);

}  // namespace kirari::app::play
