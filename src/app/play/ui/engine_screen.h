// The assistant (first_run.h) in the player's window: at the first launch, with --first-run, or run again
// during playback from the settings; then settings.toml written. And the backend library that follows from
// it, the preferred network engine tried first (engine_switch.h).
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/backend_library.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/player_engines.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/ui.h"
#include "core/engines.h"
#include "core/settings.h"
#include "gpu/backend.h"

namespace kirari::app::play {

struct EngineScreen {
  PlaceboScreen& screen;
  PlayerUi& ui;
  const PlayOptions& options;
  const PlayerPaths& paths;
  std::filesystem::path engines_path;  // settings.toml
  bool restart_wizard = false;  // reopened from the settings: the whole assistant, from the first screen
};

// The assistant until "Finish", then settings.toml. during_playback: run again during playback ("Cancel"
// changes nothing there). false: the user closed the window.
std::expected<bool, Refusal> run_engine_screen(const EngineScreen& s, core::Settings& engines,
                                               bool during_playback, std::size_t& next_key,
                                               SnapshotPlan& snapshot);

// The wait between two frames of the welcome screen: 16 ms as long as an event has just arrived or a trial
// (--keys, --snapshot) is waiting for its time, 250 ms after a second without an event.
std::int32_t welcome_wait_ms(std::int64_t since_event_us, bool scripted);

// The machine calibration on this window, a loading bar and "Cancel and watch": the calibrated settings, base
// as it is if it fails or is cancelled, nothing if the window closes. It tries the stages base wants in Auto
// (auto_sharper, auto_smoother). automatic: started by Auto itself (auto_calibration.h),
// the bar says why.
std::optional<PlaySettings> calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                                const std::filesystem::path& data_dir, PlaySettings base,
                                                bool automatic = false);

// Auto's own calibration before a video (auto_calibration.h): played on this window when it is due; a cancel,
// a failure or a closed window writes the day into settings.toml (engines, at engines_path), which puts the
// next one off for a week. Stability, when the measure dropped it to keep the other stages, goes off in
// chosen and play.toml. True if it ran, false if it was not due, nothing if the window closed.
std::optional<bool> calibrate_when_due(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings& chosen,
                                       const CalibrationHost& host, core::Settings& engines,
                                       const std::filesystem::path& engines_path);

// The backend libraries shipped with the player or from the build tree (present or not).
std::vector<std::filesystem::path> backend_candidates(const PlayerPaths& paths);

// The network engines whose library is on the machine, for the Engine box.
std::vector<core::EngineId> installed_switchable(const PlayerPaths& paths);

// The library for the chosen engines, the preferred engine's tried first; Vulkan stays the fallback
// (BackendLibrary::choose).
std::expected<std::shared_ptr<BackendLibrary>, Refusal> open_backend(const PlayerPaths& paths,
                                                                     const core::Settings& engines,
                                                                     const gpu::BackendInit& probe);

// What the settings requested, between two openings of the chain: the network engine changed, or the
// assistant run again; then the library reopened (the old one stays if none opens) and p.notice states the
// result. false: the user closed the window.
std::expected<bool, Refusal> handle_engine_change(Player& p, const EngineChange& request);

// The tab's line when the preferred engine refused this GPU and another one replaces it; empty otherwise.
// CUDA refused: the driver, read again, says why (too old, or NVK).
std::string fallback_note(const core::Settings& engines, const std::filesystem::path& library,
                          const GpuFacts& gpu, std::optional<RefusalCode> refused = std::nullopt);

}  // namespace kirari::app::play
