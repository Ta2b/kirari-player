// The settings menu during a preparation (loading_settings.h): the settings received, and the preparation
// stopped to reopen the video with them.
#include "app/play/ui/loading_settings.h"

#include <filesystem>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

#include "app/play/live/chain.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/player_run.h"
#include "app/play/ui/ui.h"
#include "core/log.h"

namespace kirari::app::play {

const PlaySettings& LoadingChange::begin(const PlaySettings& settings) {
  if (live) live = follow_running(*live, shown, settings);
  shown = settings;
  return live ? *live : shown;
}

std::optional<PlaySettings> LoadingChange::replay(const PlaySettings& opened) {
  const std::optional<PlaySettings> changed = std::exchange(live, std::nullopt);
  if (!changed) return std::nullopt;
  return follow_running(*changed, shown, opened);
}

std::optional<PlaySettings> LoadingChange::left_by_close(const std::optional<PlaySettings>& unsaved,
                                                         const PlaySettings& asked) {
  if (auto changed = replay(unsaved.value_or(asked))) return changed;
  return unsaved;
}

PlaySettings LoadingChange::settings_or(const PlaySettings& current) const {
  if (restart) return *restart;
  if (reopen) return *reopen;
  return live.value_or(current);
}

void take_loading_inputs(PlayerUi& ui, std::vector<Input>& actions, LoadingChange& change) {
  std::vector<Input> kept;
  for (Input& input : actions) {
    const bool taken = std::visit(
        [&]<typename T>(T& value) {
          if constexpr (std::is_same_v<T, ToggleSettings>) {
            ui.toggle_settings(value);
          } else if constexpr (std::is_same_v<T, ToggleConsole>) {
            ui.toggle_console();
          } else if constexpr (std::is_same_v<T, ApplySettings>) {
            if (value.reopen) {
              change.reopen = value.settings;
            } else {
              change.live = value.settings;
              ui.set_running(value.settings);  // the panel does not request again what it has just delivered
            }
          } else if constexpr (std::is_same_v<T, RestartPlayer>) {
            change.restart = std::move(value.settings);
          } else if constexpr (std::is_same_v<T, UseEngine> || std::is_same_v<T, OpenWizard>) {
            change.engines = EngineChange(value);
          } else if constexpr (std::is_same_v<T, StartCalibration>) {
            // The preparation is the one thing that would hold the calibration back: it stops, as playback
            // closes for it (chain.cpp: start_calibration).
            ui.close_settings();
            change.calibrate = true;
          }
          // A single return: MSVC considers unreachable a "return true" that follows an else branch.
          return std::is_same_v<T, ToggleSettings> || std::is_same_v<T, ToggleConsole> ||
                 std::is_same_v<T, ApplySettings> || std::is_same_v<T, RestartPlayer> ||
                 std::is_same_v<T, UseEngine> || std::is_same_v<T, OpenWizard> ||
                 std::is_same_v<T, StartCalibration>;
        },
        input);
    if (!taken) kept.push_back(std::move(input));
  }
  actions = std::move(kept);
  if (change.stops())
    log_channel("app")->info("preparation stopped: a menu setting asks to reopen the video");
}

Reopen reopen_stopped(const LoadingChange& change, const PlaySettings& settings,
                      std::optional<std::filesystem::path> dropped) {
  if (dropped) return {.settings = change.settings_or(settings), .next_file = std::move(dropped)};
  return {.settings = change.settings_or(settings),
          .engines = change.engines,
          .calibrate = change.calibrate,
          .restart = change.restart.has_value()};
}

std::optional<Reopen> stopped_preparation(Player& p, const Refusal& refusal, const PlaySettings& settings,
                                          std::int64_t start_us, bool start_paused) {
  std::optional<std::filesystem::path> dropped;
  if (refusal.key == kDroppedVideoKey) dropped = std::exchange(p.dropped_video, {});
  if (!dropped && refusal.key != kSettingsChangedKey) return std::nullopt;
  Reopen reopen = reopen_stopped(std::exchange(p.loading, {}), settings, std::move(dropped));
  p.keep_tracks(tracks_for_settings(p.relaunch_tracks(), settings, reopen.settings));
  follow_menu(p.kept, settings, reopen.settings);
  reopen.position_us = start_us;
  reopen.paused = start_paused;
  return reopen;
}

}  // namespace kirari::app::play
