// "kirari play": playback from end to end, from launch to closing the window.
//
//   file ─▶ media (decoding) ─▶ gpu (SPAN ×2, interpolation) ─▶ ring ─▶ screen (libplacebo, Vulkan)
//                 ├─▶ audio (SDL3, master clock)
//                 └─▶ subs (libass) ─▶ subtitle layer
//
// The main thread's loop waits for SDL events and for presentation (FIFO); between two vsyncs, it empties its
// mailbox and moves the session forward.
#pragma once

#include <expected>
#include <filesystem>
#include <vector>

#include "app/play/player/options.h"
#include "app/play/system/config_home.h"
#include "app/play/system/default_player.h"
#include "core/types.h"

namespace kirari::app::play {

struct PlayerPaths {
  std::filesystem::path home;  // the user's folder (SDL_GetUserFolder)
  // The player's folder (SDL_GetPrefPath): update.toml, updates/, plans/, shaders.cache. Registration as the
  // default player starts from its grandparent (place_of).
  std::filesystem::path data;
  std::filesystem::path executable;  // the player itself, which registration as the default player names
  std::filesystem::path engines;     // built engines (under cache)
  // The folder for heavy data (packages, downloaded models, LUTs); empty: the parent of engines.
  std::filesystem::path heavy;
  // The caches that rebuild themselves (derived models, shots, shader cache); empty: the data folder. Under
  // Linux, ~/.cache/kirari.
  std::filesystem::path cache;
  std::filesystem::path
      settings;  // play.toml, user.toml, bench.toml…; empty: the parent of engines (--data-dir)
  std::vector<std::filesystem::path>
      backends;                  // kirari_backend_cuda.so, kirari_backend_vulkan.so…, by preference
  std::filesystem::path models;  // shipped models: models/onnx (SPAN), models/rife; looked up last
  // Written by play(): true when an engine has just been updated and the player must relaunch (play() then
  // returns without an error, window closed). nullptr: the relaunch is not requested.
  bool* relaunch = nullptr;
  // Written with relaunch: why (main.cpp passes it to the relaunched player, --relaunched=). nullptr: not
  // said.
  RelaunchedFor* relaunch_reason = nullptr;
  // The user's player, holder of the single instance: only it downloads and installs updates, and watches the
  // trial of a new version (update_thread.h). Another launch (an option, a scripted run) only announces them.
  bool updates = false;
};

// Where the player lives, for registration and the updates page.
inline PlayerPlace place_of(const PlayerPaths& paths) {
  return {.executable = paths.executable,
          .home = paths.home,
          .data = user_data(paths.data),
          .config =
              config_home().value_or(std::filesystem::path()),  // $XDG_CONFIG_HOME, as registration reads it
          .data_dirs = system_data_dirs(),
          .app_data = paths.data,
          .installs = paths.updates};
}

// Reads the file to the end, until "q" or the window closes. SDL must be initialized (video and audio) and
// the log sinks installed.
std::expected<void, Refusal> play(const PlayOptions& launch_options, const PlayerPaths& paths);

// --bake-looks: the LUT stack of `settings_file` (play.toml), intensities and order included, composed into a
// single 65-point LUT written to `out`; without a window.
std::expected<void, Refusal> bake_looks(const std::filesystem::path& settings_file,
                                        const std::filesystem::path& luts_dir,
                                        const std::filesystem::path& out);

}  // namespace kirari::app::play
