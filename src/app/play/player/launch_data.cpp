// The player's data at launch: the contract is in launch_data.h; the moves themselves are in
// settings/data_dirs.h.
#include "app/play/player/launch_data.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/i18n/system_language.h"
#include "app/play/player/pumped_task.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

void set_launch_language(const std::filesystem::path& settings_file) {
  const auto saved = peek_settings(settings_file);
  i18n::set_language(interface_language(saved ? saved->language : kSystemInterfaceLanguage));
}

std::expected<std::string, Refusal> unregister_for_good(const PlayerPlace& place,
                                                        const std::filesystem::path& engine_settings) {
  auto done = unregister_player(place);
  // Another copy still registered keeps the entry, and what settings.toml says of it.
  if (!done || player_registered(place)) return done;
  auto settings = load_engine_settings(engine_settings);
  if (!settings || !settings->open_with_registered) return done;
  settings->open_with_registered = false;
  if (auto kept = save_engine_settings(engine_settings, *settings); !kept)
    return std::unexpected(std::move(kept.error()));
  return done;
}

bool register_again(const PlayerPlace& place, const std::filesystem::path& engine_settings) {
  auto settings = load_engine_settings(engine_settings);
  if (!settings || !settings->first_run_done || settings->open_with_registered) return false;
  if (const auto registered = register_player(place); !registered) {
    log_channel("app")->warn("Open with: {}", registered.error().detail);
    return false;
  }
  settings->open_with_registered = true;
  if (const auto kept = save_engine_settings(engine_settings, *settings); !kept)
    log_channel("app")->warn("settings.toml: {}", kept.error().detail);
  return true;
}

DataPlaces locate_launch_data(const std::filesystem::path& data, const std::filesystem::path& home,
                              const std::filesystem::path& xdg_cache, bool normal_launch) {
  const auto said = [](const std::string& line) { log_channel("app")->info("data: {}", line); };
  // Engines, models and caches stored locally; those of an earlier version are moved there once. Under Linux,
  // the caches that rebuild themselves then go to ~/.cache/kirari.
  DataPlaces places{.heavy = local_data(data)};
  places.cache = cache_data(home, places.heavy, xdg_cache);
  // --data-dir or --bench-out may point at a throwaway cache on another disk. Moving the personal shots into
  // that cache would make them disappear at the end of the run.
  if (!normal_launch) return places;
  // The TensorRT leftovers (over a GB) go before the moves: on another volume, they would be copied, then
  // removed.
  purge_tensorrt_packages(data, said);
  purge_tensorrt_engines(data / "engines", said);
  move_heavy_data(data, places.heavy, said);
  purge_tensorrt_engines(places.heavy / "engines", said);
  move_cache_data(places.heavy, places.cache, said);
  return places;
}

DataPlaces settle_data(const std::filesystem::path& data, const PlayerPlace& place, bool normal_launch) {
  std::filesystem::path xdg_cache;
#if defined(__linux__)
  // The caches folder the session chose, a fact of the system and not an option.
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr)  // env: system
    xdg_cache = core::path_from_utf8(xdg);
#endif
  const DataPlaces places = locate_launch_data(data, place.home, xdg_cache, normal_launch);
  // A benchmark or a player with its own settings folder tidies nothing of the user's.
  if (!normal_launch) return places;
  const auto said = [](const std::string& line) { log_channel("app")->info("data: {}", line); };
  // Before the window, on this thread, because GNOME attaches a window to its entry when it appears and never
  // after. An entry of a few lines and an icon copied once: nothing that weighs on the launch.
  if (make_window_known(place)) said("hidden entry set, the desktop recognises the window");
#ifdef _WIN32
  // Before settings.toml is loaded for the session. Windows only: there, --unregister is the uninstaller's.
  if (register_again(place, paths::engine_settings(data))) said("back in \"Open with\"");
#endif
  purge_misplaced(user_data(data), said);
  // The purge comes before any engine build, it stays before the window; its duration is said when it is
  // noticeable, to measure what it costs at launch on a slow disk.
  const auto tidy_from = std::chrono::steady_clock::now();
  purge_tensorrt_packages(places.heavy, said);
  tidy_at_launch(data, places.cache / "engines",
                 [](const std::string& line) { log_channel("app")->info("{}", line); });
  // The bench sequence lives in the local folder (paths::bench_clip): the versions it replaces are there.
  if (places.heavy != data) purge_bench_leftovers(places.heavy, said);
  if (const auto took = std::chrono::steady_clock::now() - tidy_from; took > std::chrono::milliseconds(100))
    said(std::format("startup tidy-up in {} ms",
                     std::chrono::duration_cast<std::chrono::milliseconds>(took).count()));
  // Read here: play() sets a play.toml of an earlier version aside meanwhile.
  const std::filesystem::path chosen = chosen_packages_dir(data);
  // A registered player whose folder has moved follows its new place, and the types it is the default of keep
  // the system's names; off the path of the first frame: registry or .desktop entry, update-desktop-database,
  // mimeapps.list, on a background thread.
  const auto registered = std::make_shared<std::atomic<bool>>(false);
  auto registration = start_thread(
      "registration", ThreadReport([registered](const Refusal&) { registered->store(true); }),
      [place, registered, chosen, said](const std::stop_token&, const ThreadReport&) {
        if (refresh_registration(place))
          log_channel("app")->info("data: registration redone at the player's new place");
        if (settle_default_names(place))
          log_channel("app")->info("data: mimeapps.list names the player under the canonical types");
        purge_chosen_packages(chosen, said);
        registered->store(true);
      });
  if (registration) abandon_thread(std::move(*registration), [registered] { return registered->load(); });
  return places;
}

}  // namespace kirari::app::play
