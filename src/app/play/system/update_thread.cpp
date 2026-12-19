// The updates thread (interface in update_thread.h).
#include "app/play/system/update_thread.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <utility>

#include "app/play/player/player.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/update_install.h"
#include "app/play/system/update_trial.h"
#include "app/play/system/updater.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

bool UpdateNews::worth_telling(const UpdateState& state, UpdateMode mode) const {
  if (mode == UpdateMode::Never) return false;
  if (!state.ready_version.empty()) return true;
  return !state.latest_version.empty() && (mode == UpdateMode::Notify || !installs.load());
}

i18n::Translated update_notice(const UpdateState& state) {
  if (!state.ready_version.empty())
    return i18n::ui_tr_format("Kirari {} installs when you close the player", state.ready_version);
  return i18n::ui_tr_format("Update {} available (Settings > General > Application)", state.latest_version);
}

namespace {

void download_once(const std::filesystem::path& update_file, const InstallPlace& install, bool prepare,
                   const std::stop_token& stop) {
  const auto downloaded = download_update(update_file, install, {.prepare = prepare}, stop);
  if (!downloaded && downloaded.error().code != RefusalCode::Cancelled)
    log_channel("app")->warn("update: {}", downloaded.error().detail);  // i18n-ok: log
}

}  // namespace

std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  const std::filesystem::path paths_executable = paths.executable;
  auto started = start_thread(
      "updates", ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("update: {}", refused.detail);  // i18n-ok: log
      }),
      [=, &playing, &news](const std::stop_token& stop, const ThreadReport&) {
        const InstallPlace install = find_install_place(paths_executable);
        news.installs.store(install.kind != InstallKind::Elsewhere);
        clean_install_leftovers(install, update_file.parent_path(), load_update_state(update_file));
        std::mutex mutex;
        std::condition_variable_any wake;
        for (bool first = true; !stop.stop_requested(); first = false) {
          // Read again without touching play.toml's merge base, which only the player moves forward.
          const auto saved = peek_settings(settings_path);
          if (!saved) {
            // A play.toml present but unreadable (antivirus, permissions): "Never" may be written in it, the
            // round checks nothing. A missing file, on the other hand, gives the defaults.
            log_channel("app")->info("update: settings unreadable, round skipped ({})",  // i18n-ok: log
                                     saved.error().detail);
            std::unique_lock lock(mutex);
            wake.wait_for(lock, stop, std::chrono::minutes(30), [] { return false; });
            continue;
          }
          const UpdateMode mode = saved->update_mode;
          const UpdateFrequency frequency = saved->update_frequency;
          const std::int64_t now = core::unix_now_s();
          const bool may_check = first || !playing.load();
          check_updates_if_due(update_file, mode, frequency, may_check, now, stop);
          if (mode == UpdateMode::Auto && install.kind != InstallKind::Elsewhere) {
            // During a video, the download only, bounded in rate; the unpacking waits for the video's end
            // (or, at the latest, the closing).
            download_once(update_file, install, !playing.load(), stop);
            const auto unprepared = [&] {
              const UpdateState current = load_update_state(update_file);
              return !current.fetched_version.empty() && current.ready_version.empty();
            };
            while (unprepared() && playing.load() && !stop.stop_requested()) {
              std::unique_lock lock(mutex);
              wake.wait_for(lock, stop, std::chrono::seconds(30), [] { return false; });
            }
            if (unprepared() && !stop.stop_requested()) download_once(update_file, install, true, stop);
          }
          if (!news.shown.load() && news.worth_telling(load_update_state(update_file), mode))
            news.fresh.store(true);
          if (frequency == UpdateFrequency::Launch) return;
          std::unique_lock lock(mutex);
          wake.wait_for(lock, stop, std::chrono::minutes(30), [] { return false; });
        }
      });
  if (started) return std::move(*started);
  log_channel("app")->warn("update: {}", started.error().detail);  // i18n-ok: log
  return {};
}

void install_update_at_close(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                             bool closed_cleanly) {
  const std::filesystem::path state = paths::update_state(paths.data);
  const InstallPlace place = find_install_place(paths.executable);
  if (closed_cleanly) end_update_trial(state, place);
  const auto saved = peek_settings(settings_path);
  if (!saved || saved->update_mode != UpdateMode::Auto) return;
  const auto installed = install_at_close(state, place);
  if (!installed)
    log_channel("app")->warn("update not installed: {}", installed.error().detail);  // i18n-ok: log
}

}  // namespace kirari::app::play
