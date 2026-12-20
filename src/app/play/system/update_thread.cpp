// The updates thread (interface in update_thread.h).
#include "app/play/system/update_thread.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <tuple>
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
  if (!state.ready_version.empty() && ready_here.load()) return true;
  return !state.latest_version.empty() && (mode == UpdateMode::Notify || !installs.load());
}

i18n::Translated update_notice(const UpdateState& state, bool ready_here) {
  if (!state.ready_version.empty() && ready_here)
    return i18n::ui_tr_format("Kirari {} installs when you close the player", state.ready_version);
  return i18n::ui_tr_format("Update {} available (Settings > General > Application)", state.latest_version);
}

namespace {

void download_once(const std::filesystem::path& update_file, const InstallPlace& install,
                   std::function<bool()> playing, const std::stop_token& stop) {
  const auto downloaded = download_update(update_file, install, {.playing = std::move(playing)}, stop);
  if (!downloaded && downloaded.error().code != RefusalCode::Cancelled &&
      downloaded.error().code != RefusalCode::CacheBusy)
    log_channel("app")->warn("update: {}", downloaded.error().detail);  // i18n-ok: log
}

}  // namespace

std::optional<i18n::Translated> take_update_notice(UpdateNews& news, UpdateMode mode) {
  if (news.shown.load()) return std::nullopt;
  const UpdateState state = load_update_state(news.file);
  if (!state.notice.empty()) {
    news.shown.store(true);
    std::ignore = change_update_state(news.file, [](UpdateState& s) { s.notice.clear(); });
    return i18n::Translated::data(state.notice);
  }
  // The old "notify" reads as "Install automatically": said once, not changed behind the user's back.
  if (mode == UpdateMode::Auto && news.installs.load() && !state.mode_announced) {
    news.shown.store(true);
    std::ignore = change_update_state(news.file, [](UpdateState& s) { s.mode_announced = true; });
    return i18n::ui_tr(
        "Kirari now installs its updates when you close it (Settings > General > Application)");
  }
  if (!news.worth_telling(state, mode)) return std::nullopt;
  news.shown.store(true);
  return update_notice(state, news.ready_here.load());
}

std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  const std::filesystem::path paths_executable = paths.executable;
  const bool installer = paths.updates;
  auto started = start_thread(
      "updates", ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("update: {}", refused.detail);  // i18n-ok: log
      }),
      [=, &playing, &news](const std::stop_token& stop, const ThreadReport&) {
        // A launch that does not hold the instance only announces: for it, this copy updates nothing.
        const InstallPlace install = installer ? find_install_place(paths_executable) : InstallPlace{};
        news.installs.store(install.kind != InstallKind::Elsewhere);
        if (installer)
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
            // During a video, a download already begun goes on, bounded in rate; a new one and the
            // unpacking wait for the video's end (or, at the latest, the closing).
            download_once(update_file, install, [&playing] { return playing.load(); }, stop);
            const auto unprepared = [&] {
              const UpdateState current = load_update_state(update_file);
              return !current.fetched_version.empty() && current.ready_version.empty();
            };
            while (unprepared() && playing.load() && !stop.stop_requested()) {
              std::unique_lock lock(mutex);
              wake.wait_for(lock, stop, std::chrono::seconds(30), [] { return false; });
            }
            if (unprepared() && !stop.stop_requested())
              download_once(update_file, install, [&playing] { return playing.load(); }, stop);
          }
          news.ready_here.store(installs_at_close(load_update_state(update_file), install));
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

std::jthread start_trial_watch(const PlayerPaths& paths, const UpdateNews& news) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  if (!paths.updates) return {};
  const InstallPlace place = find_install_place(paths.executable);
  if (!on_trial_here(place, installed_version())) return {};
  auto started = start_thread("update-trial", ThreadReport([](const Refusal& refused) {
                                log_channel("app")->warn("update: {}", refused.detail);  // i18n-ok: log
                              }),
                              [=, &news](const std::stop_token& stop, const ThreadReport&) {
                                // Each second in which new frames were shown, not paused, counts.
                                std::mutex mutex;
                                std::condition_variable_any wake;
                                std::int64_t seen = news.frames_played.load();
                                int seconds = 0;
                                bool proved = false;
                                while (!stop.stop_requested() && seconds < kTrialPlaySeconds) {
                                  std::unique_lock lock(mutex);
                                  wake.wait_for(lock, stop, std::chrono::seconds(1), [] { return false; });
                                  const std::int64_t now_seen = news.frames_played.load();
                                  if (now_seen == seen) continue;
                                  seen = now_seen;
                                  ++seconds;
                                  if (!proved && seconds >= kTrialProofSeconds) {
                                    prove_trial_launch(place);
                                    proved = true;
                                  }
                                }
                                if (!stop.stop_requested()) end_update_trial(update_file, place);
                              });
  if (started) return std::move(*started);
  return {};
}

bool update_work_at_close(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                          bool closed_cleanly) {
  const InstallPlace place = find_install_place(paths.executable);
  if (place.kind == InstallKind::Elsewhere) return false;
  if (closed_cleanly && on_trial_here(place, installed_version())) return true;
  const auto saved = peek_settings(settings_path);
  return saved && saved->update_mode == UpdateMode::Auto &&
         installs_at_close(load_update_state(paths::update_state(paths.data)), place);
}

void install_update_at_close(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                             bool closed_cleanly, const onnx::KeyLock& held) {
  const std::filesystem::path state = paths::update_state(paths.data);
  const InstallPlace place = find_install_place(paths.executable);
  if (closed_cleanly) close_update_trial(place, held);
  const auto saved = peek_settings(settings_path);
  if (!saved || saved->update_mode != UpdateMode::Auto) return;
  const auto installed = install_at_close(state, place, held);
  if (!installed)
    log_channel("app")->warn("update not installed: {}", installed.error().detail);  // i18n-ok: log
}

UpdateThreads start_update_threads(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                   std::atomic<bool>& playing, UpdateNews& news) {
  return {.check = start_update_check(settings_path, paths, playing, news),
          .trial = start_trial_watch(paths, news)};
}

}  // namespace kirari::app::play
