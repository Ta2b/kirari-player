// The updates thread (interface in update_thread.h).
#include "app/play/system/update_thread.h"

#include <atomic>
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
#include "app/play/system/update_outcome.h"
#include "app/play/system/update_trial.h"
#include "app/play/system/updater.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

namespace {

// Downloaded only, the closing of the restart prepares it: ready all the same.
const std::string& downloaded_version(const UpdateState& state) {
  return state.ready_version.empty() ? state.fetched_version : state.ready_version;
}

}  // namespace

bool UpdateNews::worth_telling(const UpdateState& state, UpdateMode mode) const {
  if (mode == UpdateMode::Never || offered.load()) return false;
  const std::string& downloaded = downloaded_version(state);
  const std::string& told = ready_here.load() && !downloaded.empty() ? downloaded : state.latest_version;
  // A version that did not start here waits for a newer one, as on the launch screen (launch_step).
  return !told.empty() && told != state.skipped_version && told != state.refused_version &&
         !reminded_later(state, core::unix_now_s());
}

namespace {

// How often the thread looks for a download to prepare, and how often it checks for a new version.
constexpr auto kPrepareRound = std::chrono::seconds(30);
constexpr auto kCheckRound = std::chrono::minutes(30);

std::atomic<bool>& ready_announce() {
  static std::atomic<bool> pending{false};
  return pending;
}

}  // namespace

void announce_ready_here() {
  ready_announce().store(true);
}

bool take_ready_announce() {
  return ready_announce().exchange(false);
}

i18n::Translated update_notice(const UpdateState& state, bool ready_here) {
  const std::string& ready = downloaded_version(state);
  if (!ready.empty() && ready_here)
    return i18n::ui_tr_format("Kirari {} is ready: Settings > General > Application > Restart to install",
                              ready);
  return i18n::ui_tr_format("Update {} available (Settings > General > Application)", state.latest_version);
}

std::optional<i18n::Translated> take_update_notice(UpdateNews& news, UpdateMode mode) {
  if (news.shown.load()) return std::nullopt;
  const UpdateState state = load_update_state(news.file);
  if (!state.notice.empty()) {
    news.shown.store(true);
    std::ignore = change_update_state(news.file, [](UpdateState& s) { s.notice.clear(); });
    return i18n::Translated::data(shown_outcome(state.notice));
  }
  if (!news.worth_telling(state, mode)) return std::nullopt;
  news.shown.store(true);
  return update_notice(state, news.ready_here.load());
}

CheckRoundEnd end_of_check_round(UpdateMode mode, UpdateFrequency frequency, bool may_check,
                                 const UpdateState& before, const UpdateState& after, std::int64_t now_unix) {
  // An answer this round moved last_check_unix; one from the launch screen in the same second already holds
  // the round's date.
  const bool answered = after.last_check_unix != before.last_check_unix || before.last_check_unix == now_unix;
  return {.spent = frequency == UpdateFrequency::Launch && answered,
          .look_again_soon = mode == UpdateMode::Never || !may_check};
}

std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news, bool relaunched) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  const std::filesystem::path paths_executable = paths.executable;
  const bool installer = paths.updates;
  auto started = start_thread(
      "updates", ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("update: {}", refused.detail);  // i18n-ok: log
      }),
      [=, &playing, &news](const std::stop_token& stop, const ThreadReport&) {
        // A launch that does not hold the instance only announces: for it, this copy updates nothing.
        const InstallPlace install = installer ? launch_install_place(paths_executable) : InstallPlace{};
        if (installer)
          clean_install_leftovers(install, update_file.parent_path(), load_update_state(update_file));
        std::mutex mutex;
        std::condition_variable_any wake;
        bool checks = true;  // "at every launch" checks once, until the server answers
        auto next_check = std::chrono::steady_clock::now();
        for (bool first = true; !stop.stop_requested(); first = false) {
          if (!first) {
            std::unique_lock lock(mutex);
            wake.wait_for(lock, stop, kPrepareRound, [] { return false; });
            if (stop.stop_requested()) return;
          }
          // A download a video left unprepared: unpacked as soon as no video plays. Not at the first round,
          // which runs beside the opening of the launch's video, before playing is set.
          if (installer && !first && !playing.load()) {
            if (const auto prepared = prepare_downloaded(update_file, install, stop); !prepared)
              log_channel("app")->info("update: {}", prepared.error().detail);  // i18n-ok: log
          }
          if (installer && (first || !playing.load()))
            news.ready_here.store(installs_at_close(load_update_state(update_file), install));
          if (!checks || std::chrono::steady_clock::now() < next_check) continue;
          next_check = std::chrono::steady_clock::now() + kCheckRound;
          // Read again without touching play.toml's merge base, which only the player moves forward.
          const auto saved = peek_settings(settings_path);
          if (!saved) {
            // A play.toml present but unreadable (antivirus, permissions): "Never" may be written in it, the
            // round checks nothing. A missing file, on the other hand, gives the defaults.
            log_channel("app")->info("update: settings unreadable, round skipped ({})",  // i18n-ok: log
                                     saved.error().detail);
            continue;
          }
          const UpdateMode mode = saved->update_mode;
          const UpdateFrequency frequency = saved->update_frequency;
          // A restart of the player (a setting, an engine, a lost GPU) is not a launch: "at every launch" was
          // already checked by the process it replaces.
          if (relaunched && frequency == UpdateFrequency::Launch) {
            checks = false;
            continue;
          }
          const bool may_check = first || !playing.load();
          const std::int64_t now_unix = core::unix_now_s();
          const UpdateState before = load_update_state(update_file);
          // The launch's check runs here, beside the opening of the video: a few KB, so the first round does
          // not wait for the end of the video.
          check_updates_if_due(update_file, mode, frequency, may_check, now_unix, stop);
          const UpdateState state = load_update_state(update_file);
          news.ready_here.store(installs_at_close(state, install));
          if (!news.shown.load() && news.worth_telling(state, mode)) news.fresh.store(true);
          const CheckRoundEnd end = end_of_check_round(mode, frequency, may_check, before, state, now_unix);
          if (end.spent) checks = false;
          if (end.look_again_soon) next_check = std::chrono::steady_clock::now();
        }
      });
  if (started) return std::move(*started);
  log_channel("app")->warn("update: {}", started.error().detail);  // i18n-ok: log
  return {};
}

std::jthread start_trial_watch(const PlayerPaths& paths, const UpdateNews& news) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  if (!paths.updates) return {};
  const InstallPlace place = launch_install_place(paths.executable);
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

bool update_work_at_close(const PlayerPaths& paths, bool closed_cleanly) {
  const InstallPlace place = launch_install_place(paths.executable);
  if (place.kind == InstallKind::Elsewhere) return false;
  if (closed_cleanly && on_trial_here(place, installed_version())) return true;
  const UpdateState state = load_update_state(paths::update_state(paths.data));
  return state.install_asked;
}

void install_update_at_close(const PlayerPaths& paths, bool closed_cleanly, bool restarting,
                             const onnx::KeyLock& held) {
  const std::filesystem::path state = paths::update_state(paths.data);
  const InstallPlace place = launch_install_place(paths.executable);
  if (closed_cleanly) close_update_trial(place, held);
  const auto installed = install_if_asked(state, place, restarting, held);
  if (!installed)
    log_channel("app")->warn("update not installed: {}", installed.error().detail);  // i18n-ok: log
}

void update_held_back(const PlayerPaths& paths, bool restarting, const Refusal& why) {
  log_channel("app")->warn("update: install lock: {}", why.detail);  // i18n-ok: log
  install_held_back(paths::update_state(paths.data), restarting, why);
}

UpdateThreads start_update_threads(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                   std::atomic<bool>& playing, UpdateNews& news, bool relaunched) {
  return {.check = start_update_check(settings_path, paths, playing, news, relaunched),
          .trial = start_trial_watch(paths, news)};
}

}  // namespace kirari::app::play
