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
#include "app/play/system/updater.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news) {
  const std::filesystem::path update_file = paths::update_state(paths.data);
  auto started = start_thread(
      "updates", ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("mise à jour : {}", refused.detail);  // i18n-ok: log
      }),
      [=, &playing, &news](const std::stop_token& stop, const ThreadReport&) {
        std::mutex mutex;
        std::condition_variable_any wake;
        for (bool first = true; !stop.stop_requested(); first = false) {
          // Read again without touching play.toml's merge base, which only the player moves forward.
          const auto saved = peek_settings(settings_path);
          if (!saved) {
            // A play.toml present but unreadable (antivirus, permissions): "Never" may be written in it, the
            // round checks nothing. A missing file, on the other hand, gives the defaults.
            log_channel("app")->info("mise à jour : réglages illisibles, tour sauté ({})",  // i18n-ok: log
                                     saved.error().detail);
            std::unique_lock lock(mutex);
            wake.wait_for(lock, stop, std::chrono::minutes(30), [] { return false; });
            continue;
          }
          const UpdateMode mode = saved->update_mode;
          const UpdateFrequency frequency = saved->update_frequency;
          const std::int64_t now = core::unix_now_s();
          check_updates_if_due(update_file, mode, frequency, first || !playing.load(), now, stop);
          if (mode == UpdateMode::Notify && !news.shown.load() &&
              !load_update_state(update_file).latest_version.empty())
            news.fresh.store(true);
          if (frequency == UpdateFrequency::Launch) return;
          std::unique_lock lock(mutex);
          wake.wait_for(lock, stop, std::chrono::minutes(30), [] { return false; });
        }
      });
  if (started) return std::move(*started);
  log_channel("app")->warn("mise à jour : {}", started.error().detail);  // i18n-ok: log
  return {};
}

}  // namespace kirari::app::play
