// A refused settings write is reported and retried, not forgotten.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/latest_writer.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"

namespace kirari::app::play {

// Should play.toml be written now? Also picks up the write failure the writing thread reported: a notice,
// once per writer; if it is play.toml, it is set to be written again (`dirty`), after a longer pause
// (`saved_at` moves forward accordingly). A value play.toml refuses is named and left there: the rest is
// written.
inline bool settings_save_due(LatestWriter& writer, PlayerUi& ui, bool& dirty, std::int64_t& saved_at,
                              std::int64_t now_us) {
  for (const auto& failed : writer.take_failures()) {
    const bool one_value = refused_value(failed.refusal);
    if (writer.failures_said.insert(one_value ? failed.refusal.key : failed.key).second)
      ui.controls().warn(
          one_value ? i18n::ui_tr_format("This setting cannot be saved, its value is out of range: {}",
                                         failed.refusal.key)
                    : i18n::ui_tr_format("Settings cannot be saved: {}", visible_error(failed.refusal)),
          now_us);
    if (failed.key == "play.toml" && !one_value) {
      dirty = true;
      saved_at = now_us + kSettingsRetryUs - kSettingsSaveEveryUs;
    }
  }
  return dirty && now_us - saved_at >= kSettingsSaveEveryUs;
}

// The play.toml write posted to the writer, with the number of its snapshot: it does not go over a more
// recent direct write.
inline LatestWriter::Job save_job(const std::filesystem::path& path, PlaySettings saved) {
  return [path, saved = std::move(saved), ticket = settings_ticket()] {
    return save_settings(path, saved, ticket);
  };
}

// Empties the writer (bounded wait) then, if play.toml failed, one last attempt in place: after the chain
// closes, nobody picks up this setting any more. All refusals are picked up: another key's does not hide
// play.toml's.
inline void finish_settings_writes(LatestWriter& writer, const std::filesystem::path& path,
                                   const PlaySettings& saved) {
  writer.flush();
  bool failed = false;
  for (const auto& one : writer.take_failures()) failed = failed || one.key == "play.toml";
  if (!failed) return;
  if (auto again = save_settings(path, saved); !again) log_channel("app")->warn("{}", again.error().detail);
}

}  // namespace kirari::app::play
