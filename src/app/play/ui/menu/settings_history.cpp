// Undo / redo of the settings panel (settings_history.h).
#include "app/play/ui/menu/settings_history.h"

#include <algorithm>
#include <utility>

namespace kirari::app::play {
namespace {

constexpr std::size_t kMaxUndo = 100;

// The A/V delay, whose value belongs to a device: a state may show another one than the device that plays.
bool is_delay(const SettingKey& key) {
  return key.section == "audio" && key.name == "delay_ms";
}

void take(PlaySettings& s, const ExternalChange& changed, const PlaySettings& from) {
  for (const SettingKey& key : changed.keys)
    if (is_delay(key))
      take_playing_delay(s, from);
    else
      copy_setting(key, from, s);
  if (changed.subtitle_delay) s.subtitle_delay_ms = from.subtitle_delay_ms;
  if (changed.pairs) s.stats.pairs = from.stats.pairs;
}

}  // namespace

bool ExternalChange::has(std::string_view section, std::string_view name) const {
  return std::ranges::any_of(keys,
                             [&](const SettingKey& k) { return k.section == section && k.name == name; });
}

ExternalChange external_changes(const PlaySettings& seen, const PlaySettings& running,
                                const PlaySettings& draft) {
  ExternalChange changed;
  const auto shown = [&](const SettingKey& key) {
    if (is_delay(key)) return playing_delay_ms(draft, running.audio_device) == running.audio_delay_ms;
    return !setting_differs(key, running, draft);
  };
  for (const SettingKey& key : setting_keys())
    if (setting_differs(key, seen, running) && !shown(key)) changed.keys.push_back(key);
  changed.subtitle_delay = running.subtitle_delay_ms != seen.subtitle_delay_ms &&
                           running.subtitle_delay_ms != draft.subtitle_delay_ms;
  changed.pairs = running.stats.pairs != seen.stats.pairs && running.stats.pairs != draft.stats.pairs;
  return changed;
}

void SettingsHistory::reset(const PlaySettings& settled) {
  stable_ = settled;
  undo_.clear();
  redo_.clear();
}

void SettingsHistory::settle(const PlaySettings& draft, std::string label) {
  if (draft == stable_) return;
  undo_.push_back({.state = stable_, .label = std::move(label)});
  if (undo_.size() > kMaxUndo) undo_.erase(undo_.begin());
  redo_.clear();
  stable_ = draft;
}

const std::string& SettingsHistory::undo_label() const {
  static const std::string none;
  return undo_.empty() ? none : undo_.back().label;
}

const std::string& SettingsHistory::redo_label() const {
  static const std::string none;
  return redo_.empty() ? none : redo_.back().label;
}

PlaySettings SettingsHistory::undo(const PlaySettings& draft) {
  if (undo_.empty()) return draft;
  redo_.push_back({.state = draft, .label = undo_.back().label});
  PlaySettings back = std::move(undo_.back().state);
  undo_.pop_back();
  stable_ = back;
  return back;
}

PlaySettings SettingsHistory::redo(const PlaySettings& draft) {
  if (redo_.empty()) return draft;
  undo_.push_back({.state = draft, .label = redo_.back().label});
  PlaySettings forward = std::move(redo_.back().state);
  redo_.pop_back();
  stable_ = forward;
  return forward;
}

void SettingsHistory::adopt(const ExternalChange& changed, const PlaySettings& running) {
  if (!changed.any()) return;
  take(stable_, changed, running);
  for (Step& s : undo_) take(s.state, changed, running);
  for (Step& s : redo_) take(s.state, changed, running);
}

}  // namespace kirari::app::play
