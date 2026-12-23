// The key bindings of user.toml; the contract is in user_keys.h.
#include "app/play/session/user_keys.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/controls.h"
#include "core/log.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

core::KeyMap& key_slot() {
  static core::KeyMap keys = core::KeyMap::defaults();
  return keys;
}

// What the last read says on screen: a file that gave no shortcut at all, then each ignored entry.
std::vector<i18n::Translated>& notes_slot() {
  static std::vector<i18n::Translated> notes;
  return notes;
}

}  // namespace

void apply_user_keys(std::string_view user_toml) {
  const core::KeysRead read = core::read_keys(user_toml);
  key_slot() = read.map;
  notes_slot().clear();
  if (read.invalid) {
    log_channel("app")->warn("user.toml line {}: {}; default shortcuts", read.invalid->line,
                             read.invalid->reason);
    notes_slot().push_back(
        i18n::ui_tr_format("user.toml is invalid (line {}): default shortcuts", read.invalid->line));
  }
  // A faulty entry only costs itself: the other redefinitions hold.
  for (const std::string& entry : read.ignored) {
    log_channel("app")->warn("user.toml [keys]: entry ignored: {}", entry);
    notes_slot().push_back(i18n::ui_tr_format("Shortcut ignored: {}", entry));
  }
}

void load_user_keys(const std::filesystem::path& user_toml) {
  auto text = core::read_text_file_if_present(user_toml);
  if (!text) {
    log_channel("app")->warn("{}: {}; default shortcuts", core::to_utf8(user_toml.filename()),
                             text.error().detail);
    key_slot() = core::KeyMap::defaults();
    notes_slot() = {i18n::ui_tr("user.toml cannot be read: default shortcuts")};
    return;
  }
  apply_user_keys(text->value_or(std::string()));
}

void note_ignored_keys(Controls& controls) {
  for (const i18n::Translated& note : std::exchange(notes_slot(), {})) controls.defer(note);
}

const core::KeyMap& configured_keys() {
  return key_slot();
}

std::optional<std::string> key_name(core::Action action) {
  const std::optional<core::Chord>& chord = configured_keys().chord(action);
  if (!chord) return std::nullopt;
  std::string key = core::format_chord(*chord);
  return key == "Space" ? std::string(i18n::tr("Space")) : key;
}

}  // namespace kirari::app::play
