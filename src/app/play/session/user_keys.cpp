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

std::vector<std::string>& ignored_slot() {
  static std::vector<std::string> ignored;
  return ignored;
}

}  // namespace

void apply_user_keys(std::string_view user_toml) {
  // A faulty entry only costs itself: the other redefinitions hold.
  core::KeysRead read = core::read_keys(user_toml);
  for (const std::string& entry : read.ignored)
    log_channel("app")->warn("user.toml [keys]: entry ignored: {}", entry);
  key_slot() = read.map;
  ignored_slot() = std::move(read.ignored);
}

void load_user_keys(const std::filesystem::path& user_toml) {
  auto text = core::read_text_file_if_present(user_toml);
  if (!text) {
    log_channel("app")->warn("{}: {}; default shortcuts", core::to_utf8(user_toml.filename()),
                             text.error().detail);
    key_slot() = core::KeyMap::defaults();
    ignored_slot().clear();
    return;
  }
  apply_user_keys(text->value_or(std::string()));
}

std::vector<std::string> take_ignored_keys() {
  return std::exchange(ignored_slot(), {});
}

void note_ignored_keys(Controls& controls) {
  for (const std::string& entry : take_ignored_keys())
    controls.defer(i18n::ui_tr_format("Shortcut ignored: {}", entry));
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
