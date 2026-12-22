// The settings that differ from the default, for the "Report a problem" report: key by key (setting_keys),
// so that a value toml++ writes over several lines (languages.presets) stays whole, after its key.
#include <format>
#include <sstream>
#include <string>
#include <string_view>

#include "app/play/player/problem_report.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_schema.h"
#include "app/play/settings/settings_schema_toml.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {
namespace {

// Settings that can name the user (a folder under their home, a device they named): the report says they
// are set, not their value.
bool private_key(const SettingKey& key) {
  return (key.section == "general" && key.name == "screenshot_folder") ||
         (key.section == "audio" && (key.name == "device" || key.name == "device_delays"));
}

// The value as play.toml writes it, on one line.
std::string one_line(const toml::node& node) {
  std::ostringstream out;
  node.visit([&out](const auto& value) { out << value; });
  std::string text;
  bool space = false;
  for (const char c : out.str()) {
    if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
      space = !text.empty();
      continue;
    }
    if (space) text += ' ';
    space = false;
    text += c;
  }
  return text;
}

}  // namespace

std::string settings_changes_text(const PlaySettings& settings) {
  const PlaySettings defaults;
  const toml::table written = settings_table(settings);
  std::string out;
  std::string_view last_section;
  for (const SettingKey& key : setting_keys()) {
    if (!setting_differs(key, defaults, settings)) continue;
    if (key.section != last_section) {
      if (!out.empty()) out += '\n';
      out += std::format("[{}]", key.section);
      last_section = key.section;
    }
    out += std::format("\n{} = ", key.name);
    const toml::node* value = written[key.section][key.name].node();
    out += private_key(key) ? "(set)" : value != nullptr ? one_line(*value) : "(default)";
  }
  return out.empty() ? "(none)" : out;
}

void note_preset_facts(const PlaySettings& settings) {
  note_report_fact("Preset", label_key(settings.preset));  // i18n-ok: report, read in English
  note_report_fact("Changed settings", "\n" + settings_changes_text(settings));  // i18n-ok: report
}

}  // namespace kirari::app::play
