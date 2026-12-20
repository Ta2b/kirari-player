// The settings that differ from the default, for the "Report a problem" report.
#include <set>
#include <string>
#include <string_view>

#include "app/play/player/problem_report.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {
namespace {

// The lines of a TOML text, cut at each line end.
template <class Visit>
void for_each_line(std::string_view text, Visit&& visit) {
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    visit(text.substr(0, end));
    if (end == std::string_view::npos) break;
    text.remove_prefix(end + 1);
  }
}

// Settings that can name the user (a folder under their home, a device they named): the report says they
// are set, not their value.
bool private_line(std::string_view section, std::string_view line) {
  if (section.starts_with("[audio.device_delays")) return true;
  const std::string_view key = line.substr(0, line.find_first_of(" ="));
  return (section == "[general]" && key == "screenshot_folder") ||
         (section == "[audio]" && (key == "device" || key == "device_delays"));
}

}  // namespace

std::string settings_changes_text(const PlaySettings& settings) {
  // "section\0key = value" of the default setting: a line that does not appear there has been changed.
  std::set<std::string> defaults;
  std::string section;
  for_each_line(format_settings(PlaySettings{}), [&](std::string_view line) {
    if (line.starts_with("[")) {
      section = std::string(line);
    } else if (!line.empty() && !line.starts_with("#")) {
      defaults.insert(section + '\0' + std::string(line));
    }
  });
  std::string out;
  std::string last_section;
  section.clear();
  for_each_line(format_settings(settings), [&](std::string_view line) {
    if (line.starts_with("[")) {
      section = std::string(line);
      return;
    }
    if (line.empty() || line.starts_with("#") || defaults.contains(section + '\0' + std::string(line)))
      return;
    if (section != last_section) {
      if (!out.empty()) out += '\n';
      out += section.empty() ? "[]" : section;
      last_section = section;
    }
    out += '\n';
    if (private_line(section, line)) {
      // The key itself is a device name in [audio.device_delays].
      const std::size_t equals = line.find('=');
      out += equals == std::string_view::npos || section.starts_with("[audio.device_delays")
                 ? "(set)"
                 : std::string(line.substr(0, equals + 1)) + " (set)";
    } else {
      out += line;
    }
  });
  return out.empty() ? "(none)" : out;
}

void note_preset_facts(const PlaySettings& settings) {
  note_report_fact("Preset", label(settings.preset));                            // i18n-ok: report
  note_report_fact("Changed settings", "\n" + settings_changes_text(settings));  // i18n-ok: report
}

}  // namespace kirari::app::play
