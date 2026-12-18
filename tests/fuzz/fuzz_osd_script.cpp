// OSD text (track names, titles, paths from the file being played) in an ASS script: the bytes, split into
// lines on zeros, never leave their dialogue line (no line break, no tag brace, no escaping backslash), and
// the lines stay separated by as many \N.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/osd_text.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

int kirari::fuzz::osd_script(const std::uint8_t* data, std::size_t size) {
  std::vector<std::string> lines(1);
  for (const char c : std::string_view(reinterpret_cast<const char*>(data), size)) {
    if (c == '\0') {
      lines.emplace_back();
    } else {
      lines.back() += c;
    }
  }
  const std::string script = kirari::app::play::osd_script(lines, {.width = 1920, .height = 1080});
  constexpr std::string_view kDialogue = "\nDialogue: ";
  const std::size_t at = script.find(kDialogue);
  kirari::fuzz::require(at != std::string::npos, "une ligne de dialogue");
  kirari::fuzz::require(script.find(kDialogue, at + 1) == std::string::npos, "une seule ligne de dialogue");
  kirari::fuzz::require(script.back() == '\n', "le script finit sa ligne");
  // The text: after the ninth comma of the dialogue line, up to the end.
  std::size_t text = at + kDialogue.size();
  for (int comma = 0; comma < 9; ++comma) text = script.find(',', text) + 1;
  const std::string_view body(script.data() + text, script.size() - text - 1);
  std::size_t breaks = 0;
  for (std::size_t i = 0; i < body.size(); ++i) {
    const char c = body[i];
    kirari::fuzz::require(c != '\n' && c != '\r' && c != '{' && c != '}', "rien ne sort de la ligne");
    if (c == '\\') {
      kirari::fuzz::require(i + 1 < body.size() && body[i + 1] == 'N', "seul \\N est une échappée");
      ++breaks;
    }
  }
  kirari::fuzz::require(breaks + 1 == lines.size(), "autant de \\N que de lignes moins une");
  return 0;
}
