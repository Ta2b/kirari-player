// OSD text (track names, titles, paths from the file being played) in an ASS script: the bytes, split into
// lines on zeros, never leave their dialogue line (no line break, no tag brace but those of the labels, no
// escaping backslash), and the lines stay separated by as many \N. The first line is a label.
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
  std::vector<kirari::app::play::OsdLine> shown;
  for (const std::string& line : lines) shown.push_back({.fields = {{{}, line}}, .detail = true});
  shown.front().detail = false;
  shown.front().fields.front() = {.label = "x" + lines.front(), .value = lines.front()};
  const std::string script = kirari::app::play::osd_script(shown, {.width = 1920, .height = 1080}, 1.0F);
  constexpr std::string_view kDialogue = "\nDialogue: ";
  const std::size_t at = script.find(kDialogue);
  kirari::fuzz::require(at != std::string::npos, "one dialogue line");
  kirari::fuzz::require(script.find(kDialogue, at + 1) == std::string::npos, "a single dialogue line");
  kirari::fuzz::require(script.back() == '\n', "the script ends its line");
  // The text: after the ninth comma of the dialogue line, up to the end.
  std::size_t text = at + kDialogue.size();
  for (int comma = 0; comma < 9; ++comma) text = script.find(',', text) + 1;
  std::string body = script.substr(text, script.size() - text - 1);
  for (const std::string_view tag : {"{\\b1}", "{\\u1}", "{\\u0}", "{\\b0}"}) {
    const std::size_t found = body.find(tag);
    kirari::fuzz::require(found != std::string::npos, "the label in bold, underlined");
    body.erase(found, tag.size());
  }
  std::size_t breaks = 0;
  for (std::size_t i = 0; i < body.size(); ++i) {
    const char c = body[i];
    kirari::fuzz::require(c != '\n' && c != '\r' && c != '{' && c != '}', "nothing leaves the line");
    if (c == '\\') {
      kirari::fuzz::require(i + 1 < body.size() && body[i + 1] == 'N', "only \\N is an escape");
      ++breaks;
    }
  }
  kirari::fuzz::require(breaks + 1 == lines.size(), "as many \\N as lines minus one");
  return 0;
}
