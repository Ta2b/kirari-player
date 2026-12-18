// The OSD text through libass; the contract is in osd_text.h.
#include "app/play/session/osd_text.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <span>
#include <utility>
#include <variant>

#include "app/play/session/subtitle_fonts.h"
#include "app/play/ui/ui_fonts.h"
#include "core/clock.h"

namespace kirari::app::play {
namespace {

// Neutralises what ASS interprets in a dialogue text: braces (into parentheses) and backslash; line ends,
// which would cut the Dialogue line, are removed. The backslash becomes "∖" (U+2216, lookalike): a Windows
// path keeps its shape instead of turning into "/", and "\n", "\N", "\h" in a folder name do not become line
// breaks.
std::string escaped(std::string_view line) {
  std::string out;
  out.reserve(line.size());
  for (const char c : line) {
    if (c == '{') {
      out += '(';
    } else if (c == '}') {
      out += ')';
    } else if (c == '\\') {
      out += "\xE2\x88\x96";
    } else if (c != '\n' && c != '\r') {
      out += c;
    }
  }
  return out;
}

}  // namespace

std::string osd_script(std::span<const std::string> lines, OutputSize size) {
  const int font = std::max(12, size.height / 42);
  // A break between two lines, even empty ones: an empty line at the head stays a line break.
  std::string text;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) text += "\\N";
    text += escaped(lines[i]);
  }
  // A translucent navy box (BorderStyle 3) behind each line, the colour of the menu: on a bright scene, an
  // outline alone left the digits unreadable. Its margin follows the font.
  return std::format(
      "[Script Info]\nScriptType: v4.00+\nPlayResX: {}\nPlayResY: {}\nWrapStyle: 0\nScaledBorderAndShadow: "
      "yes\n\n"
      "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
      "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
      "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
      "Style: "
      "Osd,{},{},&H00FFFFFF,&H00FFFFFF,&H40211310,&H40211310,0,0,0,0,100,100,0,0,3,{},0,7,{},{},{},"
      "1\n\n"
      "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
      "Dialogue: 0,0:00:00.00,9:59:59.99,Osd,,0,0,0,,{}\n",
      size.width, size.height, kUiFontFamily, font, std::max(2, font / 4), font, font, font, text);
}

bool osd_refresh_due(bool had_text, bool has_text, bool size_changed, std::int64_t since_render_us) {
  if (size_changed || had_text != has_text || !had_text) return true;
  return since_render_us >= kOsdRefreshUs;
}

OsdText::OsdText(subs::AssLibrary library, subs::SubtitleRenderer renderer)
    : library_(std::move(library)), renderer_(std::move(renderer)) {
  // Everything lives on the main thread: a released atlas goes straight back into the pool.
  pool_ = std::make_unique<subs::AtlasPool>(
      [pool = &pool_](std::unique_ptr<subs::SubtitleAtlas> atlas) { (*pool)->give_back(std::move(atlas)); });
}

OsdText::~OsdText() {
  frame_ = {};
  renderer_.forget();
}

std::expected<std::unique_ptr<OsdText>, Refusal> OsdText::create() {
  auto library = subs::AssLibrary::create();
  if (!library) return std::unexpected(std::move(library.error()));
  // The interface font (ui_fonts.h), attached before the renderer that reads it: the FPS counter looks the
  // same everywhere. With "sans-serif", fontconfig would choose, and under Fedora the digits and the letters
  // could come from two fonts of different sizes.
  if (auto added = library->add_font("Inter-Regular.ttf", std::as_bytes(std::span(kUiFontTtf))); !added)
    return std::unexpected(std::move(added.error()));
  auto renderer =
      subs::SubtitleRenderer::create(*library, subs::RendererOptions{.default_font = bundled_cjk_font()});
  if (!renderer) return std::unexpected(std::move(renderer.error()));
  return std::unique_ptr<OsdText>(new OsdText(std::move(*library), std::move(*renderer)));
}

std::expected<const subs::SubtitleFrame*, Refusal> OsdText::render(std::span<const std::string> lines,
                                                                   OutputSize size) {
  if (size.width <= 0 || size.height <= 0) return nullptr;  // window minimised
  bool same = size == size_ && std::ranges::equal(lines, lines_);
  const std::int64_t now_us = host_now_us();
  if (!same && !osd_refresh_due(!lines_.empty(), !lines.empty(), size != size_, now_us - rendered_at_us_))
    same = true;  // the previous text stays displayed until the next render
  if (!same) {
    rendered_at_us_ = now_us;
    auto track = subs::SubtitleTrack::from_ass(library_, osd_script(lines, size));
    if (!track) return std::unexpected(std::move(track.error()));
    track_.emplace(std::move(*track));
    lines_.assign(lines.begin(), lines.end());
    size_ = size;
    renderer_.forget();
    frame_ = {};
    auto outcome = renderer_.render(
        *track_, subs::RenderRequest{.target = {.width = size.width, .height = size.height}}, *pool_);
    if (!outcome) return std::unexpected(std::move(outcome.error()));
    if (auto* frame = std::get_if<subs::SubtitleFrame>(&*outcome)) frame_ = std::move(*frame);
  }
  return frame_.atlas ? &frame_ : nullptr;
}

}  // namespace kirari::app::play
