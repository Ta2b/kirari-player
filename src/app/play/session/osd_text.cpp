// The OSD text through libass; the contract is in osd_text.h.
#include "app/play/session/osd_text.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/session/subtitle_fonts.h"
#include "app/play/ui/theme_fonts.h"
#include "app/play/ui/ui_fonts.h"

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

// No-break spaces: libass drops ordinary ones at the head of a line.
constexpr std::string_view kIndent = "\u00A0\u00A0\u00A0\u00A0";
// The ordinary space lets a line too long for the window break between two fields.
constexpr std::string_view kFieldGap = "\u00A0\u00A0 ";

std::string script_line(const OsdLine& line) {
  std::string text(line.detail ? kIndent : std::string_view());
  for (std::size_t i = 0; i < line.fields.size(); ++i) {
    const OsdField& field = line.fields[i];
    if (i > 0) text += kFieldGap;
    if (!field.label.empty()) {
      const bool section = i == 0 && !line.detail;
      text += std::format("{{\\b1}}{}{}{}{}{{\\b0}} ", section ? "{\\u1}" : "", escaped(field.label),
                          section ? "{\\u0}" : "", i18n::tr(":"));
    }
    text += escaped(field.value);
  }
  return text;
}

}  // namespace

std::string plain_text(const OsdLine& line) {
  std::string text;
  for (const OsdField& field : line.fields) {
    if (!text.empty()) text += " · ";
    if (!field.label.empty()) text += std::format("{}{} ", field.label, i18n::tr(":"));
    text += field.value;
  }
  return text;
}

int osd_font_size(int height, float scale) {
  constexpr float kAtScaleOne = 18.0F;  // 15 pixels of Inter
  constexpr int kLeast = 12;
  constexpr int kMostLines = 34;  // more than all the statistics at once
  return std::max(kLeast, std::min(static_cast<int>(std::lround(kAtScaleOne * scale)), height / kMostLines));
}

std::string osd_script(std::span<const OsdLine> lines, OutputSize size, float scale) {
  const int font = osd_font_size(size.height, scale);
  // A break between two lines, even empty ones: an empty line at the head stays a line break.
  std::string text;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) text += "\\N";
    // libass gives an empty line half the height of the others.
    if (i > 0 && !lines[i].detail && !lines[i].fields.empty() && !lines[i - 1].fields.empty()) text += "\\N";
    text += script_line(lines[i]);
  }
  // A translucent dark box behind the lines, the same in every theme: on a bright scene, an outline alone
  // left the digits unreadable. libass's BorderStyle 4, one box in the shadow's colour for the whole text, as
  // for the text subtitles (subs/srt.cpp): BorderStyle 3 draws one per line, darker where two overlap. Its
  // margin, an outline nobody sees, follows the font.
  return std::format(
      "[Script Info]\nScriptType: v4.00+\nPlayResX: {}\nPlayResY: {}\nWrapStyle: 0\nScaledBorderAndShadow: "
      "yes\n\n"
      "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
      "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
      "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
      "Style: "
      "Osd,{},{},&H00FFFFFF,&H00FFFFFF,&HFF000000,&H38100C0C,0,0,0,0,100,100,0,0,4,{},0,7,{},{},{},"
      "1\n\n"
      "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
      "Dialogue: 0,0:00:00.00,9:59:59.99,Osd,,0,0,0,,{}\n",
      size.width, size.height, kUiFontFamily, font, std::max(2, font / 2), font, font, font, text);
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
  // Its bold: the one libass draws from the Regular can hardly be told from it.
  if (auto added = library->add_font("InterBold.ttf", std::as_bytes(std::span(kFontInterBold))); !added)
    return std::unexpected(std::move(added.error()));
  auto renderer =
      subs::SubtitleRenderer::create(*library, subs::RendererOptions{.default_font = bundled_cjk_font()});
  if (!renderer) return std::unexpected(std::move(renderer.error()));
  return std::unique_ptr<OsdText>(new OsdText(std::move(*library), std::move(*renderer)));
}

std::expected<const subs::SubtitleFrame*, Refusal> OsdText::render(std::span<const OsdLine> lines,
                                                                   OutputSize size, float scale) {
  if (size.width <= 0 || size.height <= 0) return nullptr;  // window minimised
  if (size != size_ || scale != scale_ || !std::ranges::equal(lines, lines_)) {
    auto track = subs::SubtitleTrack::from_ass(library_, osd_script(lines, size, scale));
    if (!track) return std::unexpected(std::move(track.error()));
    track_.emplace(std::move(*track));
    lines_.assign(lines.begin(), lines.end());
    size_ = size;
    scale_ = scale;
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
