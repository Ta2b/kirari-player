// Le texte de l'OSD par libass ; le contrat est dans osd_text.h.
#include "app/play/session/osd_text.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <format>
#include <span>
#include <utility>
#include <variant>

#include "app/play/session/subtitle_fonts.h"
#include "app/play/ui/ui_fonts.h"

namespace kirari::app::play {
namespace {

// Neutralise ce qu'ASS interprète dans un texte de dialogue : accolades (en parenthèses) et barre
// oblique inverse ; les fins de ligne, qui couperaient la ligne Dialogue, sont retirées. La barre devient
// « ∖ » (U+2216, ressemblante) : un chemin Windows garde sa forme au lieu de passer en « / » (B24-12), et
// « \n », « \N », « \h » d'un nom de dossier ne deviennent pas des sauts de ligne.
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
  // Une coupure entre deux lignes, même vides : une ligne vide en tête reste un saut de ligne.
  std::string text;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) text += "\\N";
    text += escaped(lines[i]);
  }
  // Une boîte (BorderStyle 3) marine translucide derrière chaque ligne, de la couleur du menu : sur une
  // scène claire, un contour seul laissait les chiffres illisibles. Sa marge suit la police.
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
  // Tout vit sur le thread main : un atlas relâché revient directement dans la réserve.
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
  // La police de l'interface (ui_fonts.h), jointe avant le moteur de rendu qui la lit : le compteur de FPS a
  // le même dessin partout. Par « sans-serif », fontconfig choisirait, et sous Fedora les chiffres et les
  // lettres pourraient venir de deux polices de tailles différentes.
  if (auto added = library->add_font("Inter-Regular.ttf", std::as_bytes(std::span(kUiFontTtf))); !added)
    return std::unexpected(std::move(added.error()));
  auto renderer =
      subs::SubtitleRenderer::create(*library, subs::RendererOptions{.default_font = bundled_cjk_font()});
  if (!renderer) return std::unexpected(std::move(renderer.error()));
  return std::unique_ptr<OsdText>(new OsdText(std::move(*library), std::move(*renderer)));
}

std::expected<const subs::SubtitleFrame*, Refusal> OsdText::render(std::span<const std::string> lines,
                                                                   OutputSize size) {
  if (size.width <= 0 || size.height <= 0) return nullptr;  // fenêtre réduite (P2.18)
  bool same = size == size_ && std::ranges::equal(lines, lines_);
  const std::int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
  if (!same && !osd_refresh_due(!lines_.empty(), !lines.empty(), size != size_, now_us - rendered_at_us_))
    same = true;  // le texte précédent reste affiché jusqu'au prochain rendu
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
