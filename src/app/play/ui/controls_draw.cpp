// Dessin de la barre de lecture (controls_draw.h) : titre, progression et chapitres, boutons, menus des
// pistes, messages brefs, et la barre de préparation des moteurs.
#include "app/play/ui/controls_draw.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <imgui.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/user_keys.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/next_card.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"
#include "core/keys.h"

namespace kirari::app::play {
namespace {

using icons::accent;
using icons::black;
using icons::icon_audio_track;
using icons::icon_chevron;
using icons::icon_episode;
using icons::icon_fullscreen;
using icons::icon_gear;
using icons::icon_play_pause;
using icons::icon_subtitles;
using icons::icon_volume;
using icons::Pen;
using icons::white;

// --- Outils de dessin ---

// Géométrie de la barre, en pixels à l'échelle 1.
constexpr float kPad = 18.0F;
// La rangée sous la barre : boutons, icônes, volume et temps d'un même facteur ; la lecture un cran
// au-dessus, l'action principale (YouTube, Netflix, Plex font de même).
constexpr float kRow = 52.0F;
constexpr float kIcon = 25.0F;
constexpr float kPlayIcon = 30.0F;
constexpr float kVolumeWidth = 112.0F;
constexpr float kClockScale = 1.1F;  // le temps, × la police de l'interface
constexpr float kBarZone = 22.0F;
constexpr float kPanelExtra = 8.0F;
constexpr float kTitleSize = kUiFontSize * 1.1F;  // taille du titre (police de l'interface × 1,1)

// Menu d'une liste de pistes, au-dessus de son bouton. none_label : l'entrée « aucune » (ou rien).
void track_popup(const char* id, const char* heading, const std::vector<TrackEntry>& entries,
                 std::optional<int> selected, const char* none_label, float right, float bottom, float scale,
                 std::vector<Input>& actions, bool subtitles) {
  ImGui::SetNextWindowPos({right, bottom}, ImGuiCond_Always, {1.0F, 1.0F});
  ImGui::SetNextWindowSizeConstraints({260.0F * scale, 0.0F}, {720.0F * scale, 560.0F * scale});
  if (!ImGui::BeginPopup(id)) return;
  ImGui::TextDisabled("%s", heading);
  ImGui::Separator();
  if (none_label != nullptr && ImGui::Selectable(none_label, !selected))
    actions.emplace_back(SelectSubtitles{});
  for (const TrackEntry& entry : entries) {
    ImGui::PushID(entry.index);
    // B35-05 : le titre vient du fichier ; « ## » dans un Selectable cacherait la suite du texte. L'étiquette
    // est donc dessinée à part, sans interprétation.
    const ImVec2 row = ImGui::GetCursorPos();
    const bool chosen = ImGui::Selectable("##track", selected == entry.index);
    ImGui::SetCursorPos(row);
    ImGui::TextUnformatted(entry.label.c_str());
    if (chosen) {
      if (subtitles) {
        actions.emplace_back(SelectSubtitles{.track = entry.index});
      } else {
        actions.emplace_back(SelectAudio{.track = entry.index});
      }
    }
    ImGui::PopID();
  }
  ImGui::EndPopup();
}

// Bouton rond invisible : un disque clair au survol ; true au clic.
bool round_button(const Pen& pen, const char* id, ImVec2 center, float size) {
  ImGui::SetCursorScreenPos({center.x - size * 0.5F, center.y - size * 0.5F});
  const bool pressed = ImGui::InvisibleButton(id, {size, size});
  if (ImGui::IsItemHovered() || ImGui::IsItemActive())
    pen.list->AddCircleFilled(center, size * 0.44F, white(0.16F * pen.opacity));
  return pressed;
}

void tooltip(std::string_view text) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  const std::string shown = french_spaces(text);  // « : », « % » ne passent pas seuls en début de ligne
  ImGui::SetTooltip("%s", shown.c_str());
}

// La roue : sa bulle dit aussi l'étape retirée, coupée en lignes lisibles.
void gear_tooltip(std::string_view chain_note, float scale) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  ImGui::BeginTooltip();
  ImGui::TextUnformatted(i18n::tr("Settings (p)"));
  if (!chain_note.empty()) {
    const std::string note = french_spaces(chain_note);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 360.0F * scale);
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0F, 0.76F, 0.40F, 1.0F});  // kWarn du menu
    ImGui::TextUnformatted(note.c_str());
    ImGui::PopStyleColor();
    ImGui::PopTextWrapPos();
  }
  ImGui::EndTooltip();
}

// Le témoin d'une chaîne incomplète : un point ambre cerné de sombre, lisible sur une image claire.
void warn_dot(const Pen& pen, ImVec2 c) {
  const float r = 3.5F * pen.scale;
  pen.list->AddCircleFilled(c, r + 1.5F * pen.scale, IM_COL32(0, 0, 0, static_cast<int>(160 * pen.opacity)));
  pen.list->AddCircleFilled(c, r, IM_COL32(255, 194, 102, static_cast<int>(255 * pen.opacity)));
}

// La roue des réglages, avec son témoin quand la chaîne a perdu une étape.
void gear_button(const Pen& pen, std::string_view chain_note, ImVec2 c, float row, float icon,
                 std::vector<Input>& actions) {
  if (round_button(pen, "##settings", c, row)) actions.emplace_back(ToggleSettings{});
  gear_tooltip(chain_note, pen.scale);
  icon_gear(pen, c, icon);
  if (!chain_note.empty()) warn_dot(pen, {c.x + icon * 0.42F, c.y - icon * 0.42F});
}

// Bulle de texte centrée sur x, posée au-dessus de bottom, gardée entre min_x et max_x. Au
// premier plan : elle dépasse le haut de la fenêtre de la barre.
void bubble(const Pen& pen, float x, float bottom, std::string_view text, float min_x, float max_x) {
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const ImVec2 size = ImGui::CalcTextSize(text.data(), text.data() + text.size());
  const ImVec2 pad{9.0F * pen.scale, 4.0F * pen.scale};
  const float width = size.x + 2.0F * pad.x;
  const float x0 = std::clamp(x - width * 0.5F, min_x, std::max(min_x, max_x - width));
  const ImVec2 p0{x0, bottom - size.y - 2.0F * pad.y};
  list->AddRectFilled(p0, {x0 + width, bottom}, black(0.82F * pen.opacity), 6.0F * pen.scale);
  list->AddText({p0.x + pad.x, p0.y + pad.y}, white(pen.opacity), text.data(), text.data() + text.size());
}

// La vignette de l'instant survolé, au-dessus de sa bulle, gardée dans la barre.
void draw_preview(const Pen& pen, BarPreviews& previews, std::int64_t at_us, float x, float bubble_bottom,
                  ImVec2 span) {
  const std::optional<PreviewTile> tile = previews.tile(at_us);
  if (!tile || tile->texture == nullptr) return;
  const float s = pen.scale;
  constexpr float kShownWidth = 192.0F;  // comme YouTube : lisible sans cacher l'image
  const ImVec2 size{kShownWidth * s, kShownWidth * s * tile->height / std::max(tile->width, 1.0F)};
  const float bottom = bubble_bottom - ImGui::GetFontSize() - 8.0F * s - 6.0F * s;
  const float left = std::clamp(x - size.x * 0.5F, span.x, std::max(span.x, span.y - size.x));
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const float round = 6.0F * s;
  const ImVec2 p0{left, bottom - size.y};
  const ImVec2 p1{left + size.x, bottom};
  list->AddRectFilled({p0.x - 2.0F * s, p0.y - 2.0F * s}, {p1.x + 2.0F * s, p1.y + 2.0F * s},
                      black(0.82F * pen.opacity), round + 2.0F * s);
  list->AddImageRounded(tile->texture->GetTexRef(), p0, p1, {0.0F, 0.0F}, {tile->u1, tile->v1},
                        white(pen.opacity), round);
}

// text coupé par « … » pour tenir dans max_width (un caractère UTF-8 entier à la fois).
std::string ellipsize(std::string text, float max_width) {
  if (ImGui::CalcTextSize(text.c_str()).x <= max_width) return text;
  while (!text.empty()) {
    std::size_t cut = text.size() - 1;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0U) == 0x80U) --cut;  // octet de suite
    text.resize(cut);
    const std::string shown = text + "…";
    if (ImGui::CalcTextSize(shown.c_str()).x <= max_width) return shown;
  }
  return {};
}

void draw_title(const Pen& pen, std::string_view title, float width) {
  if (title.empty()) return;
  const float pad = 18.0F * pen.scale;
  const float size = ImGui::GetFontSize() * 1.1F;
  pen.list->PushClipRect({pad, 0.0F}, {width - pad, size * 3.0F});
  pen.list->AddText(ImGui::GetFont(), size, {pad, pad}, white(0.94F * pen.opacity), title.data(),
                    title.data() + title.size());
  pen.list->PopClipRect();
}

// Où s'arrête le texte de préparation : au bord droit, ou avant le bouton « Annuler et regarder » qui tient
// la fin de la même ligne (sa largeur, plus un écart).
float preparing_text_limit(float x0, float x1, bool button, float scale) {
  if (!button) return x1;
  const float taken = ImGui::CalcTextSize(i18n::tr("Cancel and watch")).x +
                      ImGui::GetStyle().FramePadding.x * 2.0F + kPad * scale;
  return std::max(x0, x1 - taken);
}

// L'infobulle du bouton lecture/pause avec la touche réellement liée dans [keys] (B24-07) ; les autres
// infobulles nomment des touches fixes (f, m, a, j, p, Page précédente/suivante).
std::string pause_tooltip(bool paused) {
  const std::optional<core::Chord>& chord = configured_keys().chord(core::Action::TogglePause);
  if (!chord) return std::string(paused ? i18n::tr("Play") : i18n::tr("Pause"));
  const std::string key = core::format_chord(*chord);
  const std::string shown = key == "Space" ? std::string(i18n::tr("Space")) : key;
  return paused ? i18n::tr_format("Play ({})", shown) : i18n::tr_format("Pause ({})", shown);
}

// C24-07 : en bas, centré, au-dessus de la barre quand elle est là : le haut porte le titre et les lignes de
// l'OSD (statistiques), qu'un message en haut à droite masquait.
void draw_toast(const Controls& controls, float width, float height, float bottom, float scale,
                std::int64_t now_us, const std::optional<ToastSlot>& slot) {
  const auto toast = controls.toast(now_us);
  if (!toast) return;
  // Typographie française des messages brefs (B43-12) : « : », « % » ne passent pas seuls en début de ligne.
  std::string text = i18n::language() == i18n::Language::French ? french_spaces(*toast) : std::string(*toast);
  const float opacity = controls.toast_opacity(now_us);
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const ImVec2 pad{16.0F * scale, 8.0F * scale};
  // Un message long revient à la ligne au lieu de sortir de la fenêtre par la gauche (A24-12) : au plus
  // 60 % de la largeur, et chaque avis différé a sa ligne. Menu ouvert, une seule ligne coupée par « … » :
  // plus haute, elle couvrirait les réglages ; le bandeau de Vidéo > Général dit la panne en entier.
  if (slot) {
    const std::size_t end = text.find('\n');
    const bool more = end != std::string::npos;
    if (more) text.resize(end);
    text = ellipsize(more ? text + "…" : text,
                     std::max(slot->right - slot->left - 2.0F * pad.x, 120.0F * scale));
  }
  const float wrap = slot ? FLT_MAX : std::max(width * 0.6F - 2.0F * pad.x, 200.0F * scale);
  ImFont* font = ImGui::GetFont();
  const float font_size = ImGui::GetFontSize();
  const ImVec2 size = font->CalcTextSizeA(font_size, FLT_MAX, wrap, text.data(), text.data() + text.size());
  // Menu ouvert : dans son pied, centré sur la ligne d'Annuler.
  const ImVec2 p0 = slot ? ImVec2{slot->left, std::min((slot->top + slot->bottom - size.y) * 0.5F - pad.y,
                                                       slot->bottom - size.y - 2.0F * pad.y)}
                         : ImVec2{(width - size.x - 2.0F * pad.x) * 0.5F,
                                  height - bottom - size.y - 2.0F * pad.y - kPad * scale};
  list->AddRectFilled(p0, {p0.x + size.x + 2.0F * pad.x, p0.y + size.y + 2.0F * pad.y},
                      black(0.72F * opacity), (font_size + 2.0F * pad.y) * 0.5F);
  list->AddText(font, font_size, {p0.x + pad.x, p0.y + pad.y}, white(opacity), text.data(),
                text.data() + text.size(), wrap);
}

// Un bouton en pilule au-dessus de la barre, à droite, comme sur les plateformes de streaming. Vrai si la
// souris le survole (la barre reste).
bool pill_button(const char* id, const std::string& label, float width, float top, float s, float opacity,
                 bool& pressed, float fill = -1.0F) {
  const ImVec2 text = ImGui::CalcTextSize(label.c_str());
  const ImVec2 size{text.x + 28.0F * s, text.y + 16.0F * s};
  ImGui::SetNextWindowPos({width - kPad * s - size.x, top - size.y - 8.0F * s});
  ImGui::SetNextWindowSize(size);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, opacity);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, size.y * 0.5F);
  ImGui::PushStyleColor(ImGuiCol_Button, theme::with_alpha(theme::kWindow, 0.9F));
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                                      ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
  ImGui::Begin(id, nullptr, kFlags);
  pressed = ImGui::Button(label.c_str(), size);
  // Le passage automatique remplit la pilule de gauche à droite, sous un voile clair qui laisse lire le
  // texte.
  if (fill > 0.0F) {
    const ImVec2 at = ImGui::GetItemRectMin();
    ImGui::GetWindowDrawList()->AddRectFilled(at, {at.x + size.x * std::min(fill, 1.0F), at.y + size.y},
                                              white(0.3F * opacity), size.y * 0.5F);
  }
  const bool hovered = ImGui::IsWindowHovered();
  ImGui::End();
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(3);
  return hovered;
}

// La couleur d'une plage de chapitre sur la barre : opening vert d'eau, ending violet, aperçu blanc.
ImU32 chapter_color(ChapterKind kind, float alpha) {
  switch (kind) {
    case ChapterKind::Opening:
      return ImGui::ColorConvertFloat4ToU32(ImVec4(0.31F, 0.82F, 0.75F, alpha));
    case ChapterKind::Ending:
      return ImGui::ColorConvertFloat4ToU32(ImVec4(0.75F, 0.55F, 1.0F, alpha));
    case ChapterKind::Preview:
      return white(0.8F * alpha);
    case ChapterKind::Other:
      break;
  }
  return white(0.0F);
}

// Au-dessus de la barre : la carte de l'épisode suivant à la fin (même barre cachée, next_card.h), sinon
// « Skip opening » dans un générique ; rien, menu ouvert. Vrai si la souris en survole une.
struct Pills {
  bool hovered = false;  // la barre reste
  bool shown = false;    // l'interface se dessine, même barre cachée
};
Pills draw_pills(Controls& controls, const ControlsView& view, const UiLook& look, ImVec2 screen, float s,
                 float opacity, std::int64_t now_us, std::vector<Input>& actions) {
  // Le menu des paramètres ouvert couvre la place des pilules : elles attendent sa fermeture.
  if (look.keep_visible) return {};
  const float top = screen.y - controls_height(s);
  bool pressed = false;
  // La carte glisse depuis la droite en paraissant, et repart de même (« Watch credits », fin du générique).
  Appear& card_motion = controls.next_card_motion();
  const bool due = !controls.next_dismissed(look.next_episode) && next_card_due(view, look.next_episode);
  card_motion.follow(due, now_us);
  if (const float card_shown = card_motion.amount(now_us); card_shown > 0.0F) {
    NextCardView card{.title = look.next_episode, .image = look.next_image};
    if (!look.next_title.empty())
      card.starts_in_us = std::max<std::int64_t>(view.duration_us - view.position_us, 0);
    const float right = screen.x - kPad * s + (1.0F - card_shown) * 24.0F * s;
    const NextCardResult result = draw_next_card(
        card, {.right = right, .bottom = top - 8.0F * s, .scale = s, .alpha = card_shown, .inputs = due},
        actions);
    if (result.dismissed) controls.dismiss_next(look.next_episode);
    return {.hovered = result.hovered, .shown = true};
  }
  // « Passer l'opening » : avec la barre, seul les premières secondes du générique (UiLook::skip_offer), ou
  // plein pendant le délai du passage automatique. Il monte de quelques points en paraissant.
  const bool counting = look.skip_countdown >= 0.0F;
  const float shown = counting ? 1.0F : std::max(opacity, look.skip_offer);
  Appear& pill = controls.skip_motion();
  pill.follow(look.skip_visible && shown > 0.0F, now_us);
  if (!look.skip_visible || shown <= 0.0F) return {};
  const float rise = pill.amount(now_us);
  const auto here = chapter_at(view.chapters, view.position_us);
  const ChapterKind kind = here ? chapter_kind(view.chapters[*here]) : ChapterKind::Other;
  const char* label = kind == ChapterKind::Opening  ? i18n::tr("Skip opening")
                      : kind == ChapterKind::Ending ? i18n::tr("Skip ending")
                                                    : i18n::tr("Skip credits");
  const bool hovered = pill_button("##passer", label, screen.x, top + (1.0F - rise) * 8.0F * s, s,
                                   shown * rise, pressed, look.skip_countdown);
  if (pressed) actions.emplace_back(SkipCredits{});
  return {.hovered = hovered, .shown = look.skip_offer > 0.0F || counting};
}

// --- Pièces de la barre ---

// Opening, ending et aperçu en couleur sur la barre, par-dessus la progression : on les voit encore une fois
// passés. Puis le début de chaque chapitre, en encoche.
void draw_chapter_marks(const Pen& pen, const ControlsView& view, ImVec2 span, float bar_y, float thick) {
  if (view.duration_us <= 0) return;
  const float s = pen.scale;
  const auto x_of = [&](std::int64_t us) {
    return span.x + static_cast<float>(fraction_of(us, view.duration_us)) * (span.y - span.x);
  };
  for (std::size_t k = 0; k < view.chapters.size(); ++k) {
    const ChapterKind kind = chapter_kind(view.chapters[k]);
    if (kind == ChapterKind::Other) continue;
    const std::int64_t end = k + 1 < view.chapters.size() ? view.chapters[k + 1].start_us : view.duration_us;
    pen.list->AddRectFilled({x_of(view.chapters[k].start_us), bar_y - thick * 0.5F},
                            {x_of(end), bar_y + thick * 0.5F}, chapter_color(kind, 0.7F * pen.opacity));
  }
  for (const ChapterMark& chapter : view.chapters) {
    if (chapter.start_us <= 0 || chapter.start_us >= view.duration_us) continue;
    const float xc = x_of(chapter.start_us);
    pen.list->AddRectFilled({xc - 1.5F * s, bar_y - thick * 0.5F - 1.0F * s},
                            {xc + 1.5F * s, bar_y + thick * 0.5F + 1.0F * s}, black(0.75F * pen.opacity));
  }
}

// ⏮ ‹ ⏯ › ⏭ : les chapitres collés à la lecture, les épisodes voisins du dossier autour d'eux. Chacun n'est
// là que s'il sert (des chapitres, un épisode avant ou après). Rend l'abscisse du bouton suivant.
float draw_transport(const Controls& controls, const ControlsView& view, const UiLook& look, const Pen& pen,
                     ImVec2 at, float icon, std::int64_t now_us, std::vector<Input>& actions) {
  const float row = kRow * pen.scale;
  float x = at.x;
  const float cy = at.y;
  const bool chaptered = !view.chapters.empty();
  const auto button = [&](const char* id, auto&& draw, std::string_view tip, Input action) {
    if (round_button(pen, id, {x, cy}, row)) actions.push_back(std::move(action));
    tooltip(tip);
    draw();
    x += row;
  };
  if (!look.previous_episode.empty())
    button(
        "##episode_back", [&] { icon_episode(pen, {x, cy}, icon, -1); },
        i18n::tr("Start of the episode, then the previous one (Shift+N)"),
        StepEpisode{.direction = -1, .restart_first = true});
  if (chaptered)
    button(
        "##chapter_back", [&] { icon_chevron(pen, {x, cy}, icon, -1); },
        i18n::tr("Previous chapter (Page Down)"), StepChapter{.direction = -1});
  button(
      "##play",
      [&] {
        icon_play_pause(pen, {x, cy}, kPlayIcon * pen.scale, controls.play_pause_shape(now_us, view.paused));
      },
      pause_tooltip(view.paused), Command{cmd::TogglePause{}});
  if (chaptered)
    button(
        "##chapter_next", [&] { icon_chevron(pen, {x, cy}, icon, 1); }, i18n::tr("Next chapter (Page Up)"),
        StepChapter{.direction = 1});
  if (!look.next_episode.empty())
    button(
        "##episode_next", [&] { icon_episode(pen, {x, cy}, icon, 1); },
        i18n::tr_format("Next episode (N): {}", look.next_episode), StepEpisode{.direction = 1});
  return x;
}

// Le temps, puis le chapitre en cours, coupé à la place qui reste. Un clic sur le temps : durée totale ou
// temps restant, comme YouTube.
void draw_clock(const ControlsView& view, const UiLook& look, const Pen& pen, ImVec2 at, float room,
                std::vector<Input>& actions) {
  const float row = kRow * pen.scale;
  const std::string total =
      look.remaining_time && view.duration_us > 0
          ? "−" +
                format_clock(std::max<std::int64_t>(view.duration_us - view.position_us, 0), view.duration_us)
          : format_clock(view.duration_us, view.duration_us);
  std::string clock = std::format("{} / {}", format_clock(view.position_us, view.duration_us), total);
  if (const auto chapter = chapter_at(view.chapters, view.position_us);
      chapter && !view.chapters[*chapter].title.empty())
    clock += " · " + view.chapters[*chapter].title;
  clock = ellipsize(std::move(clock), room / kClockScale);
  const float font_size = ImGui::GetFontSize() * kClockScale;
  const ImVec2 clock_size = ImGui::GetFont()->CalcTextSizeA(font_size, FLT_MAX, 0.0F, clock.c_str());
  if (view.duration_us > 0 && clock_size.x > 0.0F) {
    ImGui::SetCursorScreenPos({at.x, at.y - row * 0.5F});
    if (ImGui::InvisibleButton("##clock", {clock_size.x, row})) actions.emplace_back(ToggleRemainingTime{});
    tooltip(look.remaining_time ? i18n::tr("Show the total duration") : i18n::tr("Show the remaining time"));
  }
  pen.list->AddText(ImGui::GetFont(), font_size, {at.x, at.y - clock_size.y * 0.5F},
                    white(0.95F * pen.opacity), clock.c_str());
}

}  // namespace

// --- Barre de lecture ---

float controls_height(float scale) {
  return (kPad + kRow + kBarZone + kPanelExtra) * scale;
}

float title_height(float scale) {
  return (kPad * 1.5F + kTitleSize) * scale;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool draw_controls(Controls& controls, const ControlsView& view, const UiLook& look, std::int64_t now_us,
                   std::vector<Input>& actions) {
  const ImGuiIO& io = ImGui::GetIO();
  const float width = io.DisplaySize.x;
  const float height = io.DisplaySize.y;
  const float s = look.scale;
  if (look.keep_visible) controls.set_held(true);  // visible dès ce tour
  const float opacity = controls.opacity(now_us, view.paused);
  bool held = look.keep_visible;

  if (opacity > 0.0F) {
    const float pad = kPad * s;
    const float row = kRow * s;
    const float bar_zone = kBarZone * s;
    const float panel = controls_height(s);

    // Dégradés sous la barre et sous le titre : le texte reste lisible sur une image claire.
    ImDrawList* back = ImGui::GetBackgroundDrawList();
    const float shade = panel * 2.0F;
    back->AddRectFilledMultiColor({0.0F, height - shade}, {width, height}, black(0.0F), black(0.0F),
                                  black(0.74F * opacity), black(0.74F * opacity));
    back->AddRectFilledMultiColor({0.0F, 0.0F}, {width, 96.0F * s}, black(0.55F * opacity),
                                  black(0.55F * opacity), black(0.0F), black(0.0F));
    draw_title(Pen{back, s, opacity}, look.title, width);

    ImGui::SetNextWindowPos({0.0F, height - panel});
    ImGui::SetNextWindowSize({width, panel});
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, opacity);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    constexpr ImGuiWindowFlags kPanel =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::Begin("##controls", nullptr, kPanel);
    ImGui::PopStyleVar();  // marges : seulement la fenêtre de la barre, pas ses menus
    const Pen pen{ImGui::GetWindowDrawList(), s, opacity};

    // Barre de progression : fine, plus épaisse au survol, bulle du temps sous la souris.
    const float x0 = pad;
    const float x1 = width - pad;
    const float bar_y = height - pad - row - bar_zone * 0.5F;
    ImGui::SetCursorScreenPos({x0, bar_y - bar_zone * 0.5F});
    ImGui::InvisibleButton("##seek", {x1 - x0, bar_zone});
    const bool bar_hovered = ImGui::IsItemHovered();
    const bool bar_active = ImGui::IsItemActive();
    const double pointer = std::clamp(static_cast<double>((io.MousePos.x - x0) / (x1 - x0)), 0.0, 1.0);
    const bool seekable = view.duration_us > 0;
    if (seekable) {
      if (ImGui::IsItemActivated()) {
        controls.press(pointer);
      } else if (bar_active && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0F * s)) {
        if (auto seek = controls.drag_to(pointer, view.duration_us, now_us))
          actions.emplace_back(Command{*seek});
      }
      if (ImGui::IsItemDeactivated() && controls.dragging())
        actions.emplace_back(Command{controls.release(pointer, view.duration_us)});
    }
    const double played = controls.drag_fraction().value_or(fraction_of(view.position_us, view.duration_us));
    const bool lit = (bar_hovered || bar_active) && seekable;
    const float thick = (lit ? 6.0F : 3.5F) * s;
    const float xp = x0 + static_cast<float>(played) * (x1 - x0);
    pen.list->AddRectFilled({x0, bar_y - thick * 0.5F}, {x1, bar_y + thick * 0.5F}, white(0.28F * opacity),
                            thick * 0.5F);
    if (lit) {
      const float xh = x0 + static_cast<float>(pointer) * (x1 - x0);
      if (xh > xp)
        pen.list->AddRectFilled({xp, bar_y - thick * 0.5F}, {xh, bar_y + thick * 0.5F}, white(0.3F * opacity),
                                thick * 0.5F);
    }
    pen.list->AddRectFilled({x0, bar_y - thick * 0.5F}, {std::max(xp, x0 + thick), bar_y + thick * 0.5F},
                            accent(opacity), thick * 0.5F);
    draw_chapter_marks(pen, view, {x0, x1}, bar_y, thick);
    if (lit) {
      pen.list->AddCircleFilled({xp, bar_y}, 7.5F * s, accent(opacity));
      const double shown = controls.dragging() ? played : pointer;
      const std::int64_t shown_us = time_at(shown, view.duration_us);
      std::string text = format_clock(shown_us, view.duration_us);
      if (const auto chapter = chapter_at(view.chapters, shown_us);
          chapter && !view.chapters[*chapter].title.empty())
        text += " · " + view.chapters[*chapter].title;
      const float xs = x0 + static_cast<float>(shown) * (x1 - x0);
      bubble(pen, xs, bar_y - 12.0F * s, text, x0, x1);
      if (look.previews != nullptr)
        draw_preview(pen, *look.previews, shown_us, xs, bar_y - 12.0F * s, {x0, x1});
    }

    // Rangée de boutons : lecture, volume, temps à gauche ; réglages et plein écran à droite.
    const float cy = height - pad - row * 0.5F;
    const float icon = kIcon * s;
    float x = pad + row * 0.5F;
    x = draw_transport(controls, view, look, pen, {x, cy}, icon, now_us, actions);
    if (round_button(pen, "##mute", {x, cy}, row)) actions.emplace_back(ToggleMute{});
    tooltip(controls.muted() ? i18n::tr("Unmute (m)") : i18n::tr("Mute (m)"));
    icon_volume(pen, {x, cy}, icon, controls.volume(), controls.muted());

    const float vx0 = x + row * 0.5F + 2.0F * s;
    const float vw = kVolumeWidth * s;
    ImGui::SetCursorScreenPos({vx0, cy - row * 0.5F});
    ImGui::InvisibleButton("##volume", {vw, row});
    if (ImGui::IsItemActive()) {
      const float wanted = std::clamp((io.MousePos.x - vx0) / vw, 0.0F, 1.0F) * kMaxVolume;
      if (std::abs(wanted - controls.volume()) > 0.004F || controls.muted())
        actions.emplace_back(Command{controls.set_volume(wanted)});
    }
    const bool volume_lit = ImGui::IsItemHovered() || ImGui::IsItemActive();
    const float level = controls.muted() ? 0.0F : controls.volume() / kMaxVolume;
    const float track = (volume_lit ? 4.0F : 3.0F) * s;
    pen.list->AddRectFilled({vx0, cy - track * 0.5F}, {vx0 + vw, cy + track * 0.5F}, white(0.3F * opacity),
                            track * 0.5F);
    pen.list->AddRectFilled({vx0, cy - track * 0.5F}, {vx0 + vw * level, cy + track * 0.5F}, white(opacity),
                            track * 0.5F);
    const float unity = vx0 + vw / kMaxVolume;  // repère des 100 %
    pen.list->AddLine({unity, cy - 5.0F * s}, {unity, cy + 5.0F * s}, white(0.45F * opacity), 1.0F * s);
    pen.list->AddCircleFilled({vx0 + vw * level, cy}, (volume_lit ? 7.0F : 5.5F) * s, white(opacity));
    if (volume_lit) {
      const std::string percent = controls.muted()
                                      ? std::string(i18n::tr("Muted"))
                                      : std::format("{} %", std::lround(controls.volume() * 100.0F));
      bubble(pen, vx0 + vw * level, cy - 12.0F * s, percent, x0, x1);
    }

    // Le temps et le chapitre s'arrêtent avant les boutons de droite : un titre de chapitre long est coupé.
    int right_buttons = 2;
    if (!look.tracks.audio.empty()) ++right_buttons;
    if (!look.tracks.subtitles.empty()) ++right_buttons;
    const float clock_x = vx0 + vw + 18.0F * s;
    const float clock_room = width - pad - row * static_cast<float>(right_buttons) - 8.0F * s - clock_x;
    draw_clock(view, look, pen, {clock_x, cy}, std::max(clock_room, 0.0F), actions);

    float rx = width - pad - row * 0.5F;
    if (round_button(pen, "##fullscreen", {rx, cy}, row)) actions.emplace_back(ToggleFullscreen{});
    tooltip(view.fullscreen ? i18n::tr("Exit fullscreen (f, Esc)") : i18n::tr("Fullscreen (f)"));
    icon_fullscreen(pen, {rx, cy}, icon, view.fullscreen);
    rx -= row;
    gear_button(pen, view.chain_note, {rx, cy}, row, icon, actions);
    const TrackMenu& tracks = look.tracks;
    if (!tracks.audio.empty()) {
      rx -= row;
      if (round_button(pen, "##audio", {rx, cy}, row)) ImGui::OpenPopup("##audio_menu");
      tooltip(i18n::tr("Audio track (a)"));
      icon_audio_track(pen, {rx, cy}, icon);
      track_popup("##audio_menu", i18n::tr("Audio"), tracks.audio, tracks.audio_selected, nullptr,
                  rx + row * 0.5F, height - panel - 4.0F * s, s, actions, false);
    }
    if (!tracks.subtitles.empty()) {
      rx -= row;
      if (round_button(pen, "##subtitles", {rx, cy}, row)) ImGui::OpenPopup("##subtitles_menu");
      tooltip(i18n::tr("Subtitles (j)"));
      icon_subtitles(pen, {rx, cy}, icon, tracks.subtitle_selected.has_value());
      track_popup("##subtitles_menu", i18n::tr("Subtitles"), tracks.subtitles, tracks.subtitle_selected,
                  i18n::tr("None"), rx + row * 0.5F, height - panel - 4.0F * s, s, actions, true);
    }
    held = look.keep_visible || ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) ||
           bar_active || controls.dragging() || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
    ImGui::End();
    ImGui::PopStyleVar();
  }
  const Pills pills = draw_pills(controls, view, look, {width, height}, s, opacity, now_us, actions);
  held |= pills.hovered;
  controls.set_held(held);
  draw_toast(controls, width, height, opacity > 0.0F ? controls_height(s) : 0.0F, s, now_us, view.toast_slot);
  return std::max({opacity, static_cast<float>(pills.shown), controls.toast_opacity(now_us)}) > 0.0F;
}

// --- Préparation des moteurs ---

void draw_preparation(const PrepareView& view, const UiLook& look, std::int64_t now_us) {
  const ImGuiIO& io = ImGui::GetIO();
  const float width = io.DisplaySize.x;
  const float height = io.DisplaySize.y;
  const float s = look.scale;
  ImDrawList* list = ImGui::GetBackgroundDrawList();
  const float panel = controls_height(s);
  list->AddRectFilledMultiColor({0.0F, height - panel * 2.0F}, {width, height}, black(0.0F), black(0.0F),
                                black(0.6F), black(0.6F));
  draw_title(Pen{list, s, 1.0F}, look.title, width);

  // La barre à la place de la barre de progression.
  const float pad = kPad * s;
  const float x0 = pad;
  const float x1 = width - pad;
  const float bar_y = height - pad - kRow * s - kBarZone * s * 0.5F;
  const float thick = 3.5F * s;
  list->AddRectFilled({x0, bar_y - thick * 0.5F}, {x1, bar_y + thick * 0.5F}, white(0.22F), thick * 0.5F);
  std::string text = view.label.str();
  if (view.fraction) {
    const float f = std::clamp(*view.fraction, 0.0F, 1.0F);
    list->AddRectFilled({x0, bar_y - thick * 0.5F},
                        {std::max(x0 + thick, x0 + f * (x1 - x0)), bar_y + thick * 0.5F}, accent(1.0F),
                        thick * 0.5F);
    text += std::format(" · {} %", static_cast<int>(std::floor(f * 100.0F)));
  } else {
    // Durée inconnue : un segment qui parcourt la barre.
    const float span = (x1 - x0) * 0.18F;
    const float t = static_cast<float>(now_us % 1'600'000) / 1'600'000.0F;
    const float start = x0 + t * (x1 - x0 + span) - span;
    list->AddRectFilled({std::max(start, x0), bar_y - thick * 0.5F},
                        {std::min(start + span, x1), bar_y + thick * 0.5F}, accent(1.0F), thick * 0.5F);
  }
  const float cy = height - pad - kRow * s * 0.5F;
  const ImVec2 size = ImGui::CalcTextSize(text.c_str());
  // A24-11 : le texte s'arrête avant « Annuler et regarder » et au bord de la fenêtre, au lieu de passer
  // sous le bouton ou de sortir à 1 280 px.
  list->PushClipRect({x0, 0.0F}, {preparing_text_limit(x0, x1, view.watch_now != nullptr, s), height});
  list->AddText({x0, cy - size.y * 0.5F}, white(0.95F), text.c_str());
  list->PopClipRect();
  const float line = ImGui::GetTextLineHeightWithSpacing();
  // Les étapes déjà prêtes, juste au-dessus de la barre ; les détails (Tab) montent d'autant.
  float above = bar_y - 14.0F * s;
  if (!view.steps.empty()) {
    above -= line;
    list->PushClipRect({x0, 0.0F}, {x1, height});
    list->AddText({x0, above}, white(0.7F), view.steps.c_str());
    list->PopClipRect();
  }
  if (view.show_details && !view.details.empty()) {
    float y = above - line * static_cast<float>(view.details.size());
    list->PushClipRect({x0, 0.0F}, {x1, height});
    for (const std::string& detail : view.details) {
      list->AddText({x0, y}, white(0.7F), detail.c_str());
      y += line;
    }
    list->PopClipRect();
  }
  // P3.10 : « Annuler et regarder » à droite de la ligne du texte : la vidéo part sans ce moteur.
  if (view.watch_now != nullptr) {
    const char* label = i18n::tr("Cancel and watch");
    const ImVec2 button = ImGui::CalcTextSize(label);
    const ImVec2 frame{button.x + (ImGui::GetStyle().FramePadding.x * 2.0F),
                       button.y + (ImGui::GetStyle().FramePadding.y * 2.0F)};
    ImGui::SetNextWindowPos({x1 - frame.x, cy - (frame.y * 0.5F)});
    ImGui::SetNextWindowBgAlpha(0.0F);
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##regarder", nullptr, kFlags) && ImGui::Button(label)) *view.watch_now = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
  // « Paramètres » en haut à droite : changer de moteur, de modèle ou de résolution sans attendre la fin.
  if (view.open_settings != nullptr) {
    ImGui::SetNextWindowPos({x1, pad}, ImGuiCond_Always, {1.0F, 0.0F});
    ImGui::SetNextWindowBgAlpha(0.0F);
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##parametres", nullptr, kFlags) && ImGui::Button(i18n::tr("Settings (p)")))
      *view.open_settings = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
}

}  // namespace kirari::app::play
