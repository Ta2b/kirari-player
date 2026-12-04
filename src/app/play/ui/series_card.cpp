// La carte qui confirme la série d'un dossier (series_card.h).
#include "app/play/ui/series_card.h"

#include <algorithm>
#include <format>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {
namespace {

constexpr float kWidth = 340.0F;
constexpr float kPad = 12.0F;
const ImVec4 kDim(1.0F, 1.0F, 1.0F, 0.6F);

// Un bouton de la carte, comme ceux de la carte « Épisode suivant » : plein pour l'action principale.
bool card_button(const char* label, float width, bool primary) {
  const ImVec4 fill = primary ? ImVec4(0.95F, 0.95F, 0.96F, 1.0F) : theme::kRaised;
  const ImVec4 hover = inked(primary ? ImVec4(1.0F, 1.0F, 1.0F, 1.0F) : theme::kRaisedHover);
  ImGui::PushStyleColor(ImGuiCol_Button, fill);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, hover);
  ImGui::PushStyleColor(ImGuiCol_Text, primary ? ImVec4(0.05F, 0.06F, 0.08F, 1.0F) : ImVec4(1, 1, 1, 0.95F));
  const bool pressed = ImGui::Button(label, {width, 0.0F});
  ImGui::PopStyleColor(4);
  return pressed;
}

// « 2023 · 28 episodes » ; ce qui est inconnu est omis.
std::string details(const AniListSeries& series) {
  std::string text = series.year > 0 ? std::to_string(series.year) : std::string();
  if (series.episodes > 0) {
    if (!text.empty()) text += " · ";
    text += series.episodes == 1 ? std::string(i18n::tr("1 episode"))
                                 : i18n::tr_format("{} episodes", series.episodes);
  }
  return text;
}

}  // namespace

bool SeriesCard::follow(std::int64_t now_us, const std::optional<SeriesQuestion>& question, bool masked) {
  if (question != question_) {
    question_ = question;
    picked_ = 0;
    choosing_ = false;
    seen_us_ = 0;
  }
  if (last_us_ > 0 && motion_.wanted() && !hovered_) seen_us_ += now_us - last_us_;
  last_us_ = now_us;
  if (seen_us_ >= kSeriesCardUs) gone_ = true;
  motion_.follow(question_ && !question_->candidates.empty() && !gone_ && !masked, now_us);
  return motion_.wanted() || motion_.moving(now_us);
}

std::optional<SeriesAnswer> SeriesCard::draw(std::int64_t now_us, float left, float top, float scale,
                                             bool& hovered) {
  const float shown = motion_.amount(now_us);
  hovered_ = false;
  if (shown <= 0.0F || !question_ || question_->candidates.empty()) return std::nullopt;
  const float s = scale;
  const float pad = kPad * s;
  const float width = kWidth * s;
  const float inner = width - 2.0F * pad;
  picked_ = std::min(picked_, question_->candidates.size() - 1);
  const AniListSeries& series = question_->candidates[picked_];

  // Elle glisse depuis la gauche en paraissant, comme la carte de fin depuis la droite.
  ImGui::SetNextWindowPos({left - (1.0F - shown) * 24.0F * s, top});
  // La largeur fixe, la hauteur à son contenu (la liste des saisons ouverte l'allonge).
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, 10000.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, shown);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0F * s);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0F * s);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0F * s, 4.0F * s});
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::with_alpha(theme::kWindow, 0.96F));
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysAutoResize;
  ImGui::Begin("##serie-du-dossier", nullptr, motion_.wanted() ? kFlags : kFlags | ImGuiWindowFlags_NoInputs);
  ImGui::TextColored(kDim, "%s", i18n::tr("Update my lists with this series?"));
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + inner);
  ImGui::TextUnformatted(series.title.c_str());
  ImGui::PopTextWrapPos();
  if (const std::string more = details(series); !more.empty()) ImGui::TextColored(kDim, "%s", more.c_str());
  ImGui::Dummy({0.0F, pad * 0.5F - ImGui::GetStyle().ItemSpacing.y});

  std::optional<SeriesAnswer> answer;
  const bool others = question_->candidates.size() > 1;
  const float spacing = ImGui::GetStyle().ItemSpacing.x;
  const float third = (inner - 2.0F * spacing) / 3.0F;
  const float half = (inner - spacing) * 0.5F;
  if (card_button(i18n::tr("Yes"), others ? third : half, true))
    answer = SeriesAnswer{.folder = question_->folder, .chosen = series};
  panel::tip(i18n::tr("Yes"), i18n::tr("The episodes of this folder advance this series in your lists, from "
                                       "85% of each episode on."));
  if (others) {
    ImGui::SameLine();
    if (card_button(i18n::tr("Other season"), third, false)) choosing_ = !choosing_;
    panel::tip(i18n::tr("Other season"),
               i18n::tr("Shows the other seasons and specials AniList knows under this title."));
  }
  ImGui::SameLine();
  if (card_button(i18n::tr("Not this folder"), others ? third : half, false))
    answer = SeriesAnswer{.folder = question_->folder, .chosen = std::nullopt};
  panel::tip(i18n::tr("Not this folder"),
             i18n::tr("Nothing from this folder goes to your lists, and the card does not ask again. "
                      "Settings > General > Online > Change asks again."));
  if (choosing_) {
    ImGui::Dummy({0.0F, pad * 0.25F});
    // Une ligne par candidate : son titre, puis l'année et les épisodes en plus pâle ; coupé à la largeur.
    const float line = ImGui::GetFontSize();
    const float row = 2.0F * line + 6.0F * s;
    for (std::size_t i = 0; i < question_->candidates.size(); ++i) {
      const AniListSeries& one = question_->candidates[i];
      const ImVec2 at = ImGui::GetCursorScreenPos();
      if (ImGui::Selectable(std::format("##saison{}", i).c_str(), i == picked_, 0, {inner, row})) {
        picked_ = i;
        choosing_ = false;
      }
      ImDrawList* list = ImGui::GetWindowDrawList();
      const ImVec4 clip(at.x, at.y, at.x + inner - 4.0F * s, at.y + row);
      const ImVec2 text_at(at.x + 4.0F * s, at.y + 3.0F * s);
      list->AddText(nullptr, 0.0F, text_at, ImGui::GetColorU32(ImGuiCol_Text), one.title.c_str(), nullptr,
                    0.0F, &clip);
      if (const std::string more = details(one); !more.empty())
        list->AddText(nullptr, 0.0F, {text_at.x, text_at.y + line}, ImGui::GetColorU32(kDim), more.c_str(),
                      nullptr, 0.0F, &clip);
    }
  }
  hovered_ = motion_.wanted() && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
  hovered = hovered_;
  ImGui::End();
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(5);
  if (answer) gone_ = true;
  return answer;
}

}  // namespace kirari::app::play
