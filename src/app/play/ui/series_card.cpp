// The card that confirms a folder's series (series_card.h).
#include "app/play/ui/series_card.h"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/card_button.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {
namespace {

constexpr float kWidth = 340.0F;
constexpr float kPad = 12.0F;

// "2023 · 28 episodes"; what is unknown is left out.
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
    // A question asked again after none (Settings > Online > "Change"): the card comes back.
    if (!question_ && question) gone_ = false;
    question_ = question;
    picked_ = 0;
    choosing_ = false;
    seen_us_ = 0;
  }
  // A gap between two rounds (a suspend, a window dragged) counts as one round at most, as begin_frame caps
  // DeltaTime: the card does not vanish at once after a pause of the machine.
  if (last_us_ > 0 && motion_.wanted() && !hovered_)
    seen_us_ += std::clamp<std::int64_t>(now_us - last_us_, 0, kSeriesCardStepUs);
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

  // It slides in from the left when appearing, like the end card from the right.
  ImGui::SetNextWindowPos({left - (1.0F - shown) * 24.0F * s, top});
  // Fixed width, height fitted to its content (the open season list lengthens it).
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, 10000.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, shown);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, theme::look().popup_round * s);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, theme::look().frame_round * s);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0F * s, 4.0F * s});
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::card_fill());
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysAutoResize;
  ImGui::Begin("##folder-series", nullptr, motion_.wanted() ? kFlags : kFlags | ImGuiWindowFlags_NoInputs);
  const ImVec4 quiet = theme::colors().text_secondary;
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + inner);
  ImGui::TextColored(quiet, "%s", localized_spaces(i18n::tr("Update my lists with this series?")).c_str());
  ImGui::PushFont(theme::strong_font(), 0.0F);
  ImGui::TextUnformatted(series.title.c_str());
  ImGui::PopFont();
  ImGui::PopTextWrapPos();
  if (const std::string more = details(series); !more.empty()) ImGui::TextColored(quiet, "%s", more.c_str());
  ImGui::Dummy({0.0F, pad * 0.5F - ImGui::GetStyle().ItemSpacing.y});

  std::optional<SeriesAnswer> answer;
  const bool others = question_->candidates.size() > 1;
  std::vector<float> needs{card_button_width(i18n::tr("Yes"))};
  if (others) needs.push_back(card_button_width(i18n::tr("Other season")));
  needs.push_back(card_button_width(i18n::tr("Not this folder")));
  const std::vector<CardSlot> slots = card_row(needs, inner, ImGui::GetStyle().ItemSpacing.x);
  if (card_button(i18n::tr("Yes"), slots.front().width, true))
    answer = SeriesAnswer{.folder = question_->folder, .chosen = series};
  panel::tip(i18n::tr("Yes"), i18n::tr("The episodes of this folder advance this series in your lists, each "
                                       "once watched to 85%."));
  if (others) {
    if (!slots[1].new_line) ImGui::SameLine();
    if (card_button(i18n::tr("Other season"), slots[1].width, false)) choosing_ = !choosing_;
    panel::tip(i18n::tr("Other season"),
               i18n::tr("Shows the other seasons and specials AniList knows under this title."));
  }
  if (!slots.back().new_line) ImGui::SameLine();
  if (card_button(i18n::tr("Not this folder"), slots.back().width, false))
    answer = SeriesAnswer{.folder = question_->folder, .chosen = std::nullopt};
  panel::tip(i18n::tr("Not this folder"),
             i18n::tr("Nothing from this folder goes to your lists, and the card does not ask again. "
                      "Settings > General > Online > Change asks again."));
  if (choosing_) {
    ImGui::Dummy({0.0F, pad * 0.25F});
    // One line per candidate: its title, cut in its middle (its end tells the season), then the year and the
    // episodes in a paler tone.
    const float line = ImGui::GetFontSize();
    const float row = 2.0F * line + 6.0F * s;
    const std::size_t marked = picked_;
    for (std::size_t i = 0; i < question_->candidates.size(); ++i) {
      const AniListSeries& one = question_->candidates[i];
      const ImVec2 at = ImGui::GetCursorScreenPos();
      if (ImGui::Selectable(std::format("##season{}", i).c_str(), i == marked, 0, {inner, row})) {
        picked_ = i;
        choosing_ = false;
      }
      // On the background of the chosen line, or of the one under the pointer, both in its own ink.
      const bool pointed = ImGui::IsItemHovered();
      const ImVec4 ink = pointed       ? theme::colors().on_item_hover
                         : i == marked ? theme::colors().on_chosen
                                       : theme::colors().text;
      const ImVec4 pale = pointed || i == marked ? theme::with_alpha(ink, 0.86F) : quiet;
      ImDrawList* list = ImGui::GetWindowDrawList();
      const float room = inner - 8.0F * s;
      const ImVec2 text_at(at.x + 4.0F * s, at.y + 3.0F * s);
      list->AddText(text_at, ImGui::GetColorU32(ink), ellipsize_title(one.title, room).c_str());
      if (const std::string more = details(one); !more.empty())
        list->AddText({text_at.x, text_at.y + line}, ImGui::GetColorU32(pale), ellipsize(more, room).c_str());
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
