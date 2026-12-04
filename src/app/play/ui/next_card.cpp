// La carte « Épisode suivant » (next_card.h).
#include "app/play/ui/next_card.h"

#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/session/chapters.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

bool next_card_due(const ControlsView& view, const std::string& next_episode) {
  if (next_episode.empty() || view.duration_us <= 0 || view.position_us < 0) return false;
  if (view.position_us >= view.duration_us - kNextEpisodeLeadUs) return true;
  const auto here = chapter_at(view.chapters, view.position_us);
  if (here && chapter_kind(view.chapters[*here]) == ChapterKind::Ending) return true;
  // Un générique sans titre d'ending qui va jusqu'au bout (« Credits ») annonce aussi la fin.
  const auto credits = credits_skip_target(view.chapters, view.position_us, view.duration_us);
  return credits && *credits >= view.duration_us;
}

namespace {

constexpr float kWidth = 300.0F;
constexpr float kPad = 12.0F;

// Un bouton de la carte : plein et clair pour l'action principale, sombre pour l'autre.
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

}  // namespace

NextCardResult draw_next_card(const NextCardView& card, const NextCardPlace& place,
                              std::vector<Input>& actions) {
  const float s = place.scale;
  const float width = kWidth * s;
  const float pad = kPad * s;
  const float inner = width - 2.0F * pad;
  const float image_h = card.image ? inner * card.image->height / std::max(card.image->width, 1.0F) : 0.0F;
  const float line = ImGui::GetFontSize();
  const float button_h = line + 2.0F * ImGui::GetStyle().FramePadding.y;
  const float lines = card.starts_in_us ? 3.0F : 2.0F;
  const float height =
      pad + (card.image ? image_h + pad : 0.0F) + lines * (line + 4.0F * s) + pad * 0.5F + button_h + pad;

  ImGui::SetNextWindowPos({place.right - width, place.bottom - height});
  ImGui::SetNextWindowSize({width, height});
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, place.alpha);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0F * s);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0F * s);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0F * s, 4.0F * s});
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::with_alpha(theme::kWindow, 0.96F));
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav;
  ImGui::Begin("##episode-suivant", nullptr, place.inputs ? kFlags : kFlags | ImGuiWindowFlags_NoInputs);
  if (card.image) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddImageRounded(
        card.image->texture->GetTexRef(), at, {at.x + inner, at.y + image_h}, {0.0F, 0.0F},
        {card.image->u1, card.image->v1}, icons::white(place.alpha), 6.0F * s);
    ImGui::Dummy({inner, image_h + pad - ImGui::GetStyle().ItemSpacing.y});
  }
  ImGui::TextColored(ImVec4(1, 1, 1, 0.6F), "%s", i18n::tr("Next episode"));
  ImGui::PushClipRect(ImGui::GetCursorScreenPos(),
                      {ImGui::GetCursorScreenPos().x + inner, ImGui::GetCursorScreenPos().y + line + 2.0F},
                      true);
  ImGui::TextUnformatted(card.title.c_str());
  ImGui::PopClipRect();
  if (card.starts_in_us) {
    const std::string clock = format_clock(*card.starts_in_us, *card.starts_in_us);
    ImGui::TextColored(ImVec4(1, 1, 1, 0.6F), "%s", i18n::tr_format("Starts in {}", clock).c_str());
  }
  ImGui::Dummy({0.0F, pad * 0.5F - ImGui::GetStyle().ItemSpacing.y});
  const float half = (inner - ImGui::GetStyle().ItemSpacing.x) * 0.5F;
  NextCardResult result;
  if (card_button(i18n::tr("Play now"), half, true)) actions.emplace_back(StepEpisode{.direction = 1});
  ImGui::SameLine();
  result.dismissed = card_button(i18n::tr("Watch credits"), half, false);
  result.hovered = place.inputs && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
  ImGui::End();
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(5);
  return result;
}

}  // namespace kirari::app::play
