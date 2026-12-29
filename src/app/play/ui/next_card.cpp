// The "Next episode" card (next_card.h).
#include "app/play/ui/next_card.h"

#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/session/chapters.h"
#include "app/play/ui/card_button.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

bool next_card_due(const ControlsView& view, const std::string& next_episode) {
  if (next_episode.empty() || view.duration_us <= 0 || view.position_us < 0) return false;
  // A clip shorter than the lead (a 15 s preview) would show the card from its first frame.
  if (view.position_us >= view.duration_us - std::min(kNextEpisodeLeadUs, view.duration_us / 4)) return true;
  // A theme that runs to the end ("Ending", "Credits") announces it. An ending followed by a scene or a
  // preview keeps "Skip ending" and the automatic skip: the card waits for the last seconds.
  const auto credits = credits_skip_target(view.chapters, view.chapter_us(), view.duration_us);
  return credits && *credits >= view.duration_us;
}

std::string next_card_clock(const ControlsView& view, bool chained, std::optional<std::int64_t> skips_in_us) {
  const std::int64_t left = remaining_us(view.position_us, view.duration_us);
  if (skips_in_us && *skips_in_us < left) {
    const std::int64_t shown = *skips_in_us + 999'999;  // the last second reads 1, not 0
    const std::string clock = format_clock(shown, shown);
    return chained ? i18n::tr_format("Starts in {}", clock)
                   : i18n::tr_format("Skips the credits in {}", clock);
  }
  if (!chained) return {};
  return i18n::tr_format("Starts in {}", format_clock(left, left));
}

namespace {

constexpr float kPad = 12.0F;
constexpr float kWidth = kNextImageWidth + 2.0F * kPad;

}  // namespace

NextCardResult draw_next_card(const NextCardView& card, const NextCardPlace& place,
                              std::vector<Input>& actions) {
  const float s = place.scale;
  const float width = kWidth * s;
  const float pad = kPad * s;
  const float inner = width - 2.0F * pad;
  const float line = ImGui::GetFontSize();
  const float button_h = line + 2.0F * ImGui::GetStyle().FramePadding.y;
  const float lines = card.clock.empty() ? 2.0F : 3.0F;
  float height = pad + lines * (line + 4.0F * s) + pad * 0.5F + button_h + pad;
  const float image_h = card.image ? inner * card.image->height / std::max(card.image->width, 1.0F) : 0.0F;
  const bool image = card.image && place.bottom - height - image_h - pad >= place.top;
  if (image) height += image_h + pad;

  ImGui::SetNextWindowPos({place.right - width, place.bottom - height});
  ImGui::SetNextWindowSize({width, height});
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, place.alpha);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, theme::look().popup_round * s);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, theme::look().frame_round * s);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0F * s, 4.0F * s});
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::with_alpha(theme::colors().window, 0.96F));
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav;
  ImGui::Begin("##next-episode", nullptr, place.inputs ? kFlags : kFlags | ImGuiWindowFlags_NoInputs);
  if (image) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddImageRounded(
        card.image->texture->GetTexRef(), at, {at.x + inner, at.y + image_h}, {0.0F, 0.0F},
        {card.image->u1, card.image->v1}, icons::white(place.alpha), 6.0F * s);
    ImGui::Dummy({inner, image_h + pad - ImGui::GetStyle().ItemSpacing.y});
  }
  ImGui::TextColored(ImVec4(1, 1, 1, 0.6F), "%s", i18n::tr("Next episode"));
  ImGui::TextUnformatted(ellipsize_title(card.title, inner).c_str());
  if (!card.clock.empty()) ImGui::TextColored(ImVec4(1, 1, 1, 0.6F), "%s", card.clock.c_str());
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
