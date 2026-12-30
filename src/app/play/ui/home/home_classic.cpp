// Classic's home page, on Kirari's navy: the logo and the name, the button to open, then the videos in a
// titled box, as the settings are. The menu stands beside it where the window is wide enough: the page then
// starts and ends level with it.
#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

constexpr float kEdge = 18.0F;  // the menu's own margin (SettingsPanel::place)
constexpr float kRow = 76.0F;

Push main_look() {
  return {.height = 42.0F,
          .pad = 26.0F,
          .round = 7.0F,
          .gap = 0.0F,
          .icon = 0.0F,
          .text = 15.0F,
          .strong = true,
          .rest = theme::accent(),
          .lit = theme::mix(theme::accent(), theme::rgb(0xFFFFFF), 0.18F),
          .ink = theme::on_accent()};
}

Push quiet_look() {
  const theme::Palette& c = theme::colors();
  Push look = main_look();
  look.pad = 18.0F;
  look.strong = false;
  look.rest = c.raised;
  look.lit = c.raised_hover;
  look.ink = c.text;
  return look;
}

// The night behind: the navy of the interface, darker towards the ground. It does not scroll.
void ground(const Page& p) {
  const ImU32 above = ImGui::GetColorU32(theme::rgb(0x0F1732));
  const ImU32 below = ImGui::GetColorU32(theme::rgb(0x060914));
  ImGui::GetBackgroundDrawList()->AddRectFilledMultiColor({0.0F, 0.0F}, {p.width * p.unit, p.height * p.unit},
                                                          above, above, below, below);
}

void row(Page& p, std::size_t index, const Rect& r) {
  const theme::Palette& c = theme::colors();
  const RecentRow& video_row = p.videos()[index];
  const Hit hit = video(p, index, r);
  if (hit.lit()) fill(p, r, c.raised_hover, 6.0F);
  if (hit.chosen) outline(p, r, theme::accent(), 6.0F, 2.0F);
  const Rect image{r.x + 8.0F, r.y + 8.0F, (r.h - 16.0F) * 16.0F / 9.0F, r.h - 16.0F};
  still(p, index, image, 5.0F);
  const float text = image.right() + 16.0F;
  const float room = r.right() - 44.0F - text;
  const Type title{.size = 14.5F, .strong = true};
  write(p, text, r.y + 21.0F, cut(video_row.title, room, title), title);
  const Type left{.size = 12.5F, .color = hit.lit() ? c.text : c.text_secondary};
  write(p, text, r.y + 41.0F, video_row.remaining, left);
  progress(p, index, {text, r.bottom() - 17.0F, room, 4.0F}, theme::with_alpha(c.text, 0.14F),
           theme::accent(), 2.0F);
  cross(p, index, r.right() - 22.0F, r.middle(), hit, false);
}

// A word to press, quiet until the pointer is on it. x: its right edge.
bool word(Page& p, const char* id, float x, float y, std::string_view text, ImVec4 rest) {
  Type type{.size = 12.5F, .color = rest};
  const float width = wide(text, type);
  ImGui::SetCursorScreenPos(p.at(x - width - 6.0F, y - 12.0F));
  const bool pressed = ImGui::InvisibleButton(id, {(width + 12.0F) * p.unit, 24.0F * p.unit});
  if (ImGui::IsItemHovered()) type.color = theme::colors().text;
  write(p, x - width, y, text, type);
  return pressed;
}

// Clearing everything is confirmed with a second click; a single video is removed without confirmation.
void clear_words(Page& p, float right, float y) {
  const theme::Palette& c = theme::colors();
  if (!p.view.confirm_forget_all) {
    if (word(p, "##clear", right, y, i18n::tr("Clear history"), c.text_secondary))
      p.view.confirm_forget_all = true;
    return;
  }
  const std::string_view keep = i18n::tr("Keep");
  if (word(p, "##keep", right, y, keep, c.text_secondary)) p.view.confirm_forget_all = false;
  const float before = right - wide(keep, {.size = 12.5F}) - 18.0F;
  if (word(p, "##clear-all", before, y, i18n::tr("Clear all positions?"), c.warn)) {
    p.view.forget_all = true;
    p.view.confirm_forget_all = false;
  }
}

// The titled box of the videos, its name on its outline. Its foot.
float list(Page& p, const Rect& place) {
  const theme::Palette& c = theme::colors();
  constexpr float kPad = 8.0F;
  const Rect box{place.x, place.y, place.w,
                 static_cast<float>(p.videos().size()) * kRow + 2.0F * kPad + 6.0F};
  fill(p, box, c.surface, 8.0F);
  outline(p, box, c.line, 8.0F);
  const Type heading{.size = 14.0F, .color = c.heading, .strong = true};
  write(p, box.x + 4.0F, box.y - 18.0F, i18n::tr("Continue watching"), heading);
  clear_words(p, box.right() - 4.0F, box.y - 18.0F);
  float y = box.y + kPad + 3.0F;
  for (std::size_t k = 0; k < p.videos().size(); ++k, y += kRow)
    row(p, k, {box.x + kPad, y, box.w - 2.0F * kPad, kRow});
  return box.bottom();
}

}  // namespace

void classic(Page& p) {
  const theme::Palette& c = theme::colors();
  ground(p);
  const Push main = main_look();
  const Push quiet = quiet_look();
  if (p.videos().empty()) return welcome(p, main, quiet);

  const float width = std::min(p.room.w - 2.0F * kEdge, 640.0F);
  const float left = p.room.x + (p.room.w - width) * 0.5F;
  const float side = 76.0F;
  constexpr float kHead = 76.0F + 24.0F + 42.0F + 52.0F;
  constexpr float kFoot = 40.0F;
  const float tall = kHead + static_cast<float>(p.videos().size()) * kRow + 22.0F + kFoot;
  // Beside the menu, level with its top; alone, in the middle.
  float y = p.settings_beside ? kEdge + 6.0F : std::max((p.height - tall) * 0.5F, kEdge);
  draw_logo(p, left, y, side, 15.0F);
  const float text = left + side + 20.0F;
  write(p, text, y + 26.0F, "Kirari Player", {.size = 27.0F, .strong = true});
  const Type tag{.color = c.text_secondary};
  write(p, text, y + 55.0F,
        cut(i18n::tr("Upscaling, interpolation and HDR for anime"), left + width - text, tag), tag);
  y += side + 24.0F;
  const std::string_view open = i18n::tr("Open a video");
  float x = left + open_button(p, left, y, main, open) + 12.0F;
  if (!p.settings_beside) x += settings_button(p, x, y, quiet, i18n::tr("Settings")) + 12.0F;
  const Type aside{.size = 13.0F, .color = c.text_secondary};
  const std::string_view drop = p.view.dialog_open ? i18n::tr("Pick the video in the open window.")
                                                   : i18n::tr("or drop a file on this window.");
  if (x + 4.0F + wide(drop, aside) <= left + width) write(p, x + 4.0F, y + main.height * 0.5F, drop, aside);
  y += main.height + 52.0F;
  y = list(p, {left, y, width, 0.0F});
  write(p, left + 4.0F, y + 24.0F, i18n::tr("↑ ↓ then Enter: resume, q: quit"),
        {.size = 12.5F, .color = c.text_disabled});
}

}  // namespace kirari::app::play::home
