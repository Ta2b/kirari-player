// Fluent's home page, after Windows 11's apps: a title, the last videos as cards, the others in a list.
#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

Push standard() {
  const theme::Palette& c = theme::colors();
  return {.gap = 8.0F, .rest = c.raised, .lit = c.raised_hover, .ink = c.text, .edge = c.line};
}

Push accented() {
  Push look = standard();
  look.rest = theme::accent();
  look.lit = theme::mix(theme::accent(), theme::rgb(0x000000), 0.12F);
  look.ink = theme::on_accent();
  look.edge = {};
  return look;
}

void card(Page& p, std::size_t index, const Rect& r) {
  const theme::Palette& c = theme::colors();
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  const float image = r.w * 9.0F / 16.0F;
  fill(p, r, hit.lit() ? c.raised_hover : c.surface, 8.0F);
  still(p, index, {r.x, r.y, r.w, image}, 8.0F, ImDrawFlags_RoundCornersTop);
  progress(p, index, {r.x, r.y + image - 3.0F, r.w, 3.0F}, theme::rgb(0x000000, 0.55F), theme::accent(),
           0.0F);
  outline(p, r, hit.chosen ? c.text : c.line, 8.0F, hit.chosen ? 2.0F : 1.0F);
  const Type title{.strong = true};
  write(p, r.x + 16.0F, r.y + image + 23.0F, cut(row.title, r.w - 32.0F, title), title);
  write(p, r.x + 16.0F, r.y + image + 42.0F, row.remaining, {.size = 12.0F, .color = c.text_secondary});
  cross(p, index, r.right() - 20.0F, r.y + 20.0F, hit);
}

void line(Page& p, std::size_t index, const Rect& r) {
  const theme::Palette& c = theme::colors();
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  fill(p, r, hit.lit() ? c.raised_hover : c.surface, 4.0F);
  outline(p, r, hit.chosen ? c.text : c.line, 4.0F, hit.chosen ? 2.0F : 1.0F);
  still(p, index, {r.x + 10.0F, r.y + 9.0F, 86.0F, 48.0F}, 4.0F);
  const Type title;
  write(p, r.x + 112.0F, r.middle() - 10.0F, cut(row.title, r.w - 176.0F, title), title);
  write(p, r.x + 112.0F, r.middle() + 10.0F, row.remaining, {.size = 12.0F, .color = c.text_secondary});
  if (!hit.over) icon(p, Icon::Right, r.right() - 24.0F, r.middle(), 14.0F, c.text_secondary);
  cross(p, index, r.right() - 24.0F, r.middle(), hit, false);
}

}  // namespace

void fluent(Page& p) {
  const theme::Palette& c = theme::colors();
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, c.window);
  if (p.videos().empty()) return welcome(p, accented(), standard());

  const float width = std::min(1120.0F, p.width - 48.0F);
  const float left = (p.width - width) * 0.5F;
  float y = std::clamp((p.height - 620.0F) * 0.42F, 24.0F, 72.0F);
  draw_logo(p, left, y, 56.0F, 12.0F);
  write(p, left + 68.0F, y + 28.0F, "Kirari", {.size = 40.0F, .strong = true});
  const std::string_view open = i18n::tr("Open a video");
  const std::string_view settings = i18n::tr("Settings");
  const float right = left + width - push_width(accented(), open);
  open_button(p, right, y + 12.0F, accented(), open);
  settings_button(p, right - 12.0F - push_width(standard(), settings), y + 12.0F, standard(), settings);

  const Type heading{.size = 20.0F, .strong = true};
  write(p, left, y + 101.0F, i18n::tr("Continue watching"), heading);
  y += 129.0F;
  constexpr float kGap = 18.0F;
  const std::size_t columns = p.width < 720.0F ? 2 : 3;
  const std::size_t cards = std::min(columns, p.videos().size());
  const float each = (width - kGap * static_cast<float>(columns - 1)) / static_cast<float>(columns);
  const float tall = each * 9.0F / 16.0F + 61.0F;
  for (std::size_t k = 0; k < cards; ++k)
    card(p, k, {left + static_cast<float>(k) * (each + kGap), y, each, tall});
  y += tall;
  if (p.videos().size() > cards) {
    write(p, left, y + 45.0F, i18n::tr("Earlier"), heading);
    y += 72.0F;
    for (std::size_t k = cards; k < p.videos().size(); ++k, y += 70.0F) line(p, k, {left, y, width, 66.0F});
    y -= 6.0F;
  }
  write(p, left, y + 30.0F, i18n::tr("You can also drop a file on this window."),
        {.color = c.text_secondary});
}

}  // namespace kirari::app::play::home
