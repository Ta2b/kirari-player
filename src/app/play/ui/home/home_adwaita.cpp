// Adwaita's home page, after GNOME's status pages: the logo, what the app does, one button in a pill, then
// the videos in a boxed list.
#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

void line(Page& p, std::size_t index, const Rect& r) {
  const theme::Palette& c = theme::colors();
  const RecentRow& row = p.videos()[index];
  const bool first = index == 0;
  const bool last = index + 1 == p.videos().size();
  const Hit hit = video(p, index, r);
  const ImDrawFlags corners = (first ? ImDrawFlags_RoundCornersTop : ImDrawFlags_None) |
                              (last ? ImDrawFlags_RoundCornersBottom : ImDrawFlags_None);
  fill(p, r, hit.lit() ? c.raised_hover : c.surface, 12.0F,
       corners == ImDrawFlags_None ? ImDrawFlags_RoundCornersNone : corners);
  if (!last) fill(p, {r.x, r.bottom() - 1.0F, r.w, 1.0F}, theme::rgb(0x000000, 0.36F));
  if (hit.chosen) outline(p, r, theme::accent(), first || last ? 12.0F : 0.0F, 2.0F);
  still(p, index, {r.x + 13.0F, r.y + 10.0F, 96.0F, 54.0F}, 8.0F);
  const bool roomy = r.w > 460.0F;
  const Type title{.size = 14.5F, .strong = true};
  write(p, r.x + 124.0F, r.middle() - 10.0F, cut(row.title, r.w - 170.0F - (roomy ? 140.0F : 0.0F), title),
        title);
  write(p, r.x + 124.0F, r.middle() + 11.0F, row.remaining, {.size = 12.5F, .color = c.text_secondary});
  if (roomy)
    progress(p, index, {r.right() - 164.0F, r.middle() - 3.0F, 120.0F, 6.0F}, theme::rgb(0xFFFFFF, 0.22F),
             theme::accent(), 3.0F);
  if (!hit.over) icon(p, Icon::Right, r.right() - 22.0F, r.middle(), 16.0F, c.text);
  cross(p, index, r.right() - 22.0F, r.middle(), hit, false);
}

}  // namespace

void adwaita(Page& p) {
  const theme::Palette& c = theme::colors();
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, c.window);
  const Push flat{.height = 34.0F,
                  .pad = 12.0F,
                  .round = 9.0F,
                  .text = 14.0F,
                  .strong = true,
                  .lit = theme::rgb(0xFFFFFF, 0.10F),
                  .ink = c.text};
  Push gear = flat;
  gear.pad = 9.0F;
  settings_button(p, p.width - 40.0F, 6.0F, gear, {});
  write_centred(p, p.width * 0.5F, 23.0F, "Kirari", {.strong = true});

  const float x = p.width * 0.5F;
  const bool empty = p.videos().empty();
  const float side = std::clamp(p.height * 0.14F, 64.0F, empty ? 128.0F : 113.0F);
  float y = empty ? std::max((p.height - side - 190.0F) * 0.5F, 60.0F) : 80.0F;
  draw_logo(p, x - side * 0.5F, y, side, side * 0.2F);
  y += side + 33.0F;
  write_centred(p, x, y, i18n::tr("Watch videos"), {.size = 29.0F, .strong = true});
  y += 35.0F;
  write_centred(p, x, y, i18n::tr("Drag and drop videos here"), {.size = 15.0F, .color = c.text_secondary});
  y += 32.0F;
  const Push pill{.height = 42.0F,
                  .pad = 24.0F,
                  .round = 21.0F,
                  .text = 15.0F,
                  .strong = true,
                  .rest = theme::accent_deep(),
                  .lit = theme::mix(theme::accent_deep(), theme::rgb(0xFFFFFF), 0.10F),
                  .ink = theme::rgb(0xFFFFFF)};
  const std::string_view open = i18n::tr("Open a video");
  open_button(p, x - push_width(pill, open) * 0.5F, y, pill, open);
  if (empty) return;
  const float width = std::min(660.0F, p.width - 48.0F);
  const float left = x - width * 0.5F;
  y += 88.0F;
  write(p, left, y - 20.0F, i18n::tr("Continue watching"), {.size = 14.5F, .strong = true});
  for (std::size_t k = 0; k < p.videos().size(); ++k, y += 74.0F) line(p, k, {left, y, width, 74.0F});
  p.bottom = y + 8.0F;
}

}  // namespace kirari::app::play::home
