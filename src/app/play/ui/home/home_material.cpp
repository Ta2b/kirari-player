// Material's home page, after Material 3's expressive carousel: one large image, the next ones cut by the
// edge of the window, the older videos in a connected list.
#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

constexpr float kMargin = 24.0F;
constexpr float kRound = 28.0F;

Push filled(float height) {
  return {.height = height,
          .pad = height * 0.32F,
          .round = height * 0.30F,
          .gap = 14.0F,
          .icon = 26.0F,
          .text = 20.0F,
          .rest = theme::accent(),
          .lit = theme::mix(theme::accent(), theme::rgb(0x000000), 0.10F),
          .ink = theme::on_accent()};
}

Push tonal() {
  const theme::Palette& c = theme::colors();
  return {.height = 48.0F,
          .pad = 20.0F,
          .round = 24.0F,
          .icon = 22.0F,
          .text = 16.0F,
          .rest = c.raised,
          .lit = c.raised_hover,
          .ink = c.text};
}

// An image of the carousel. main: the first one, with its progress and its button.
void frame(Page& p, std::size_t index, const Rect& r, bool main) {
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  still(p, index, r, kRound);
  fade(p, {r.x, r.y + r.h * 0.5F, r.w, r.h * 0.5F}, 0.0F, 0.80F, kRound, ImDrawFlags_RoundCornersBottom);
  if (hit.lit()) fill(p, r, theme::rgb(0xFFFFFF, 0.08F), kRound);
  if (hit.chosen) outline(p, r, theme::accent(), kRound, 3.0F);
  if (r.w < 190.0F) return;
  constexpr ImVec4 kInk = theme::rgb(0xFFFFFF);
  const float left = r.x + 24.0F;
  const float bottom = r.bottom() - (main ? 22.0F : 26.0F);
  const Type title{.size = main ? 22.0F : 16.0F, .color = kInk};
  const float room = r.w - 48.0F - (main ? 96.0F : 0.0F);
  if (main)
    progress(p, index, {left, bottom - 4.0F, std::min(320.0F, room), 4.0F}, theme::rgb(0xFFFFFF, 0.38F),
             theme::accent(), 2.0F);
  const float text = main ? bottom - 24.0F : bottom - 2.0F;
  write(p, left, text, row.remaining, {.color = theme::rgb(0xFFFFFF, 0.92F)});
  write(p, left, text - (main ? 26.0F : 22.0F), cut(row.title, room, title), title);
  if (main) {
    const Rect button{r.right() - 96.0F, r.bottom() - 92.0F, 72.0F, 72.0F};
    fill(p, button, theme::accent(), 22.0F);
    icon(p, Icon::Play, button.x + 36.0F, button.middle(), 30.0F, theme::on_accent());
  }
  cross(p, index, r.right() - 28.0F, r.y + 28.0F, hit);
}

void line(Page& p, std::size_t index, const Rect& r, ImDrawFlags corners) {
  const theme::Palette& c = theme::colors();
  const RecentRow& row = p.videos()[index];
  const Hit hit = video(p, index, r);
  fill(p, r, hit.lit() ? c.raised_hover : c.surface, corners == ImDrawFlags_RoundCornersNone ? 4.0F : 20.0F,
       corners == ImDrawFlags_RoundCornersNone ? ImDrawFlags_RoundCornersAll : corners);
  still(p, index, {r.x + 8.0F, r.y + 8.0F, 100.0F, 56.0F}, 14.0F);
  const Type title{.size = 16.0F};
  write(p, r.x + 124.0F, r.middle() - 11.0F, cut(row.title, r.w - 190.0F, title), title);
  write(p, r.x + 124.0F, r.middle() + 12.0F, row.remaining, {.color = c.text_secondary});
  if (!hit.over) icon(p, Icon::Play, r.right() - 32.0F, r.middle(), 22.0F, c.text);
  cross(p, index, r.right() - 32.0F, r.middle(), hit, false);
}

void carousel(Page& p, float y, float tall) {
  constexpr float kGap = 8.0F;
  const float width = p.width - 2.0F * kMargin;
  const std::size_t count = std::min<std::size_t>(p.videos().size(), p.width < 720.0F ? 2 : 3);
  // Large, medium, small: what is left of the window tells that the list goes on.
  const std::array<float, 3> shares = count == 3   ? std::array{0.652F, 0.246F, 0.102F}
                                      : count == 2 ? std::array{0.70F, 0.30F, 0.0F}
                                                   : std::array{1.0F, 0.0F, 0.0F};
  const float room = width - kGap * static_cast<float>(count - 1);
  float x = kMargin;
  for (std::size_t k = 0; k < count; ++k) {
    const float each = room * shares.at(k);
    frame(p, k, {x, y, each, tall}, k == 0);
    x += each + kGap;
  }
}

}  // namespace

void material(Page& p) {
  const theme::Palette& c = theme::colors();
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, c.window);
  if (p.videos().empty()) return welcome(p, filled(56.0F), tonal());

  draw_logo(p, kMargin, 20.0F, 48.0F, 12.0F);
  write(p, kMargin + 64.0F, 44.0F, "Kirari", {.size = 28.0F});
  Push gear{.height = 48.0F, .pad = 12.0F, .round = 24.0F, .icon = 24.0F, .lit = c.raised, .ink = c.text};
  settings_button(p, p.width - kMargin - 48.0F, 20.0F, gear, {});

  const Type heading{.size = 22.0F};
  write(p, kMargin, 105.0F, i18n::tr("Continue watching"), heading);
  const std::size_t shown = std::min<std::size_t>(p.videos().size(), p.width < 720.0F ? 2 : 3);
  const std::size_t earlier = p.videos().size() - shown;
  const float under = earlier > 0 ? 60.0F + 74.0F * static_cast<float>(earlier) : 124.0F;
  const float tall = std::clamp(p.height - 132.0F - under - 28.0F, 220.0F, 560.0F);
  carousel(p, 132.0F, tall);
  float y = 132.0F + tall;
  const std::string_view open = i18n::tr("Open a video");
  const Push large = filled(92.0F);
  const float side = push_width(large, open);
  if (earlier > 0) {
    write(p, kMargin, y + 38.0F, i18n::tr("Earlier"), heading);
    y += 64.0F;
    const float top = y;
    const bool beside = p.width > 760.0F;
    const float list = p.width - 2.0F * kMargin - (beside ? side + 24.0F : 0.0F);
    for (std::size_t k = shown; k < p.videos().size(); ++k, y += 74.0F) {
      const bool first = k == shown;
      const bool last = k + 1 == p.videos().size();
      line(p, k, {kMargin, y, list, 72.0F},
           first && last ? ImDrawFlags_RoundCornersAll
           : first       ? ImDrawFlags_RoundCornersTop
           : last        ? ImDrawFlags_RoundCornersBottom
                         : ImDrawFlags_RoundCornersNone);
    }
    y = beside ? std::max(top, y - 2.0F - large.height - 26.0F) : y + 14.0F;
  } else {
    y += 20.0F;
  }
  const float x = p.width - kMargin - side;
  open_button(p, x, y, large, open);
  write_centred(p, x + side * 0.5F, y + large.height + 16.0F, i18n::tr("or drop a file on this window."),
                {.size = 12.5F, .color = c.text_secondary});
}

}  // namespace kirari::app::play::home
