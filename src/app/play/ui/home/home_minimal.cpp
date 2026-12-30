// Minimal's home page: the videos as a list of large titles, over the image of the one under the pointer.
#include <algorithm>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"

namespace kirari::app::play::home {
namespace {

constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);

Push action() {
  return {.height = 40.0F,
          .pad = 10.0F,
          .round = 0.0F,
          .icon = 18.0F,
          .text = 15.0F,
          .strong = true,
          .lit = theme::rgb(0xFFFFFF, 0.16F),
          .ink = kWhite};
}

}  // namespace

void minimal(Page& p) {
  const Rect whole{0.0F, 0.0F, p.width, p.height};
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, theme::rgb(0x0B0B0B));
  if (p.videos().empty()) return welcome(p, action(), action());

  // The image under the list is that of the video last pointed at.
  static std::size_t behind = 0;
  if (p.view.chosen_recent) behind = *p.view.chosen_recent;
  behind = std::min(behind, p.videos().size() - 1);
  still(p, behind, whole);
  fill(p, whole, theme::rgb(0x000000, 0.60F));
  fade(p, whole, 0.0F, 0.45F);

  const float left = std::clamp(p.width * 0.07F, 24.0F, 100.0F);
  const float size = std::clamp(p.height / 810.0F * 36.0F, 22.0F, 44.0F);
  const float step = size * 2.1F;
  float y = std::max(p.height * 0.5F - step * static_cast<float>(p.videos().size()) * 0.5F - 24.0F, 24.0F);
  const Type title{.size = size, .strong = true};
  for (std::size_t k = 0; k < p.videos().size(); ++k, y += step) {
    const RecentRow& row = p.videos()[k];
    const std::string name = cut(row.title, p.width - left - 200.0F, title);
    const float written = wide(name, title);
    const Hit hit = video(p, k, {left - 12.0F, y, written + 170.0F, step});
    if (hit.lit()) behind = k;
    const bool now = behind == k;
    write(p, left, y + step * 0.5F, name,
          {.size = size, .color = theme::rgb(0xFFFFFF, now ? 1.0F : 0.62F), .strong = true});
    if (now) {
      write(p, left + written + 16.0F, y + step * 0.5F + size * 0.17F, row.remaining, {.color = kWhite});
      progress(p, k, {left, y + step - 10.0F, written + 116.0F, 2.0F}, theme::rgb(0xFFFFFF, 0.30F), kWhite,
               0.0F);
    }
    cross(p, k, left + written + 140.0F, y + step * 0.5F + size * 0.10F, hit, false);
  }
  const float foot = std::max(p.height - 68.0F, y + 16.0F);
  float x = left - 10.0F;
  x += open_button(p, x, foot, action(), i18n::tr("Open a video")) + 12.0F;
  x += settings_button(p, x, foot, action(), i18n::tr("Settings")) + 10.0F;
  const Type hint{.color = theme::rgb(0xFFFFFF, 0.78F)};
  const char* const drop = i18n::tr("or drop a file on this window.");
  if (x + wide(drop, hint) + 24.0F <= p.width) write(p, x, foot + 20.0F, drop, hint);
}

}  // namespace kirari::app::play::home
