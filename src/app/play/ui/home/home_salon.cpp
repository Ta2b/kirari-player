// The living room's home page, after Netflix's since its 2025 redesign: the video last watched on a large
// rounded card, the others in a tight row under it, how far they were watched as a line at their foot.
#include <algorithm>
#include <format>
#include <string>

#include <SDL3/SDL_time.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/home/home_page.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/series_heading.h"

namespace kirari::app::play::home {
namespace {

constexpr ImVec4 kGround = theme::rgb(0x000000);
constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);

Push pill(bool main) {
  return {.height = 48.0F,
          .pad = 24.0F,
          .round = 24.0F,
          .gap = 10.0F,
          .icon = 24.0F,
          .text = 17.0F,
          .strong = true,
          .rest = main ? kWhite : theme::rgb(0x808080, 0.42F),
          .lit = main ? theme::rgb(0xD9D9D9) : theme::rgb(0xA0A0A0, 0.52F),
          .ink = main ? kGround : kWhite};
}

// Those of the header, bare until the pointer comes.
Push link() {
  Push look = pill(false);
  look.height = 42.0F;
  look.pad = 16.0F;
  look.round = 21.0F;
  look.text = 16.0F;
  look.icon = 22.0F;
  look.rest = {};
  look.lit = theme::rgb(0xFFFFFF, 0.18F);
  return look;
}

std::string wall_clock() {
  SDL_Time now = 0;
  SDL_DateTime date{};
  if (!SDL_GetCurrentTime(&now) || !SDL_TimeToDateTime(now, &date, true)) return {};
  return std::format("{:02}:{:02}", date.hour, date.minute);
}

// The image over the whole card, darkened on its left and at its foot for what is written there.
void hero(Page& p, std::size_t index, const Rect& r) {
  constexpr float kRound = 16.0F;
  still(p, index, r, kRound);
  const ImVec2 min = p.at(r.x, r.y);
  const ImVec2 max = p.at(r.right(), r.bottom());
  // A mesh of two colours has square corners: it starts where those of the image end.
  const float in = kRound * p.unit;
  const ImU32 dark = ImGui::GetColorU32(theme::rgb(0x000000, 0.72F));
  const ImU32 clear = ImGui::GetColorU32(theme::rgb(0x000000, 0.0F));
  const float melt = min.x + (max.x - min.x) * 0.62F;
  p.list->AddRectFilled(min, {min.x + in, max.y}, dark, in, ImDrawFlags_RoundCornersLeft);
  p.list->AddRectFilledMultiColor({min.x + in, min.y}, {melt, max.y}, dark, clear, clear, dark);
  outline(p, r, theme::rgb(0xFFFFFF, 0.20F), kRound);
}

void card(Page& p, std::size_t index, const Rect& r, bool now) {
  const RecentRow& row = p.videos()[index];
  still(p, index, r, 8.0F);
  // Flush with the foot of the image, whose corners it takes.
  if (const float share = std::clamp(row.progress, 0.0F, 1.0F); share > 0.0F) {
    p.list->PushClipRect(p.at(r.x, r.bottom() - 5.0F), p.at(r.right(), r.bottom()), true);
    fill(p, r, theme::rgb(0x4D4D4D), 8.0F, ImDrawFlags_RoundCornersBottom);
    fill(p, {r.x, r.y, r.w * share, r.h}, theme::accent(), 8.0F,
         r.w * (1.0F - share) < 8.0F ? ImDrawFlags_RoundCornersBottom : ImDrawFlags_RoundCornersBottomLeft);
    p.list->PopClipRect();
  }
  if (now) outline(p, {r.x - 4.0F, r.y - 4.0F, r.w + 8.0F, r.h + 8.0F}, kWhite, 12.0F, 3.0F);
  const Type title{.size = 15.5F, .color = theme::rgb(0xFFFFFF, now ? 1.0F : 0.80F), .strong = true};
  write(p, r.x + 2.0F, r.bottom() + 21.0F, cut(row.title, r.w - 4.0F, title), title);
  write(p, r.x + 2.0F, r.bottom() + 41.0F, row.remaining,
        {.size = 14.0F, .color = theme::rgb(0xFFFFFF, now ? 0.80F : 0.62F)});
}

void header(Page& p, float margin) {
  constexpr float kMiddle = 40.0F;
  draw_logo(p, margin, kMiddle - 19.0F, 38.0F, 9.0F);
  write(p, margin + 50.0F, kMiddle, "Kirari", {.size = 23.0F, .color = kWhite, .strong = true});
  float x = p.width - margin;
  if (const std::string now = wall_clock(); !now.empty() && p.width > 760.0F) {
    const Type type{.size = 17.0F, .color = kWhite, .strong = true};
    x -= wide(now, type);
    write(p, x, kMiddle, now, type);
    x -= 10.0F;
  }
  const bool names = p.width > 900.0F;
  const std::string_view settings = names ? i18n::tr("Settings") : "";
  const std::string_view open = names ? i18n::tr("Open a video") : "";
  x -= push_width(link(), settings);
  settings_button(p, x, kMiddle - 21.0F, link(), settings);
  x -= push_width(link(), open) + 4.0F;
  open_button(p, x, kMiddle - 21.0F, link(), open);
}

}  // namespace

void salon(Page& p) {
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, kGround);
  if (p.videos().empty()) return welcome(p, pill(true), pill(false));
  const float margin = overlay::salon_margin(p.width);

  static std::size_t on_screen = 0;  // the video last pointed at in the row
  if (p.view.chosen_recent) on_screen = *p.view.chosen_recent;
  on_screen = std::min(on_screen, p.videos().size() - 1);
  header(p, margin);

  // The row stands on the foot of the window; what is above it is the video's.
  constexpr float kGap = 10.0F;
  constexpr float kTop = 80.0F;
  const float each = std::clamp((p.width - 2.0F * margin - 4.0F * kGap) / 5.0F, 150.0F, 256.0F);
  const float image = each * 9.0F / 16.0F;
  const float row = std::max(p.height - image - 72.0F, 400.0F);
  const std::size_t shown =
      std::min(p.videos().size(), static_cast<std::size_t>((p.width - 2.0F * margin + kGap) / (each + kGap)));

  const RecentRow& video_now = p.videos()[on_screen];
  const SeriesHeading heading = series_heading(video_now.title);
  const Rect large{margin, kTop, p.width - 2.0F * margin, row - 60.0F - kTop};
  hero(p, on_screen, large);
  const float in = std::clamp(p.width * 0.03F, 20.0F, 48.0F);
  const float left = large.x + in;
  // From the foot of the card up.
  float y = large.bottom() - in * 0.8F - 48.0F;
  if (push(p, "##resume_now", left, y, pill(true), Icon::Play, i18n::tr("Resume")))
    p.view.open_recent = on_screen;
  const float after = left + push_width(pill(true), i18n::tr("Resume")) + 12.0F;
  if (push(p, "##start_over", after, y, pill(false), Icon::Undo, i18n::tr("Start over"))) {
    p.view.open_recent = on_screen;
    p.view.from_start = true;
  }
  const std::string under =
      heading.episode.empty() ? video_now.remaining : heading.episode + " \u2022 " + video_now.remaining;
  y -= 32.0F;
  write(p, left, y, under, {.size = 18.0F, .color = theme::rgb(0xF2F2F2), .strong = true});
  Type title{.size = std::clamp(p.height / 810.0F * 66.0F, 36.0F, 90.0F), .color = kWhite, .strong = true};
  // A long name takes the width of the card, then smaller letters, before it loses any.
  const float room = large.w - 2.0F * in;
  title.size *= std::clamp(room / std::max(wide(heading.series, title), 1.0F), 0.55F, 1.0F);
  y -= title.size * 0.5F + 22.0F;
  write(p, left - 3.0F, y, cut(heading.series, room, title), title);

  write(p, margin, row - 26.0F, i18n::tr("Continue watching"),
        {.size = 20.0F, .color = kWhite, .strong = true});
  float x = margin;
  for (std::size_t k = 0; k < shown; ++k, x += each + kGap) {
    const Rect r{x, row, each, image};
    const Hit hit = video(p, k, {r.x, r.y, r.w, r.h + 52.0F});
    if (hit.lit()) on_screen = k;
    card(p, k, r, on_screen == k);
    cross(p, k, r.right() - 20.0F, r.y + 20.0F, hit);
  }
}

}  // namespace kirari::app::play::home
