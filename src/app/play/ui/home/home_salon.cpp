// The living room's home page, after the streaming services on a television: the video last watched takes the
// screen, the others in a row under it.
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

constexpr ImVec4 kGround = theme::rgb(0x0B0C10);
constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);

Push pill(bool main) {
  return {.height = 56.0F,
          .pad = 28.0F,
          .round = 28.0F,
          .gap = 12.0F,
          .icon = 26.0F,
          .text = 18.0F,
          .strong = true,
          .rest = main ? theme::rgb(0xFFFFFF, 0.92F) : theme::rgb(0x2A2C36, 0.94F),
          .lit = main ? kWhite : theme::rgb(0x454857),
          .ink = main ? kGround : kWhite};
}

std::string wall_clock() {
  SDL_Time now = 0;
  SDL_DateTime date{};
  if (!SDL_GetCurrentTime(&now) || !SDL_TimeToDateTime(now, &date, true)) return {};
  return std::format("{:02}:{:02}", date.hour, date.minute);
}

// The image at the right, melted into the ground on its left and at its foot.
void backdrop(Page& p, std::size_t index) {
  const Rect r{p.width * 0.24F, 0.0F, p.width * 0.76F, p.height * 0.82F};
  still(p, index, r);
  const ImU32 solid = ImGui::GetColorU32(kGround);
  const ImU32 clear = ImGui::GetColorU32(theme::with_alpha(kGround, 0.0F));
  const ImVec2 min = p.at(r.x - 1.0F, 0.0F);
  const ImVec2 max = p.at(r.right(), r.bottom() + 1.0F);
  const float melt = min.x + (max.x - min.x) * 0.60F;
  p.list->AddRectFilledMultiColor(min, {melt, max.y}, solid, clear, clear, solid);
  const float foot = min.y + (max.y - min.y) * 0.45F;
  p.list->AddRectFilledMultiColor({min.x, foot}, max, clear, clear, solid, solid);
  fade(p, {0.0F, 0.0F, p.width, 120.0F}, 0.45F, 0.0F);
}

void card(Page& p, std::size_t index, const Rect& r, bool now) {
  const RecentRow& row = p.videos()[index];
  still(p, index, r, 10.0F);
  fade(p, {r.x, r.bottom() - 40.0F, r.w, 40.0F}, 0.0F, 0.6F, 10.0F, ImDrawFlags_RoundCornersBottom);
  progress(p, index, {r.x + 12.0F, r.bottom() - 16.0F, r.w - 24.0F, 5.0F}, theme::rgb(0xFFFFFF, 0.42F),
           theme::accent(), 2.5F);
  if (now) outline(p, {r.x - 3.0F, r.y - 3.0F, r.w + 6.0F, r.h + 6.0F}, kWhite, 12.0F, 3.0F);
  const Type title{.size = 18.0F, .color = theme::rgb(0xFFFFFF, now ? 1.0F : 0.88F), .strong = true};
  write(p, r.x + 3.0F, r.bottom() + 25.0F, cut(row.title, r.w - 6.0F, title), title);
}

void header(Page& p, float margin) {
  draw_logo(p, margin, 36.0F, 52.0F, 12.0F);
  write(p, margin + 66.0F, 62.0F, "Kirari", {.size = 24.0F, .color = kWhite, .strong = true});
  float x = p.width - margin;
  if (const std::string now = wall_clock(); !now.empty() && p.width > 760.0F) {
    const Type type{.size = 22.0F, .color = kWhite, .strong = true};
    const float width = wide(now, type) + 28.0F;
    fill(p, {x - width, 42.0F, width, 42.0F}, theme::rgb(0x2A2C36, 0.94F), 12.0F);
    write(p, x - width + 14.0F, 63.0F, now, type);
    x -= width + 14.0F;
  }
  const bool names = p.width > 900.0F;
  const std::string_view settings = names ? i18n::tr("Settings") : "";
  const std::string_view open = names ? i18n::tr("Open a video") : "";
  x -= push_width(pill(false), settings);
  settings_button(p, x, 34.0F, pill(false), settings);
  x -= push_width(pill(false), open) + 14.0F;
  open_button(p, x, 34.0F, pill(false), open);
}

}  // namespace

void salon(Page& p) {
  fill(p, {0.0F, 0.0F, p.width, std::max(p.height, 4000.0F)}, kGround);
  if (p.videos().empty()) return welcome(p, pill(true), pill(false));
  const float margin = overlay::salon_margin(p.width);

  static std::size_t on_screen = 0;  // the video last pointed at in the row
  if (p.view.chosen_recent) on_screen = *p.view.chosen_recent;
  on_screen = std::min(on_screen, p.videos().size() - 1);
  backdrop(p, on_screen);
  header(p, margin);

  // The row stands on the foot of the window; what is above it is the video's.
  constexpr float kGap = 18.0F;
  const float each = std::clamp((p.width - 2.0F * margin - 4.0F * kGap) / 5.0F, 150.0F, 246.0F);
  const float image = each * 9.0F / 16.0F;
  const float row = std::max(p.height - image - 70.0F, 420.0F);
  const std::size_t shown =
      std::min(p.videos().size(), static_cast<std::size_t>((p.width - 2.0F * margin + kGap) / (each + kGap)));

  const RecentRow& video_now = p.videos()[on_screen];
  const SeriesHeading heading = series_heading(video_now.title);
  const float large = std::clamp(p.height / 810.0F * 76.0F, 40.0F, 96.0F);
  const Type title{.size = large, .color = kWhite, .strong = true};
  float y = (108.0F + row - 50.0F) * 0.5F - 70.0F;
  write(p, margin - 3.0F, y, cut(heading.series, p.width * 0.62F, title), title);
  y += large * 0.5F + 22.0F;
  const std::string under =
      heading.episode.empty() ? video_now.remaining : heading.episode + " \u2022 " + video_now.remaining;
  write(p, margin, y, under, {.size = 22.0F, .color = theme::rgb(0xF0F1F4)});
  y += 36.0F;
  if (push(p, "##resume_now", margin, y, pill(true), Icon::Play, i18n::tr("Resume")))
    p.view.open_recent = on_screen;
  const float after = margin + push_width(pill(true), i18n::tr("Resume")) + 16.0F;
  if (push(p, "##start_over", after, y, pill(false), Icon::Undo, i18n::tr("Start over"))) {
    p.view.open_recent = on_screen;
    p.view.from_start = true;
  }

  write(p, margin, row - 32.0F, i18n::tr("Continue watching"),
        {.size = 23.0F, .color = kWhite, .strong = true});
  float x = margin;
  for (std::size_t k = 0; k < shown; ++k, x += each + kGap) {
    const Rect r{x, row, each, image};
    const Hit hit = video(p, k, {r.x, r.y, r.w, r.h + 44.0F});
    if (hit.lit()) on_screen = k;
    card(p, k, r, on_screen == k);
    cross(p, k, r.right() - 20.0F, r.y + 20.0F, hit);
  }
}

}  // namespace kirari::app::play::home
