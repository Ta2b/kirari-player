// Classic's playback bar, Kirari's own: the progress bar over the whole width, cut into its chapters, the
// opening and the ending in their colours; under it a single row, drawn as lines, that follows bar_layout.h.
#include <algorithm>
#include <string>

#include <imgui.h>

#include "app/play/ui/bar_layout.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kIcon = 25.0F;
// One notch above, the main action (YouTube, Netflix, Plex do the same).
constexpr float kPlayIcon = 30.0F;
constexpr TextLook kClock{.size = 1.1F, .alpha = 0.95F};
constexpr float kChapterLeast = 56.0F;  // the chapter's title after the time, or nothing

// What fits, by the rules of bar_layout.h.
Acts shown_in(const Overlay& o) {
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const BarContent content{.episodes = static_cast<int>(!o.look.previous_episode.empty()) +
                                       static_cast<int>(!o.look.next_episode.empty()),
                           .chapters = !o.view.chapters.empty(),
                           .audio = !o.look.tracks.audio.empty(),
                           .subtitles = true,  // its menu adds one when there is none
                           .clock = text_width(widest.position + " / " + widest.total, kClock) / o.pen.scale,
                           .position = text_width(widest.position, kClock) / o.pen.scale};
  const BarLayout row = bar_layout(o.screen.x / o.pen.scale, content);
  Acts acts = available(o.view, o.look);
  const auto keep = [&](bool shown, Acts of) {
    if (!shown) acts.remove(of);
  };
  keep(false, {Act::Back, Act::Forward});  // on the arrows, as it has always been
  keep(row.episodes, {Act::EpisodeBack, Act::EpisodeNext});
  keep(row.chapters, {Act::ChapterBack, Act::ChapterNext});
  keep(row.sound, {Act::Mute});
  keep(row.volume_slider, {Act::VolumeSlider});
  keep(row.audio, {Act::Audio});
  keep(row.subtitles, {Act::Subtitles});
  keep(row.total, {Act::Total, Act::Chapter});
  keep(row.clock, {Act::Clock});
  return acts;
}

// The time, then the current chapter, cut to the room that remains. The digits that move are the brightest.
void draw_clock(Overlay& o, const Acts& shown, ImVec2 at, float room) {
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  float x = at.x + draw_text(o, at, clock.position, kClock);
  if (!shown.has(Act::Total)) return;
  std::string rest = " / " + clock.total;
  if (const std::string chapter = chapter_title(o); shown.has(Act::Chapter) && !chapter.empty()) {
    // Cut apart from the time, which stays whole; a letter or two and "…" would say nothing.
    const std::string before = rest + " · ";
    const float left = room - (x - at.x) - text_width(before, kClock);
    if (left >= o.px(kChapterLeast)) rest = before + ellipsize(chapter, left / kClock.size);
  }
  TextLook quiet = kClock;
  quiet.alpha = 0.78F;
  x += draw_text(o, {x, at.y}, rest, quiet);
  clock_button(o, {at.x, at.y - o.px(kBarRow * 0.5F)}, {x, at.y + o.px(kBarRow * 0.5F)});
}

// Play and its neighbours, the sound and its slider, the time, which stops at `end`.
void draw_left(Overlay& o, const Acts& shown, const Face& face, float cy, float end) {
  const float row = o.px(kBarRow);
  float x = o.px(kBarPad) + row * 0.5F;
  for (const Act act :
       {Act::EpisodeBack, Act::ChapterBack, Act::Play, Act::ChapterNext, Act::EpisodeNext, Act::Mute}) {
    if (!shown.has(act)) continue;
    Face own = face;
    if (act == Act::Play) own.icon = kPlayIcon;
    act_button(o, shown, act, {x, cy}, own);
    x += row;
  }
  x -= row * 0.5F;  // from the middle of the next button to the end of the last one
  const bool slider = shown.has(Act::VolumeSlider);
  if (slider) {
    x += o.px(kVolumeGap);
    volume_slider(o, {x, cy}, o.px(kVolumeWidth), row,
                  {.thick = 3.0F,
                   .knob = 12.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.30F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF)});
    x += o.px(kVolumeWidth);
  }
  if (!shown.has(Act::Clock)) return;
  x += o.px(slider ? kClockGap : kClockGapBare);
  draw_clock(o, shown, {x, cy}, end - o.px(kClockTailGap) - x);
}

}  // namespace

void draw_classic(Overlay& o) {
  // Shades under the bar and under the title: the text stays readable on a bright image.
  shade(o, o.screen.y - o.px(2.0F * kBarHeight), o.screen.y,
        {{0.0F, 0.0F}, {0.18F, 0.07F}, {0.42F, 0.28F}, {0.68F, 0.58F}, {1.0F, 0.76F}});
  shade(o, 0.0F, o.px(112.0F), {{0.0F, 0.66F}, {0.25F, 0.55F}, {0.54F, 0.28F}, {0.8F, 0.09F}, {1.0F, 0.0F}});
  const TextLook title{.size = 1.1F, .strong = true, .shadow = true};
  const float pad = o.px(kBarPad);
  draw_text(o, {pad, pad + text_height(title) * 0.5F}, title_in(o, o.screen.x - 2.0F * pad, title), title);

  begin_zone(o, "##controls", {0.0F, o.screen.y - o.px(kBarHeight)}, o.screen);
  const float bar_y = o.screen.y - o.px(kBarPad + kBarRow + kBarZone * 0.5F);
  const Seek seek = take_seek(o, {pad, o.screen.x - pad}, bar_y, o.px(kBarZone));
  draw_rail(o, seek,
            {.thick = 4.0F,
             .thick_lit = 6.0F,
             .kinds = true,
             .rest = theme::rgb(0xFFFFFF, 0.30F),
             .ghost = theme::rgb(0xFFFFFF, 0.30F),
             .played = theme::accent(),
             .knob_lit = 15.0F,
             .knob_color = theme::accent()});
  draw_seek_hint(o, seek, bar_y - o.px(12.0F));

  const Acts shown = shown_in(o);
  const Face face{.size = kBarRow,
                  .icon = kIcon,
                  .round = kBarRow * 0.44F,
                  .inset = kBarRow * 0.06F,
                  .lit = theme::rgb(0xFFFFFF, 0.14F),
                  .disc = true};
  const float row = o.px(kBarRow);
  const float cy = o.screen.y - o.px(kBarPad) - row * 0.5F;
  const float menu = o.screen.y - o.px(kBarHeight + 4.0F);
  float x = o.screen.x - o.px(kBarPad) - row * 0.5F;
  for (const Act act : {Act::Fullscreen, Act::Settings, Act::Audio, Act::Subtitles}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, face, menu);
    x -= row;
  }
  draw_left(o, shown, face, cy, x + row * 0.5F);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
