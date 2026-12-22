// The playback bar's row in the width of the window (bar_layout.h).
#include "app/play/ui/bar_layout.h"

#include <array>

namespace kirari::app::play {

float bar_width(const BarContent& content, const BarLayout& shown) {
  int buttons = 3;  // play, settings, full screen
  if (shown.chapters && content.chapters) buttons += 2;
  if (shown.episodes) buttons += content.episodes;
  buttons += static_cast<int>(shown.sound) + static_cast<int>(shown.audio && content.audio) +
             static_cast<int>(shown.subtitles && content.subtitles);
  float width = 2.0F * kBarPad + kBarRow * static_cast<float>(buttons);
  if (shown.volume_slider) width += kVolumeGap + kVolumeWidth;
  if (shown.clock)
    width += (shown.volume_slider ? kClockGap : kClockGapBare) +
             (shown.total ? content.clock : content.position) + kClockTailGap;
  return width;
}

BarLayout bar_layout(float width, const BarContent& content) {
  constexpr std::array kFirstHidden = {&BarLayout::volume_slider, &BarLayout::chapters, &BarLayout::episodes,
                                       &BarLayout::total,         &BarLayout::clock,    &BarLayout::sound,
                                       &BarLayout::audio,         &BarLayout::subtitles};
  BarLayout shown;
  for (bool BarLayout::* const part : kFirstHidden) {
    if (bar_width(content, shown) <= width) break;
    shown.*part = false;
  }
  return shown;
}

}  // namespace kirari::app::play
