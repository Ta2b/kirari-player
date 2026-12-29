// The playback bar's row of buttons in the width of the window: what it shows, and what it hides when
// everything no longer fits. Pure, in points (pixels at scale 1).
#pragma once

namespace kirari::app::play {

inline constexpr float kBarPad = 18.0F;  // on each side of the bar
// The row under the bar: buttons, icons, volume and time by the same factor.
inline constexpr float kBarRow = 52.0F;
inline constexpr float kBarZone = 22.0F;  // the height that takes the mouse around the progress bar
// The whole bar, the room for its hover included.
inline constexpr float kBarHeight = kBarPad + kBarRow + kBarZone + 8.0F;
inline constexpr float kVolumeGap = 2.0F;  // between the sound button and its slider
inline constexpr float kVolumeWidth = 112.0F;
inline constexpr float kClockGap = 18.0F;     // between the slider and the time
inline constexpr float kClockGapBare = 4.0F;  // without the slider: a button already has its own margin
inline constexpr float kClockTailGap = 8.0F;  // between the time and the buttons on the right

// What the video has to show, and the widths of its time.
struct BarContent {
  int episodes = 0;  // the neighbouring episodes' buttons, 0 to 2
  bool chapters = false;
  bool audio = false;      // the audio track button
  bool subtitles = false;  // the subtitle track button
  float clock = 0.0F;      // "12:34 / 23:40", without the chapter's title
  float position = 0.0F;   // "12:34"
};

struct BarLayout {
  bool volume_slider = true;
  bool chapters = true;
  bool episodes = true;
  bool total = true;  // the duration, or the remaining time, after the position
  bool clock = true;
  bool sound = true;
  bool audio = true;
  bool subtitles = true;
  bool operator==(const BarLayout&) const = default;
};

// The width the row takes with this layout.
float bar_width(const BarContent& content, const BarLayout& shown);

// What fits in width. The first hidden is what takes the most room and is reached otherwise: the volume
// slider (wheel, arrows), the chapters (marks on the progress bar, Page Up and Page Down), the neighbouring
// episodes (N, Shift+N). The time only reads on the bar: its duration goes after them, then the position.
// Last, the buttons of a single key: sound (m), audio (a), subtitles (j). Play, settings and full screen
// always stay.
BarLayout bar_layout(float width, const BarContent& content);

}  // namespace kirari::app::play
