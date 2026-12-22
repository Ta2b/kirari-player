// The interface and the OSD do not present on their own just before a new frame: a presentation sent at an
// arbitrary instant takes, on a fixed-rate screen, the vblank where the new frame was expected, which then
// comes out one vblank later. Within kOverlayGuardPeriods screen periods of the next frame, the change is
// held and goes out with it (composition always takes the interface of the moment); earlier, it goes out
// alone, on a vblank the frame was not waiting for. In interpolation at the screen's frequency, the interface
// therefore follows the frames; at 23.976 fps on 144 Hz, it keeps its 60 Hz between two frames. While paused,
// or when no new frame arrives any more (seek, empty buffer, end), it goes out at once. Pure.
#pragma once

#include <cstdint>
#include <utility>

namespace kirari::app::play {

// Without a new frame for this long, playback is no longer flowing: the interface presents on its own. Two
// frames at 23.976 fps fit in it; under 10 fps, the interface presents on its own between two frames.
inline constexpr std::int64_t kOverlayHoldUs = 100'000;

class OverlayHold {
 public:
  struct Due {
    bool osd = false;
    bool ui = false;
  };
  // osd_new, ui_new: what changed at this round. hold: a new frame is expected shortly (overlay_holds).
  // fresh: it goes out at this round. Returns what must present now; nothing while the change waits.
  Due note(bool osd_new, bool ui_new, bool hold, bool fresh) {
    osd_ = osd_ || osd_new;
    ui_ = ui_ || ui_new;
    if (hold && !fresh) return {};
    return {.osd = std::exchange(osd_, false), .ui = std::exchange(ui_, false)};
  }
  bool pending() const { return osd_ || ui_; }

 private:
  bool osd_ = false;
  bool ui_ = false;
};

// Playback is flowing: not paused, and a new frame presented less than kOverlayHoldUs ago.
constexpr bool overlay_flowing(bool paused, std::int64_t last_fresh_us, std::int64_t now_us) {
  return !paused && last_fresh_us != 0 && now_us - last_fresh_us < kOverlayHoldUs;
}

// A presentation of the interface alone must go out at least this many screen periods before the next frame:
// one for its vblank, one as margin on the frame's instant (render hitches, FIFO queue).
inline constexpr std::int64_t kOverlayGuardPeriods = 2;

// The change waits: playback is flowing, and the next frame (the last new one plus the output period) is
// within the guard, or late by at most one screen period. Later than that, the chain is not keeping its pace:
// waiting no longer protects any vblank and the interface would take the chain's (the menu followed the mouse
// at 10 frames per second under a saturated GPU). Without a known period, it waits as long as playback is
// flowing.
constexpr bool overlay_holds(bool paused, std::int64_t last_fresh_us, std::int64_t now_us,
                             std::int64_t output_period_us, std::int64_t display_period_us) {
  if (!overlay_flowing(paused, last_fresh_us, now_us)) return false;
  if (output_period_us <= 0 || display_period_us <= 0) return true;
  const std::int64_t next = last_fresh_us + output_period_us;
  return now_us > next - kOverlayGuardPeriods * display_period_us && now_us <= next + display_period_us;
}

// --- The kept composition (ShowRequest::redraws_expected) ---

// A frame presented again announces others for this long.
inline constexpr std::int64_t kRepeatMemoryUs = 1'000'000;
constexpr bool repeated_lately(std::int64_t last_repeat_us, std::int64_t now_us) {
  return last_repeat_us > 0 && now_us - last_repeat_us < kRepeatMemoryUs;
}

// The screen has periods without a new frame. 2 % apart, it is the same rate.
constexpr bool slower_than_screen(std::int64_t output_period_us, std::int64_t display_period_us) {
  return output_period_us > display_period_us + display_period_us / 50;
}

// The interface or the OSD shown, on their next change: will they present the same frame again? Not when
// playback is flowing at the screen's pace: the change goes out with the next frame (overlay_holds).
constexpr bool overlay_repeats(bool paused, std::int64_t last_fresh_us, std::int64_t now_us,
                               std::int64_t output_period_us, std::int64_t display_period_us) {
  return !overlay_flowing(paused, last_fresh_us, now_us) || output_period_us <= 0 ||
         slower_than_screen(output_period_us, display_period_us);
}

}  // namespace kirari::app::play
