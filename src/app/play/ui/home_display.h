// The HDR output and the peak the home screen's menu announces, followed while it is open: the choice made in
// that menu, the system's HDR turned on or off, the window moved to another screen. Playback has its own
// follower (display_follow.h); the readings are the same, off the window's thread (display_probe.h).
#pragma once

#include <cstdint>
#include <optional>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_video.h>

#include "app/play/screen/display_probe.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

class HomeDisplay {
 public:
  struct Output {
    bool hdr = false;   // what a video opened now would be sent in
    int auto_peak = 0;  // the grade's automatic peak, in nits
    bool operator==(const Output&) const = default;
  };

  // Reads the peak once at once. forced_sdr: --sdr.
  HomeDisplay(SDL_Window* window, bool forced_sdr, DisplayReaders readers = system_display_readers());

  // The system's HDR or the window's screen changed: the peak is read again without waiting for the poll.
  void handle(const SDL_Event& event);
  // The output for this choice, from the last peak read; a reading is asked when it is due.
  Output follow(HdrMode mode, std::int64_t now_us);

 private:
  SDL_Window* window_;
  bool forced_sdr_;
  std::optional<double> peak_;
  bool due_ = false;
  std::optional<std::int64_t> asked_us_;
  DisplayProbe probe_;  // last: its thread stops before the rest
};

}  // namespace kirari::app::play
