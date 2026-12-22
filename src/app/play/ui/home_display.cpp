// The HDR output announced on the home screen (home_display.h).
#include "app/play/ui/home_display.h"

#include <utility>

#include "app/play/screen/host_facts.h"
#include "chain/plan/hdr_output.h"

namespace kirari::app::play {
namespace {

std::optional<double> nits(const std::optional<ContentPeak>& peak) {
  return peak ? std::optional(peak->nits) : std::nullopt;
}

}  // namespace

HomeDisplay::HomeDisplay(SDL_Window* window, bool forced_sdr, DisplayReaders readers)
    : window_(window),
      forced_sdr_(forced_sdr),
      peak_(nits(readers.peak(window, display_sdl(window)))),
      probe_(window, std::move(readers)) {}

void HomeDisplay::handle(const SDL_Event& event) {
  if (event.type == SDL_EVENT_WINDOW_HDR_STATE_CHANGED || event.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED)
    due_ = true;
}

HomeDisplay::Output HomeDisplay::follow(HdrMode mode, std::int64_t now_us) {
  if (!asked_us_) asked_us_ = now_us;  // read by the constructor
  if (due_ || now_us - *asked_us_ >= kPeakPollUs) {
    due_ = false;
    asked_us_ = now_us;
    probe_.ask(display_sdl(window_), true, false, {});
  }
  if (const std::optional<DisplayReading> reading = probe_.take(); reading && reading->peak_read)
    peak_ = nits(reading->peak);
  return {.hdr = hdr_wanted(mode, forced_sdr_, peak_), .auto_peak = auto_peak_nits(peak_)};
}

}  // namespace kirari::app::play
