// The HDR output announced by the home screen's menu (home_display.h).
#include "app/play/ui/home_display.h"

#include <atomic>
#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

// A screen in HDR at this peak, in nits; 0: the system is in SDR.
DisplayReaders screen_at(const std::atomic<double>& nits) {
  DisplayReaders readers = system_display_readers();
  readers.hz = [](SDL_Window*, const DisplaySdl&) { return 120.0; };
  readers.peak = [&nits](SDL_Window*, const DisplaySdl&) {
    const double now = nits.load();
    return now > 0.0 ? std::optional(ContentPeak{.nits = now}) : std::nullopt;
  };
  return readers;
}

// The output once the readings asked so far are in.
HomeDisplay::Output settled(HomeDisplay& display, HdrMode mode, std::int64_t now_us,
                            const HomeDisplay::Output& expected) {
  HomeDisplay::Output output = display.follow(mode, now_us);
  for (int i = 0; i < 2000 && output != expected; ++i) {
    std::this_thread::sleep_for(1ms);
    output = display.follow(mode, now_us);
  }
  return output;
}

TEST_CASE("Home screen: the HDR line follows the choice made in its menu", "[app][display]") {
  const std::atomic<double> nits{1000.0};
  HomeDisplay display(nullptr, false, screen_at(nits));
  CHECK(display.follow(HdrMode::Auto, 0) == HomeDisplay::Output{.hdr = true, .auto_peak = 1000});
  CHECK_FALSE(display.follow(HdrMode::Off, 1).hdr);
  CHECK(display.follow(HdrMode::On, 2).hdr);
  HomeDisplay forced(nullptr, true, screen_at(nits));
  CHECK_FALSE(forced.follow(HdrMode::On, 0).hdr);
}

TEST_CASE("Home screen: the HDR line follows the system and the screen", "[app][display]") {
  std::atomic<double> nits{0.0};
  HomeDisplay display(nullptr, false, screen_at(nits));
  CHECK_FALSE(display.follow(HdrMode::Auto, 0).hdr);
  // Turned on in the system, said by an event.
  nits = 600.0;
  SDL_Event event{};
  event.type = SDL_EVENT_WINDOW_HDR_STATE_CHANGED;
  display.handle(event);
  CHECK(settled(display, HdrMode::Auto, 1, {.hdr = true, .auto_peak = 600}).hdr);
  // A system that says nothing: seen by the poll.
  nits = 0.0;
  CHECK(display.follow(HdrMode::Auto, kPeakPollUs - 1).hdr);
  CHECK_FALSE(settled(display, HdrMode::Auto, kPeakPollUs + 1, {.hdr = false, .auto_peak = 1000}).hdr);
}

}  // namespace
}  // namespace kirari::app::play
