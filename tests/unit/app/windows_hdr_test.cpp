#include "app/play/screen/windows_hdr.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/windows_display.h"

using namespace kirari::app::play;

TEST_CASE("Windows HDR: turned on for playback, restored afterwards", "[windows_hdr]") {
  const HdrScreen sdr{.monitor = "A", .supported = true, .active = false};
  const HdrScreen hdr{.monitor = "A", .supported = true, .active = true};
  const HdrScreen plain{.monitor = "B", .supported = false, .active = false};
  const HdrScreen other{.monitor = "C", .supported = true, .active = false};
  // Turned on only when wanted, on a screen that can do it and does not have it on.
  CHECK(hdr_move(true, std::nullopt, sdr) == HdrMove::TurnOn);
  CHECK(hdr_move(false, std::nullopt, sdr) == HdrMove::None);
  CHECK(hdr_move(true, std::nullopt, hdr) == HdrMove::None);  // already in HDR: it is not ours to give back
  CHECK(hdr_move(true, std::nullopt, plain) == HdrMove::None);
  CHECK(hdr_move(true, std::nullopt, std::nullopt) == HdrMove::None);
  // Turned on by the player: nothing as long as the window stays on this screen.
  CHECK(hdr_move(true, std::string("A"), hdr) == HdrMove::None);
  // Option or HDR output off: given back.
  CHECK(hdr_move(false, std::string("A"), hdr) == HdrMove::Restore);
  // The window changes screen: the old one given back, the new one turned on if it can.
  CHECK(hdr_move(true, std::string("A"), other) == HdrMove::Swap);
  CHECK(hdr_move(true, std::string("A"), plain) == HdrMove::Restore);
  // The screen does not read for a moment (dock reconnecting): unknown, HDR stays on (D22-05); turned off
  // only when it is no longer wanted.
  CHECK(hdr_move(true, std::string("A"), std::nullopt) == HdrMove::None);
  CHECK(hdr_move(false, std::string("A"), std::nullopt) == HdrMove::Restore);
}

TEST_CASE("Windows HDR: the advanced colour toggle only when 24H2's is unknown (D22-07)", "[windows_hdr]") {
  using kirari::app::play::hdr_state_unknown;
  CHECK(hdr_state_unknown(87));        // ERROR_INVALID_PARAMETER
  CHECK(hdr_state_unknown(50));        // ERROR_NOT_SUPPORTED
  CHECK_FALSE(hdr_state_unknown(5));   // ERROR_ACCESS_DENIED: a refusal, not an older Windows
  CHECK_FALSE(hdr_state_unknown(31));  // ERROR_GEN_FAILURE
}

TEST_CASE("Windows HDR: a crash's file is removed at launch", "[windows_hdr]") {
  const auto dir = kirari::test::scratch_root() / "kirari-windows-hdr-test";
  std::filesystem::create_directories(dir);
  std::ofstream(hdr_marker(dir)) << "\\\\?\\DISPLAY#ABC#1\n";
  restore_left_hdr(dir);
#if defined(_WIN32)
  // F22-08: a screen that could not be set back keeps the file, tried again at the next launch...
  CHECK(std::filesystem::exists(hdr_marker(dir)));
  // ...for a month at most.
  std::filesystem::last_write_time(hdr_marker(dir),
                                   std::filesystem::file_time_type::clock::now() - std::chrono::days(31));
  restore_left_hdr(dir);
#endif
  CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
  restore_left_hdr(dir);  // without a file: nothing
  std::filesystem::remove_all(dir);
}

// Windows 11 sets advancedColorEnabled on an SDR screen under automatic colour management
// (wideColorEnforced): the screen facts took it for HDR, peak 600 nits by default, and Auto sent HDR10 to an
// SDR desktop (E22-01).
TEST_CASE("ACM SDR screen is not HDR", "[windows_hdr]") {
  const AdvancedColorFacts acm{.supported = true, .enabled = true, .wide_enforced = true};
  CHECK_FALSE(hdr_of(acm).active);
  CHECK_FALSE(hdr_of(acm).supported);
  // 24H2 answers: its "HDR user enabled" bit decides, whatever advanced colour says.
  CHECK_FALSE(hdr_of({.info2 = 1U << 4, .supported = true, .enabled = true}).active);
  CHECK(hdr_of({.info2 = (1U << 4) | (1U << 5), .enabled = false}).active);
  CHECK(hdr_of({.info2 = 1U << 4}).supported);
  // An older Windows, HDR on without ACM.
  CHECK(hdr_of({.supported = true, .enabled = true}).active);
  // The screen facts follow: SDL sees SDR, the system's HDR is off, no peak.
  const PeakFacts facts{.windows = true, .sdl_hdr = false, .system_hdr_active = hdr_of(acm).active};
  CHECK_FALSE(peak_of(facts).has_value());
}

namespace {

// Windows's display configuration as a double: one screen, its HDR switches counted.
struct FakeDisplay {
  HdrScreen screen{.monitor = "A", .supported = true, .active = false};
  std::atomic<int> turned_on{0};
  std::atomic<int> turned_off{0};
  HdrSystem system() {
    return {.screen = [this](SDL_Window*) { return std::optional(screen); },
            .set =
                [this](const std::string&, bool on, std::optional<HdrApi>) {
                  (on ? turned_on : turned_off) += 1;
                  screen.active = on;
                  return std::optional(HdrApi::HdrState);
                }};
  }
};

}  // namespace

// Each Player lived for one video and owned the toggle: each episode change turned the screen off then on
// again (E50-01). play() owns it now; each episode's DisplayFollow asks again at its first round.
TEST_CASE("Windows HDR: kept from one episode to the next, restored on the home screen", "[windows_hdr]") {
  const auto dir = kirari::test::scratch_root() / "kirari-windows-hdr-episodes";
  std::filesystem::create_directories(dir);
  FakeDisplay display;
  int window_stand_in = 0;
  auto* window = reinterpret_cast<SDL_Window*>(&window_stand_in);  // never dereferenced by the double
  {
    WindowsHdr hdr(display.system());
    hdr.follow(window, false, dir);  // the first home screen: nothing to give back, no thread
    for (int episode = 0; episode < 3; ++episode) {
      hdr.follow(window, true, dir);
      hdr.settle();
    }
    CHECK(display.turned_on == 1);
    CHECK(display.turned_off == 0);
    CHECK(std::filesystem::exists(hdr_marker(dir)));
    hdr.follow(window, false, dir);  // back to the home screen
    hdr.settle();
    CHECK(display.turned_off == 1);
    CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
    hdr.follow(window, true, dir);  // a video chosen from the home screen
    hdr.settle();
    CHECK(display.turned_on == 2);
  }
  CHECK(display.turned_off == 2);  // the player closes
  std::filesystem::remove_all(dir);
}
