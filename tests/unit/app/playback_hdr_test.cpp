#include "app/play/screen/playback_hdr.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/windows_display.h"
#include "app/play/screen/windows_hdr.h"

using namespace kirari::app::play;

TEST_CASE("System HDR: turned on for playback, restored afterwards", "[playback_hdr]") {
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

TEST_CASE("Windows HDR: the advanced colour toggle only when 24H2's is unknown (D22-07)", "[playback_hdr]") {
  using kirari::app::play::hdr_state_unknown;
  CHECK(hdr_state_unknown(87));        // ERROR_INVALID_PARAMETER
  CHECK(hdr_state_unknown(50));        // ERROR_NOT_SUPPORTED
  CHECK_FALSE(hdr_state_unknown(5));   // ERROR_ACCESS_DENIED: a refusal, not an older Windows
  CHECK_FALSE(hdr_state_unknown(31));  // ERROR_GEN_FAILURE
}

TEST_CASE("System HDR: a crash's file is removed at launch", "[playback_hdr]") {
  const auto dir = kirari::test::scratch_root() / "kirari-windows-hdr-test";
  std::filesystem::create_directories(dir);
  std::ofstream(hdr_marker(dir)) << "\\\\?\\DISPLAY#ABC#1\n";
  const HdrSystem none;  // a desktop without a switch, or one that does not answer
  restore_left_hdr(dir, none);
  // F22-08: a screen that could not be set back keeps the file, tried again at the next launch...
  CHECK(std::filesystem::exists(hdr_marker(dir)));
  // ...for a month at most.
  std::filesystem::last_write_time(hdr_marker(dir),
                                   std::filesystem::file_time_type::clock::now() - std::chrono::days(31));
  restore_left_hdr(dir, none);
  CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
  restore_left_hdr(dir, none);  // without a file: nothing
  std::filesystem::remove_all(dir);
}

// Windows 11 sets advancedColorEnabled on an SDR screen under automatic colour management
// (wideColorEnforced): the screen facts took it for HDR, peak 600 nits by default, and Auto sent HDR10 to an
// SDR desktop (E22-01).
TEST_CASE("ACM SDR screen is not HDR", "[playback_hdr]") {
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
    return {.screen = [this](SDL_Window*, const std::string&) { return std::optional(screen); },
            .set =
                [this](const HdrScreen&, bool on, std::optional<HdrApi>) {
                  (on ? turned_on : turned_off) += 1;
                  screen.active = on;
                  return std::optional(HdrApi::HdrState);
                }};
  }
};

}  // namespace

// Each Player lived for one video and owned the toggle: each episode change turned the screen off then on
// again (E50-01). play() owns it now; each episode's DisplayFollow asks again at its first round.
TEST_CASE("System HDR: kept from one episode to the next, restored on the home screen", "[playback_hdr]") {
  const auto dir = kirari::test::scratch_root() / "kirari-windows-hdr-episodes";
  std::filesystem::create_directories(dir);
  FakeDisplay display;
  int window_stand_in = 0;
  auto* window = reinterpret_cast<SDL_Window*>(&window_stand_in);  // never dereferenced by the double
  {
    PlaybackHdr hdr(display.system());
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

namespace {

// Two screens, the window on `here`; an unplugged screen refuses its switch.
struct TwoDisplays {
  std::map<std::string, bool> hdr{{"tv", false}, {"desk", false}};
  std::string here = "tv";
  std::string unplugged;
  HdrSystem system() {
    return {.screen =
                [this](SDL_Window*, const std::string&) {
                  return std::optional(HdrScreen{.monitor = here, .supported = true, .active = hdr.at(here)});
                },
            .set = [this](const HdrScreen& asked, bool on, std::optional<HdrApi>) -> std::optional<HdrApi> {
              const std::string& monitor = asked.monitor;
              if (monitor == unplugged) return std::nullopt;
              hdr.at(monitor) = on;
              return HdrApi::HdrState;
            }};
  }
};

std::vector<std::string> marked(const std::filesystem::path& dir) {
  std::ifstream in(hdr_marker(dir));
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  return lines;
}

}  // namespace

// The television is unplugged during playback, the window moves to the desktop's screen.
TEST_CASE("System HDR: a screen not set back is not forgotten when another one is turned on",
          "[playback_hdr]") {
  const kirari::test::ScratchDir scratch("windows-hdr-two");
  const std::filesystem::path dir = scratch.path();
  TwoDisplays displays;
  int window_stand_in = 0;
  auto* window = reinterpret_cast<SDL_Window*>(&window_stand_in);  // never dereferenced by the double
  {
    PlaybackHdr hdr(displays.system());
    hdr.follow(window, true, dir);
    hdr.settle();
    CHECK(marked(dir) == std::vector<std::string>{"tv"});
    displays.unplugged = "tv";
    displays.here = "desk";
    hdr.follow(window, true, dir);
    hdr.settle();
    CHECK(marked(dir) == std::vector<std::string>{"tv", "desk"});
  }
  CHECK_FALSE(displays.hdr.at("desk"));
  CHECK(displays.hdr.at("tv"));
  CHECK(marked(dir) == std::vector<std::string>{"tv"});
  // Still away at the next launch, then there.
  restore_left_hdr(dir, displays.system());
  CHECK(marked(dir) == std::vector<std::string>{"tv"});
  displays.unplugged.clear();
  restore_left_hdr(dir, displays.system());
  CHECK_FALSE(displays.hdr.at("tv"));
  CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
}

// What the screen had before (KDE's wide gamut, GNOME's color mode) comes back through the file.
TEST_CASE("System HDR: after a crash, a screen is given back as it was", "[playback_hdr]") {
  const kirari::test::ScratchDir scratch("system-hdr-before");
  const std::filesystem::path dir = scratch.path();
  std::optional<HdrScreen> given_back;
  const HdrSystem system{
      .screen =
          [](SDL_Window*, const std::string& connector) {
            return std::optional(
                HdrScreen{.monitor = "kwin:" + connector, .supported = true, .before = "wide"});
          },
      .set = [&](const HdrScreen& screen, bool on, std::optional<HdrApi>) -> std::optional<HdrApi> {
        if (!on) given_back = screen;
        return on ? std::optional(HdrApi::Desktop) : std::nullopt;  // killed before it is given back
      },
      .connector = [](SDL_Window*) { return std::string("DP-2"); }};
  {
    int window_stand_in = 0;
    PlaybackHdr hdr(system);
    hdr.follow(reinterpret_cast<SDL_Window*>(&window_stand_in), true, dir);
    hdr.settle();
  }
  CHECK(marked(dir) == std::vector<std::string>{"kwin:DP-2\twide"});
  given_back.reset();
  restore_left_hdr(dir, system);
  REQUIRE(given_back);
  CHECK(given_back->monitor == "kwin:DP-2");
  CHECK(given_back->before == "wide");
}

TEST_CASE("System HDR: after a crash, each marked screen is tried on its own", "[playback_hdr]") {
  const kirari::test::ScratchDir scratch("windows-hdr-left");
  const std::filesystem::path dir = scratch.path();
  TwoDisplays displays{.hdr = {{"tv", true}, {"desk", true}}, .unplugged = "tv"};
  std::ofstream(hdr_marker(dir), std::ios::binary) << "tv\ndesk\n";
  // The file keeps the date of the screen that waits: it is given up a month after it, whatever the others
  // do.
  const auto written = std::filesystem::file_time_type::clock::now() - std::chrono::days(20);
  std::filesystem::last_write_time(hdr_marker(dir), written);
  restore_left_hdr(dir, displays.system());
  CHECK_FALSE(displays.hdr.at("desk"));
  CHECK(marked(dir) == std::vector<std::string>{"tv"});
  CHECK((std::chrono::abs(std::filesystem::last_write_time(hdr_marker(dir)) - written) <
         std::chrono::hours(1)));
  std::filesystem::last_write_time(hdr_marker(dir), written - std::chrono::days(11));
  restore_left_hdr(dir, displays.system());
  CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
}
