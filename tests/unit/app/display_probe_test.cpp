// Screen readings happen on DisplayProbe's thread; the main thread asks and takes without waiting.
#include "app/play/screen/display_probe.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/machine_lag.h"
#include "app/play/screen/display_follow.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

struct Gate {
  std::atomic<bool> open{false};
  std::atomic<bool> held{false};  // a reading has started and waits
  std::atomic<int> hz_reads{0};
  std::atomic<int> peak_reads{0};
  std::atomic<int> vrr_reads{0};
  std::atomic<int> display_reads{0};
  std::atomic<int> wakes{0};
};

DisplayReaders slow_readers(Gate& gate) {
  return {.hz =
              [&gate](SDL_Window*, const DisplaySdl&) {
                gate.held = true;
                while (!gate.open.load()) std::this_thread::sleep_for(1ms);
                ++gate.hz_reads;
                return 144.0;
              },
          .peak =
              [&gate](SDL_Window*, const DisplaySdl&) {
                ++gate.peak_reads;
                return std::optional<ContentPeak>(
                    ContentPeak{.nits = 1000.0, .source = ContentPeak::Source::Compositor});
              },
          .vrr =
              [&gate](SDL_Window*, const std::string& connector) {
                ++gate.vrr_reads;
                return std::optional<bool>(connector == "DP-1");
              },
          .display =
              [&gate](SDL_Window*, const DisplaySdl& sdl) {
                ++gate.display_reads;
                return std::optional<DisplayFacts>(DisplayFacts{.name = sdl.name});
              }};
}

// A reading runs, held back until the gate opens.
bool reading_held(const Gate& gate) {
  return kirari::test::eventually([&gate] { return gate.held.load(); });
}

std::optional<DisplayReading> wait_reading(DisplayProbe& probe) {
  for (int i = 0; i < 2000; ++i) {
    if (auto reading = probe.take()) return reading;
    std::this_thread::sleep_for(1ms);
  }
  return std::nullopt;
}

void wake_count(void* context) {
  ++static_cast<Gate*>(context)->wakes;
}

TEST_CASE("F22-01: the chain reopened by a move to another screen reads the new screen", "[app][display]") {
  std::optional<DisplayFacts> display = DisplayFacts{.connector = "card1-DP-1", .oled = true};
  std::uint32_t read_on = 1;
  int reads = 0;
  const auto read_lcd = [&reads] {
    ++reads;
    return std::optional(DisplayFacts{.connector = "card1-HDMI-A-1", .oled = false});
  };
  // Same screen, or no screen known for the window: nothing read again.
  CHECK_FALSE(reread_display(display, read_on, 1, read_lcd));
  CHECK_FALSE(reread_display(display, read_on, 0, read_lcd));
  CHECK(reads == 0);
  // Moved to screen 2: its facts, not the OLED's.
  CHECK(reread_display(display, read_on, 2, read_lcd));
  REQUIRE(display);
  CHECK(display->connector == "card1-HDMI-A-1");
  CHECK_FALSE(display->oled);
  CHECK(read_on == 2);
  CHECK_FALSE(reread_display(display, read_on, 2, read_lcd));
  CHECK(reads == 1);
  // A screen whose EDID does not read: unknown, not the previous one.
  CHECK(reread_display(display, read_on, 3, [] { return std::optional<DisplayFacts>(); }));
  CHECK_FALSE(display);
}

}  // namespace

// A television or a dock slow to answer at launch: its VRR, its OLED and its primaries are taken once it
// reads, without waiting for the window to change screen or state.
TEST_CASE("Periodic readings: a screen whose EDID did not read is asked again", "[app][display]") {
  CHECK(periodic_reads(true, false, false).display);
  CHECK(periodic_reads(true, true, false).display);          // --sdr: the OLED care and the VRR still follow
  CHECK_FALSE(periodic_reads(false, false, false).display);  // not at each refresh rate reading
  CHECK_FALSE(periodic_reads(true, false, true).display);    // known: only a move reads it again
  CHECK(periodic_reads(true, false, true).peak);
  CHECK_FALSE(periodic_reads(true, true, true).peak);  // --sdr: nothing follows it
  CHECK_FALSE(periodic_reads(true, true, false).peak);
  CHECK_FALSE(periodic_reads(false, false, true).peak);
}

TEST_CASE("B11-05: a slow display probe does not hold back the thread that requests it", "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), &wake_count, &gate);
  const kirari::test::MachineLag lag;
  const auto start = std::chrono::steady_clock::now();
  probe.ask({.hz = 60.0, .name = "x"}, true, false, std::string());
  CHECK_FALSE(probe.take().has_value());  // the reading is not finished: nothing, without waiting
  CHECK(std::chrono::steady_clock::now() - start < 50ms + lag.total());
  CHECK(probe.busy());
  gate.open = true;
  const auto reading = wait_reading(probe);
  REQUIRE(reading);
  CHECK(reading->hz == 144.0);
  CHECK(reading->peak_read);
  REQUIRE(reading->peak);
  CHECK(reading->peak->nits == 1000.0);
  CHECK(reading->peak->source == ContentPeak::Source::Compositor);
  CHECK_FALSE(reading->vrr_read);
  CHECK_FALSE(reading->display_read);
  CHECK(gate.wakes.load() >= 1);          // the loop is woken when the reading finishes
  CHECK_FALSE(probe.take().has_value());  // taken once
}

TEST_CASE("B11-05: requests made during a probe merge without losing the peak", "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), nullptr, nullptr);
  probe.ask({}, false, false, std::string());
  REQUIRE(reading_held(gate));                // the first reading runs, held back
  probe.ask({}, true, false, std::string());  // the requested peak
  probe.ask({}, false, true, "DP-1");         // then the VRR: the peak stays wanted
  gate.open = true;
  for (int i = 0; i < 2000 && probe.busy(); ++i) std::this_thread::sleep_for(1ms);
  REQUIRE_FALSE(probe.busy());
  const auto reading = probe.take();
  REQUIRE(reading);
  CHECK(reading->peak_read);
  CHECK(reading->vrr_read);
  CHECK(reading->vrr_armed == true);
  CHECK(gate.hz_reads.load() == 2);  // two readings, not three
  CHECK(gate.peak_reads.load() == 1);
}

TEST_CASE("C11-06: the window's display is read again on the thread, not on the presenting thread",
          "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), nullptr, nullptr);
  probe.ask({.name = "MAG 272U E16"}, false, false, std::string());
  REQUIRE(reading_held(gate));                                            // the first reading runs, held back
  probe.ask({.name = "MAG 272U E16"}, true, false, std::string(), true);  // full screen: the screen and the
                                                                          // peak
  probe.ask({.name = "MAG 272U E16"}, false, false, std::string());       // the next round does not lose them
  gate.open = true;
  for (int i = 0; i < 2000 && probe.busy(); ++i) std::this_thread::sleep_for(1ms);
  REQUIRE_FALSE(probe.busy());
  const auto reading = probe.take();
  REQUIRE(reading);
  CHECK(reading->display_read);
  REQUIRE(reading->display);
  CHECK(reading->display->name == "MAG 272U E16");
  CHECK(reading->peak_read);
  CHECK(gate.display_reads.load() == 1);
}

TEST_CASE("D22-04: a screen read running before a move does not answer the move's ask", "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), nullptr, nullptr);
  const std::uint64_t before = probe.ask({.name = "OLED"}, false, false, std::string(), true);
  REQUIRE(reading_held(gate));  // the read of the old screen runs, held back
  const std::uint64_t moved = probe.ask({.name = "LCD"}, true, false, std::string(), true);
  CHECK(moved > before);
  // The first read finishes and is taken before the second one starts: it answers the first ask only.
  gate.open = true;
  const auto first = wait_reading(probe);
  REQUIRE(first);
  REQUIRE(first->display_read);
  if (first->display->name == "OLED") {
    CHECK(first->display_serial == before);
    CHECK(first->display_serial < moved);
    const auto second = wait_reading(probe);
    REQUIRE(second);
    REQUIRE(second->display_read);
    CHECK(second->display->name == "LCD");
    CHECK(second->display_serial == moved);
  } else {
    // Both reads merged before the take: the newest screen and its serial.
    CHECK(first->display->name == "LCD");
    CHECK(first->display_serial == moved);
  }
}

}  // namespace kirari::app::play
