// Screen readings happen on DisplayProbe's thread; the main thread asks and takes without waiting.
#include "app/play/screen/display_probe.h"

#include <atomic>
#include <chrono>
#include <optional>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

struct Gate {
  std::atomic<bool> open{false};
  std::atomic<int> hz_reads{0};
  std::atomic<int> peak_reads{0};
  std::atomic<int> vrr_reads{0};
  std::atomic<int> display_reads{0};
  std::atomic<int> wakes{0};
};

DisplayReaders slow_readers(Gate& gate) {
  return {.hz =
              [&gate](SDL_Window*, const DisplaySdl&) {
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

}  // namespace

TEST_CASE("B11-05 : un relevé lent de l'écran ne retient pas le thread qui le demande", "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), &wake_count, &gate);
  const auto start = std::chrono::steady_clock::now();
  probe.ask({.hz = 60.0, .name = "x"}, true, false, std::string());
  CHECK_FALSE(probe.take().has_value());  // the reading is not finished: nothing, without waiting
  CHECK(std::chrono::steady_clock::now() - start < 50ms);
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

TEST_CASE("B11-05 : les demandes faites pendant un relevé se fondent sans perdre le pic", "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), nullptr, nullptr);
  probe.ask({}, false, false, std::string());
  std::this_thread::sleep_for(5ms);           // the first reading runs, held back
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

TEST_CASE("C11-06 : l'écran de la fenêtre se relit sur le fil, pas sur le thread qui présente",
          "[display_probe]") {
  Gate gate;
  DisplayProbe probe(nullptr, slow_readers(gate), nullptr, nullptr);
  probe.ask({.name = "MAG 272U E16"}, false, false, std::string());
  std::this_thread::sleep_for(5ms);                                       // the first reading runs, held back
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

}  // namespace kirari::app::play
