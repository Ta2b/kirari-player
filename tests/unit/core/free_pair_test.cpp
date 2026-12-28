// Fast mode for an engine whose pair has a step of its own (GMFSS): its cost is measured apart from that of
// an image, and the plan fills the time between two sources instead of settling at one image per pair.
#include <algorithm>
#include <cstdint>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"

using namespace kirari::core;
using Catch::Approx;

namespace {

constexpr std::int64_t kGap = 41'708;   // 23.976 fps
constexpr std::int64_t kVsync = 6'061;  // 165 Hz

struct Played {
  double shown = 0.0;    // images per second, sources included
  double created = 0.0;  // per pair
  double busy = 0.0;     // share of the time the card works
  int worst_gap_us = 0;  // between two images
};

// A minute of video on a card that takes `pair_us` per pair, then `image_us` per image. vsync_us: 0 with VRR.
// overlap: the share of the step that runs during the images, which take as much longer.
Played play(std::int64_t pair_us, std::int64_t image_us, std::int64_t vsync_us, double overlap = 0.0) {
  FreeRate rate;
  FreeGrid grid;
  rate.set_min_gap(kVsync);
  rate.reset(0);
  Played out;
  constexpr int kPairs = 24 * 60, kWarm = 24 * 20;
  std::int64_t last = 0;
  for (int k = 0; k < kPairs; ++k) {
    const std::int64_t now = k * kGap;
    rate.set_source_gap(kGap);
    const FreeInputs inputs{.min_gap_us = kVsync,
                            .step_us = rate.step_us(now),
                            .need_us = rate.need_us(now),
                            .created = rate.created_per_pair(now),
                            .vsync_period_us = vsync_us};
    const CadenceStep step =
        grid.push({.id = {static_cast<std::uint32_t>(k)}, .pts_us = k * kGap, .epoch = 0}, inputs);
    const auto& instants = step.instants();
    const int images = static_cast<int>(instants.size());
    const int created =
        static_cast<int>(std::ranges::count_if(instants, [](const auto& at) { return !at.is_source(); }));
    const std::int64_t busy = created > 0 ? pair_us + created * image_us : 0;
    if (created > 0) {
      const double hidden =
          created > 1 ? overlap * static_cast<double>(pair_us) * (created - 1) / created : 0.0;
      rate.pair_cost(images, created, busy, pair_us + image_us - static_cast<std::int64_t>(hidden),
                     now + busy);
    } else if (grid.starved()) {
      rate.starved(now);
    }
    for (const auto& at : instants) {
      REQUIRE(at.pts_us);
      CHECK((k == 0 || *at.pts_us > last));
      if (vsync_us > 0) CHECK(*at.pts_us % vsync_us == 0);
      if (k > kWarm) out.worst_gap_us = std::max(out.worst_gap_us, static_cast<int>(*at.pts_us - last));
      last = *at.pts_us;
    }
    if (k < kWarm) continue;
    out.shown += images;
    out.created += created;
    out.busy += static_cast<double>(busy);
  }
  const double pairs = kPairs - kWarm;
  out.shown /= pairs * kGap / 1e6;
  out.created /= pairs;
  out.busy /= pairs * kGap;
  return out;
}

}  // namespace

TEST_CASE("a pair with a step of its own fills the card, on a fixed-rate display", "[core][free]") {
  // GMFSS on an R9700, 1280x768: shared out over the images, that step held the plan at 1.3 images per pair.
  const Played r9700 = play(17'180, 9'180, kVsync);
  CHECK(r9700.created == Approx(2.26).margin(0.05));
  CHECK(r9700.shown > 75.0);
  CHECK(r9700.busy == Approx(1.0 / FreeRate::kMargin).margin(0.02));
  CHECK(r9700.worst_gap_us <= 3 * kVsync);

  // The faster the pair, the more images: they no longer cost the same.
  CHECK(play(8'000, 9'180, kVsync).shown > 95.0);
}

TEST_CASE("a pair's step hidden in its images still fills the card", "[core][free]") {
  const Played hidden = play(17'180, 9'180, kVsync, 1.0);
  CHECK(hidden.created == Approx(2.26).margin(0.15));
  CHECK(hidden.busy == Approx(1.0 / FreeRate::kMargin).margin(0.03));
}

TEST_CASE("a card slower than a pair of one image shows every source", "[core][free]") {
  for (const std::int64_t vsync : {kVsync, std::int64_t{0}}) {
    const Played slow = play(30'000, 15'000, vsync);
    CHECK(slow.created == Approx(0.84).margin(0.03));
    CHECK(slow.shown > 40.0);
    CHECK(slow.busy < 0.95);
  }
}

TEST_CASE("a card with time for every vsync takes them all", "[core][free]") {
  const Played fast = play(3'000, 3'000, kVsync);
  CHECK(fast.shown > 160.0);
  CHECK(fast.worst_gap_us <= 2 * kVsync);
}

TEST_CASE("images already past are left, the source stays", "[core][free]") {
  FreeGrid grid;
  FreeInputs inputs{.min_gap_us = kVsync, .step_us = 12'000, .created = 2.0, .vsync_period_us = kVsync};
  (void)grid.push({.id = {0}, .pts_us = 0, .epoch = 0}, inputs);
  inputs.ready_us = 20'000;
  const CadenceStep step = grid.push({.id = {1}, .pts_us = kGap, .epoch = 0}, inputs);
  REQUIRE(step.instants().size() == 2);
  CHECK(*step.instants().front().pts_us >= inputs.ready_us);
  CHECK(step.instants().back().is_source());
  CHECK_FALSE(grid.starved());
}
