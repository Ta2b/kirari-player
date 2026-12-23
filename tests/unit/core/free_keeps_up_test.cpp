// Fast mode on a fixed-rate display: a card that keeps up shows a source as is only near a vsync, and
// interpolates at the vsync otherwise; a card that does not keeps half a period, one inference less per pair.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23.976 fps

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

struct Shown {
  std::int64_t furthest = 0;     // how far from its instant a source was shown
  std::int64_t least = 1 << 30;  // the motion between two frames, in µs of content
  std::int64_t most = 0;
  int sources = 0;
  int interpolated = 0;
};

// 96 pairs on a display of `period` µs, at a phase in fortieths of a period, on a card that takes `need_us`.
Shown show(std::int64_t period, int phase, std::int64_t need_us) {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = period,
                          .step_us = std::max(need_us, period),
                          .need_us = need_us,
                          .vsync_period_us = period,
                          .vsync_origin_us = phase * period / 40};
  Shown out;
  std::int64_t previous = 0;
  for (std::uint32_t k = 1; k <= 96; ++k) {
    const std::int64_t d = k * kSourcePeriod;
    const CadenceStep step = grid.push(stamp(k + 1, d), inputs);
    for (const OutputInstant& at : step.instants()) {
      const std::int64_t content = d - kSourcePeriod + kSourcePeriod * at.t.num / at.t.den;
      if (at.is_source()) {
        ++out.sources;
        out.furthest = std::max(out.furthest, std::abs(*at.pts_us - d));
      } else {
        ++out.interpolated;
      }
      if (k > 2) {
        out.least = std::min(out.least, content - previous);
        out.most = std::max(out.most, content - previous);
      }
      previous = content;
    }
  }
  return out;
}

// How far the motion on screen is from the one due, over the vsyncs, in µs (RMS), at a phase in twentieths of
// a period: movements of `moving` pairs, each ended by three held ones or by a cut; 0: a pan without end.
double motion_error(std::int64_t period, int phase, std::uint32_t moving, bool cut) {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = period,
                          .step_us = period,
                          .need_us = 2'000,
                          .vsync_period_us = period,
                          .vsync_origin_us = phase * period / 20};
  struct Frame {
    std::int64_t pts;
    double at;  // in the motion, which a held pair and a cut do not advance
  };
  std::vector<Frame> frames{{.pts = 0, .at = 0.0}};
  std::vector<double> motion{0.0};  // at each source
  bool left_shown = true;
  constexpr std::uint32_t kPairs = 24 * 10;
  const std::uint32_t round = moving + (cut ? 1 : 3);
  for (std::uint32_t k = 1; k <= kPairs; ++k) {
    const std::int64_t d = k * kSourcePeriod;
    const CadenceStep step = grid.push(stamp(k + 1, d), inputs);
    const double left = motion.back();
    if (moving == 0 || (k - 1) % round < moving) {
      motion.push_back(left + static_cast<double>(kSourcePeriod));
      for (const OutputInstant& at : step.instants()) {
        const double t = static_cast<double>(at.t.num) / static_cast<double>(at.t.den);
        frames.push_back({.pts = *at.pts_us, .at = left + t * static_cast<double>(kSourcePeriod)});
        left_shown = at.is_source();
      }
      continue;
    }
    motion.push_back(left);
    const auto right = left_shown || cut ? grid.resync() : grid.resync_repeated();
    if (const auto before = grid.left_before(*right); cut && !left_shown && before)
      frames.push_back({.pts = *before, .at = left});
    frames.push_back({.pts = *right, .at = left});
    left_shown = true;
  }
  double squares = 0.0;
  int vsyncs = 0;
  std::size_t shown = 0;
  for (std::int64_t v = inputs.vsync_origin_us + 24 * period; v < (kPairs - 1) * kSourcePeriod; v += period) {
    while (shown + 1 < frames.size() && frames[shown + 1].pts <= v) ++shown;
    const auto k = static_cast<std::size_t>(v / kSourcePeriod);
    const double t = static_cast<double>(v % kSourcePeriod) / static_cast<double>(kSourcePeriod);
    const double error = frames[shown].at - std::lerp(motion[k], motion[k + 1], t);
    squares += error * error;
    ++vsyncs;
  }
  return std::sqrt(squares / vsyncs);
}

// The mean over the phases, in RMS too.
double motion_error(std::int64_t period, std::uint32_t moving, bool cut) {
  double squares = 0.0;
  for (int phase = 0; phase < 20; ++phase) {
    const double error = motion_error(period, phase, moving, cut);
    squares += error * error / 20.0;
  }
  return std::sqrt(squares);
}

}  // namespace

TEST_CASE("free grid vsync: a movement keeps its pace up to its last drawing", "[free][vsync]") {
  for (const std::int64_t period : {16'667, 8'333, 6'944, 6'061}) {
    INFO("period " << period << " us");
    CHECK(motion_error(period, 0, false) < 700.0);  // a pan
    // The last drawing waits for the vsync after its instant. A source later, it was 2.3 to 2.6 ms at 60 Hz.
    const double bound = period > 16'000 ? 1'100.0 : 700.0;
    CHECK(motion_error(period, 6, false) < bound);
    CHECK(motion_error(period, 6, true) < bound);
  }
}

TEST_CASE("free grid vsync: a card that keeps up shows a source within 3 ms of its instant",
          "[free][vsync]") {
  for (const std::int64_t period : {16'667, 13'333, 8'333, 6'944, 6'061}) {
    for (int phase = 0; phase < 40; ++phase) {
      INFO("period " << period << " us, phase " << phase << "/40");
      const Shown shown = show(period, phase, 2'000);
      CHECK(shown.furthest <= kSourceReachUs);
      CHECK(shown.least >= period - kSourceReachUs - 1);
      CHECK(shown.most <= period + kSourceReachUs + 1);
    }
  }
}

TEST_CASE("free grid vsync: a card that does not keep up shows every source as is", "[free][vsync]") {
  for (const std::int64_t need : {std::int64_t{0}, std::int64_t{16'000}, std::int64_t{16'668}}) {
    INFO("a frame takes " << need << " us, 0: unknown");
    const Shown shown = show(16'667, 7, need);
    CHECK(shown.sources >= 95);
    CHECK(shown.furthest > 6'000);
  }
}

TEST_CASE("free grid vsync: the card keeps up only if one more inference per pair still fits",
          "[free][vsync]") {
  // 2.5 frames per pair at 60 Hz: a frame takes at most 1.67 times longer without the sources shown as is.
  CHECK(show(16'667, 7, 10'000).furthest <= kSourceReachUs);
  CHECK(show(16'667, 7, 10'100).furthest > kSourceReachUs);
  // 6.9 frames per pair at 165 Hz: 1.17 times.
  CHECK(show(6'061, 1, 5'100).furthest <= kSourceReachUs);
  CHECK(show(6'061, 1, 5'300).furthest > kSourceReachUs);
}

TEST_CASE("free: at a steady load, the rule for the sources settles in a few seconds", "[free][vsync]") {
  // The two rules do not cost the same: the measured need follows the rule, which must not follow it back.
  // A pair costs `fixed` (SPAN) and `inference` per interpolated frame.
  constexpr std::int64_t kPeriod = 16'667;
  for (std::int64_t fixed = 0; fixed <= 20'000; fixed += 4'000) {
    for (std::int64_t inference = 2'000; inference <= 16'000; inference += 500) {
      INFO("SPAN " << fixed << " us, an inference " << inference << " us");
      FreeRate rate;
      rate.set_min_gap(kPeriod);
      FreeGrid grid;
      grid.push(stamp(1, 0), {});
      bool before = false;
      std::uint32_t last_change = 0;
      for (std::uint32_t k = 1; k <= 24 * 60; ++k) {
        const std::int64_t d = k * kSourcePeriod;
        const std::int64_t now = 10'000'000 + d;
        const FreeInputs inputs{.min_gap_us = kPeriod,
                                .step_us = rate.step_us(now),
                                .need_us = rate.need_us(now),
                                .vsync_period_us = kPeriod,
                                .vsync_origin_us = 5'000};
        const CadenceStep step = grid.push(stamp(k + 1, d), inputs);
        std::int64_t busy = fixed;
        for (const OutputInstant& at : step.instants()) busy += at.is_source() ? 0 : inference;
        const auto images = static_cast<int>(step.instants().size());
        if (busy > fixed) rate.cost(images, busy, now);
        if (grid.keeps_up() != before) last_change = k;
        before = grid.keeps_up();
      }
      CHECK(last_change <= 24 * 10);  // of a minute played
    }
  }
}
