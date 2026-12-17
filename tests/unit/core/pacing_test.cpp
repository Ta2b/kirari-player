#include "core/pacing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/phase_trim.h"

using Catch::Approx;
using namespace kirari::core;

namespace {

constexpr double kNtsc = 24000.0 / 1001.0;  // 23,976 im/s

}  // namespace

TEST_CASE("pacing : vitesse de calage sur l'écran, rien sans calage", "[pacing]") {
  CHECK(vsync_lock(60.0, kNtsc * 2.5).value_or(0.0) == Approx(1.001).epsilon(1e-12));   // ×5/2 : 1 vsync
  CHECK(vsync_lock(144.0, kNtsc * 2.0).value_or(0.0) == Approx(1.001).epsilon(1e-12));  // ×2 : 3 vsyncs
  CHECK(vsync_lock(59.94, kNtsc * 2.5).value_or(0.0) == Approx(1.0).epsilon(1e-5));
  CHECK_FALSE(vsync_lock(60.0, 24.0));          // 2,5 vsyncs : aucun entier
  CHECK_FALSE(vsync_lock(60.0, kNtsc * 3.0));   // faster than the display
  CHECK_FALSE(vsync_lock(160.0, kNtsc * 2.0));  // 3,34 vsyncs : trop loin
  CHECK_FALSE(vsync_lock(0.0, kNtsc));          // unknown display
  CHECK_FALSE(vsync_lock(60.0, 0.0));           // sortie inconnue
  CHECK_FALSE(vsync_lock(1000.0, 23.976));      // beyond 16 vsyncs per frame
}

namespace {

struct Slips {
  int count = 0;       // doubled or skipped frames
  double worst = 0.0;  // the largest position (fraction of a period) after the first minute
};

// One hour at 23.976 fps ×6 on a 144 Hz display whose frequency is wrong by `error` (the speed fitted on the
// measurement leaves this relative error); with or without phase locking.
Slips one_hour(double error, bool trimmed) {
  const double period = 1e6 / 144.0;
  kirari::core::PhaseTrim trim;
  Slips out;
  double due = 0.2 * period;  // the frame's deadline, in host µs
  std::int64_t shown = 0;
  for (std::int64_t n = 0; due < 3'600e6; ++n) {
    const double x = due / period;
    const auto k = static_cast<std::int64_t>(std::llround(x));
    if (n > 0 && k - shown != 1) ++out.count;
    shown = k;
    if (trimmed) trim.note(x, static_cast<std::int64_t>(due));
    if (due > 60e6) out.worst = std::max(out.worst, std::abs(x - std::round(x)));
    // The real speed: the fit's (one frame per period) up to the error, plus the correction.
    due += period / (1.0 + error + trim.trim());
  }
  return out;
}

}  // namespace

TEST_CASE("A12-06 : le calage de phase tient une heure sans image doublée ni sautée", "[pacing]") {
  // 0.002 Hz of error at 144 Hz: 14 parts per million, in both directions.
  for (const double error : {+14e-6, -14e-6, +60e-6}) {
    INFO("erreur de fréquence " << error);
    const Slips before = one_hour(error, false);
    const Slips after = one_hour(error, true);
    CHECK(before.count >= 6);  // without phase locking: one frame lost about every eight minutes
    CHECK(after.count == 0);
    CHECK(after.worst < 0.35);  // the deadline stays far from the middle of two vblanks
  }
  // Exact frequency: the correction stays zero, the speed is never asked again.
  kirari::core::PhaseTrim idle;
  int changes = 0;
  for (int n = 0; n < 10'000; ++n)
    if (idle.note(static_cast<double>(n) + 0.004, n * 6'944LL)) ++changes;
  CHECK(changes == 0);
  CHECK(idle.trim() == 0.0);
}

TEST_CASE("A12-06 : la correction est bornée, par pas, et au plus une fois par seconde", "[pacing]") {
  using kirari::core::PhaseTrim;
  PhaseTrim trim;
  int changes = 0;
  std::int64_t last = -10'000'000;
  for (int n = 0; n < 2'000; ++n) {
    const std::int64_t now = n * 6'944LL;
    if (trim.note(static_cast<double>(n) + 0.45, now)) {
      ++changes;
      CHECK(now - last >= PhaseTrim::kMinGapUs);
      last = now;
    }
    CHECK(std::abs(trim.trim()) <= PhaseTrim::kMaxTrim);
  }
  CHECK(changes >= 1);
  CHECK(trim.trim() == Catch::Approx(0.45 * PhaseTrim::kGain).margin(PhaseTrim::kStep));
  // A frame late on its vblank: faster.
  CHECK(trim.trim() > 0.0);
  trim.reset();
  CHECK(trim.trim() == 0.0);
}
