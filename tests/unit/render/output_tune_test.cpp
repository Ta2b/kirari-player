// The HDR output settings without a GPU (render/output_tune.h): the curve toward the display's peak, the
// surface white the shipped stack carries, the softened toe.
#include "render/output_tune.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"
#include "render/display_model.h"

namespace kirari::render {

using Catch::Approx;

TEST_CASE("HDR output: the curve goes toward the display's peak, identity without a stack",
          "[render][tune]") {
  for (const double reference : {203.0, 300.0}) {
    double before = 0.0;
    for (double nits = 1.0; nits <= 10000.0; nits *= 1.5) {
      const double out = compress_neutral(nits, reference, 1000.0);
      CHECK(out > before);
      CHECK(out <= 1000.0 * 1.0001);
      before = out;
    }
    // Without a stack: nothing is compressed, the signal is only related to the compositor's white.
    for (const double nits : {40.0, 233.0, 4000.0})
      CHECK(compress_neutral(nits, reference, identity_curve_peak(reference)) ==
            Approx(nits * reference / kContentReferenceNits));
  }
}

// The rendering from before 0.11.0-rc.1: a surface's white comes out where the stack puts it under KWin's
// curve, around 70% of the peak, and the stack's sliders move it. rc.1 solved the top of the curve to put it
// at half the peak: the sliders no longer changed anything there.
TEST_CASE("HDR output: surface white near 70% of the peak, moved by the stack sliders", "[render][tune]") {
  const gpu_test::Pile stack;
  for (const auto& [peak, white] : {std::pair{400.0, 320.0}, {1000.0, 690.0}, {2000.0, 1304.0}}) {
    const OutputTune tune = output_tune(gpu_test::player_params(peak), stack.luts, 203.0, peak);
    INFO("peak " << peak << ": white " << tune.white << ", top of the curve " << tune.curve_peak);
    CHECK(tune.curve_peak == Approx(peak));
    CHECK(tune.white == Approx(white).epsilon(0.03));
  }
  const auto white_of = [](int contrast, int highlight) {
    const gpu_test::Pile pile(contrast, highlight);
    GradeParams p = gpu_test::player_params(1000.0);
    p.look_mixes = pile.mixes;
    return output_tune(p, pile.luts, 203.0, 1000.0).white;
  };
  const double base = white_of(0, 0);
  INFO("white: " << base << "; contrast -100 " << white_of(-100, 0) << ", 100 " << white_of(100, 0)
                 << "; highlights -100 " << white_of(0, -100) << ", 100 " << white_of(0, 100));
  CHECK(white_of(-100, 0) < 0.85 * base);
  CHECK(white_of(100, 0) > 1.1 * base);
  CHECK(white_of(0, -100) < 0.85 * base);
  CHECK(white_of(0, 100) > 1.1 * base);
  // Without a stack (unreadable .cube file): the image is not compressed, white stays at the lift.
  const OutputTune bare = output_tune(gpu_test::player_params(1000.0), {}, 203.0, 1000.0);
  CHECK(bare.white == Approx(203.0 * kAnimeLift));
}

TEST_CASE("HDR output: the Surface white slider sets the white as a share of the peak, lower or higher",
          "[render][tune]") {
  const gpu_test::Pile stack;
  for (const double peak : {600.0, 1000.0}) {
    GradeParams p = gpu_test::player_params(peak);
    const OutputTune pile = output_tune(p, stack.luts, 203.0, peak);
    CHECK(pile.curve_peak == Approx(peak));  // 0: rc.4's curve, toward the peak
    double before = pile.white;
    for (const double level : {0.6, 0.5, 0.4}) {
      if (level * peak >= before) continue;
      p.white_level = level;
      const OutputTune lower = output_tune(p, stack.luts, 203.0, peak);
      CAPTURE(peak, level, lower.white);
      CHECK(lower.white < before);
      CHECK(lower.white == Approx(level * peak).epsilon(0.02));
      before = lower.white;
    }
  }
  // Higher than the stack: the curve relaxes toward the identity, without a gain, up to the peak.
  GradeParams p = gpu_test::player_params(1000.0);
  double before = output_tune(p, stack.luts, 203.0, 1000.0).white;
  for (const double level : {0.8, 0.9, 1.0}) {
    p.white_level = level;
    const OutputTune higher = output_tune(p, stack.luts, 203.0, 1000.0);
    CAPTURE(level, higher.white, higher.curve_peak);
    CHECK(higher.white > before);
    CHECK(higher.white == Approx(level * 1000.0).epsilon(0.02));
    CHECK(higher.curve_peak > 1000.0);
    CHECK(higher.curve_gain == Approx(1.0));
    before = higher.white;
  }
  // The stack's sliders no longer move it.
  for (const int slider : {-100, 0, 100}) {
    const gpu_test::Pile pile(slider, slider);
    GradeParams moved = gpu_test::player_params(1000.0);
    moved.look_mixes = pile.mixes;
    moved.white_level = 0.4;
    CAPTURE(slider);
    CHECK(output_tune(moved, pile.luts, 203.0, 1000.0).white == Approx(400.0).epsilon(0.002));
  }
  // Without a stack, nothing is compressed: the slider does nothing there.
  GradeParams bare = gpu_test::player_params(1000.0);
  bare.white_level = 0.5;
  CHECK(output_tune(bare, {}, 203.0, 1000.0).curve_peak == Approx(identity_curve_peak(203.0)));
}

// On a 400-nit display, the default 40 % put white at 160 nits, darker than the desktop's.
TEST_CASE("Surface white: never under the reference white, whatever the display and the slider",
          "[render][tune]") {
  const gpu_test::Pile stack;
  const LookToe toe = look_toe(203.0 * kAnimeLift);
  for (const double reference : {203.0, 300.0}) {
    for (const double peak : {250.0, 350.0, 400.0, 500.0, 600.0, 1000.0}) {
      if (peak < reference) continue;  // a panel that does not reach it keeps the share of its peak
      GradeParams p = gpu_test::player_params(peak);
      for (const double level : {0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0}) {
        p.white_level = level;
        const OutputTune tune = output_tune(p, stack.luts, reference, peak);
        CAPTURE(reference, peak, level, tune.white, tune.curve_peak, tune.curve_gain);
        CHECK(tune.white == Approx(std::max(level * peak, reference)).epsilon(0.02));
        // The order of the levels under white is kept.
        double before = 0.0;
        for (const double code : {64.0, 128.0, 192.0, 224.0, 255.0}) {
          const double lifted = std::pow(code / 255.0, 2.4) * 203.0 * kAnimeLift;
          const double now =
              compress_neutral(look_neutral(stack.chain(), toe, lifted), reference, tune.curve_peak) *
              tune.curve_gain;
          CHECK(now > before);
          before = now;
        }
      }
    }
  }
}

// Above the reference white, each step of the slider changes something.
TEST_CASE("Surface white: each step lowers the white, also under KDE (SDR white 300 nits)",
          "[render][tune]") {
  const gpu_test::Pile stack;
  for (const double reference : {203.0, 300.0}) {
    for (const double peak : {600.0, 1000.0}) {
      GradeParams p = gpu_test::player_params(peak);
      double before = output_tune(p, stack.luts, reference, peak).white;
      for (const double level : {0.6, 0.5, 0.4, 0.3, 0.2}) {
        if (level * peak >= before || level * peak < reference) continue;
        p.white_level = level;
        const OutputTune tune = output_tune(p, stack.luts, reference, peak);
        CAPTURE(reference, peak, level, tune.white, before, tune.curve_gain);
        CHECK(tune.white < before - 1.0);  // a step that changes nothing is a promise not kept
        CHECK(tune.white == Approx(level * peak).epsilon(0.02));
        CHECK(tune.curve_gain <= 1.0);
        before = tune.white;
      }
    }
  }
}

TEST_CASE("black toe: true black under RGB 4, nights kept, increasing curve (shipped stack)",
          "[render][tune]") {
  const gpu_test::Pile stack;
  const double white = 203.0 * kAnimeLift;
  const LookToe toe = look_toe(white);
  const auto level = [&](double code) {
    return look_neutral(stack.chain(), toe, std::pow(code / 255.0, 2.4) * white);
  };
  // Pure black stays true black.
  CHECK(level(0.0) == 0.0);
  CHECK(level(4.0) == Approx(0.0).margin(1e-6));
  // Night scenes: RGB 16 (0.30 nit) came out at 0.02 nit and RGB 32 (1.6 nit) at 0.65 nit.
  CHECK(level(16.0) > 0.10);
  CHECK(level(16.0) < 0.304);
  CHECK(level(32.0) > 1.0);
  CHECK(level(32.0) < 1.603);
  // Above RGB 48, the stack alone: nothing changes.
  const double join = std::pow(48.0 / 255.0, 2.4) * white;
  CHECK(toe_pile_share(toe, join) == 1.0);
  // Increasing from RGB 4 to RGB 64, without a step: the slope in log stays between 0.5 and 4.
  double before = level(4.5);
  for (double code = 5.0; code <= 64.0; code += 0.5) {
    const double now = level(code);
    INFO("code " << code << ": " << now << " nit");
    CHECK(now > before);
    if (code > 8.0) {
      const double slope = std::log(now / before) / (2.4 * std::log(code / (code - 0.5)));
      CHECK(slope > 0.5);
      CHECK(slope < 4.0);
    }
    before = now;
  }
}

// The stack and the compression alone gave grays a local contrast of 0.9 at RGB 100 and of 2.5 at RGB 160,
// and put a light 6 % above a shirt.
TEST_CASE("HDR output: grays follow one curve from the toe to the source's white", "[render][tune]") {
  const gpu_test::Pile stack;
  const auto code_nits = [](double code) { return std::pow(code / 255.0, 2.4) * 203.0; };
  for (const double peak : {500.0, 1000.0}) {
    for (const double level : {0.2, 0.4, 0.7, 1.0}) {
      GradeParams p = gpu_test::player_params(peak);
      p.white_level = level;
      const OutputTune flat = output_tune(p, stack.luts, 203.0, peak);
      GradeParams lit = p;
      lit.an_vivid = true;
      const OutputTune curved = output_tune(lit, stack.luts, 203.0, peak);
      CAPTURE(peak, level, flat.white, curved.grays.from, curved.grays.top);
      CHECK(curved.white == flat.white);
      CHECK(curved.grays.top == Approx(std::min(kTopRise * flat.white, peak)).epsilon(0.001));
      CHECK(curved.brightest() == curved.grays.top);
      CHECK(flat.brightest() == flat.white);
      double before = 0.0;
      for (double code = 8.0; code <= 255.0; code += 1.0) {
        const double was = grade_neutral(p, stack.luts, flat, code_nits(code));
        const double now = grade_neutral(lit, stack.luts, curved, code_nits(code));
        CAPTURE(code, was, now);
        CHECK(now > before);
        if (code <= 40.0) CHECK(now == Approx(was));  // the toe
        if (code > 88.0) {
          const double slope = std::log(now / before) / std::log(code_nits(code) / code_nits(code - 1.0));
          CHECK(slope > 0.9);
          CHECK(slope < 1.7);
        }
        before = now;
      }
      CHECK(before == Approx(curved.grays.top).epsilon(0.001));
    }
  }
  GradeParams p = gpu_test::player_params(1000.0);
  p.white_level = 0.4;
  p.an_vivid = true;
  // A mid gray, which the stack left at 43 nits: 39 in the source.
  CHECK(grade_neutral(p, stack.luts, output_tune(p, stack.luts, 203.0, 1000.0), code_nits(128.0)) ==
        Approx(62.7).epsilon(0.01));
  // More contrast carries the white above the slider: the top follows it.
  p.an_punch = 0.5;
  const OutputTune punched = output_tune(p, stack.luts, 203.0, 1000.0);
  CHECK(punched.white == Approx(400.0).epsilon(0.002));
  CHECK(punched.grays.top > 1.02 * kTopRise * punched.white);
  CHECK(grade_neutral(p, stack.luts, punched, 203.0) == Approx(punched.grays.top).epsilon(0.001));
  // Without a stack, nothing was compressed: no curve.
  CHECK(output_tune(p, {}, 203.0, 1000.0).grays.top == 0.0);
}

// The curve is drawn on the reference look: the sliders of the LUTs still move a gray as they move the
// stack's.
TEST_CASE("HDR output: the sliders of the LUTs act through the curve of grays", "[render][tune]") {
  const gpu_test::Pile reference(0, 0, true);
  const auto gray = [&](const gpu_test::Pile& stack, bool curved, double code) {
    GradeParams p = gpu_test::player_params(1000.0);
    p.look_mixes = stack.mixes;
    p.look_rest = reference.mixes;
    p.white_level = 0.4;
    p.an_vivid = curved;
    const OutputTune tune = output_tune(p, stack.luts, 203.0, 1000.0);
    return grade_neutral(p, stack.luts, tune, std::pow(code / 255.0, 2.4) * 203.0);
  };
  for (const auto& [contrast, highlight] :
       {std::pair{100, 0}, std::pair{-100, 0}, std::pair{0, 100}, std::pair{0, -100}}) {
    const gpu_test::Pile moved(contrast, highlight, true);
    for (const double code : {32.0, 64.0, 128.0, 160.0, 224.0, 255.0}) {
      const double with = gray(moved, true, code) / gray(reference, true, code);
      const double without = gray(moved, false, code) / gray(reference, false, code);
      CAPTURE(contrast, highlight, code);
      CHECK(with == Approx(without).epsilon(0.001));
    }
  }
}

}  // namespace kirari::render
