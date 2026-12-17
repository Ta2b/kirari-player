// The complete HDR grade chain in the tests: the anime pass, the shipped LUT stack (data/luts) and the last
// pass, as the player sets them on an HDR10 output.
#pragma once

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "grade_gpu_support.h"
#include "render/cube_lut.h"

namespace kirari::render::gpu_test {

inline CubeLut shipped_lut(const std::string& name) {
  const std::filesystem::path path = std::filesystem::path(KIRARI_DATA_DIR) / "luts" / name;
  std::ifstream file(path, std::ios::binary);
  REQUIRE(file);
  const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto lut = parse_cube(text);
  REQUIRE(lut);
  fill_unreachable(*lut);  // like load_look for the shipped LUTs
  return *lut;
}

// The anime HDR look stack, as app/play/screen/look_catalog.cpp builds it: the base, 3/7 of the contrast
// LUTs, the highlights, "skin fix", then 4/7 of the contrast. The "LUT contrast intensity" and "LUT highlight
// intensity" sliders (-100 to 100) give 7 × (1 + c / 100) contrast LUTs and 1.5 × (1 + h / 100) highlight
// LUTs, each whole unit in its slot and the rest at its strength. Sliders at 0: 11 LUTs, the sixth at 50%.
inline constexpr std::array<double, 11> kDefaultMixes{1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0};
struct Pile {
  CubeLut base = shipped_lut("HDR grading base ver.9.0 33 point.cube");
  CubeLut contrast = shipped_lut("HDR-contrast-Enhancement-L.cube");
  CubeLut highlight = shipped_lut("Highlight-Enhancement-L.cube");
  CubeLut skin = shipped_lut("skin fix.cube");
  std::array<const CubeLut*, kLookSlots> luts{};
  std::array<double, kLookSlots> mixes{};
  std::size_t count = 0;
  // `fixed`: the player's stack, always 19 slots (6, 3 and 8), the extra ones at strength 0; otherwise the
  // packed stack, one LUT per useful slot.
  explicit Pile(int contrast_slider = 0, int highlight_slider = 0, bool fixed = false) {
    const double c = 7.0 * (1.0 + contrast_slider / 100.0);
    const double h = 1.5 * (1.0 + highlight_slider / 100.0);
    add(&base, 1.0, fixed ? 1 : 0);
    add(&contrast, c * 3.0 / 7.0, fixed ? 6 : 0);
    add(&highlight, h, fixed ? 3 : 0);
    add(&skin, 1.0, fixed ? 1 : 0);
    add(&contrast, c * 4.0 / 7.0, fixed ? 8 : 0);
  }
  Pile(const Pile&) = delete;
  Pile& operator=(const Pile&) = delete;
  LookChain chain() const { return LookChain{.luts = luts, .mixes = mixes}; }

 private:
  void add(const CubeLut* lut, double units, std::size_t slots) {
    for (std::size_t i = 0; (slots > 0 ? i < slots : units > 1e-9) && count < kLookSlots;
         ++i, units -= 1.0, ++count) {
      luts.at(count) = lut;
      mixes.at(count) = std::clamp(units, 0.0, 1.0);
    }
  }
};

// The grade the player sets on an HDR10 output of `peak` nits for an SDR source (native route, decide_grade's
// default settings), the stack in the first slot.
inline GradeParams player_params(double peak) {
  GradeParams p;
  p.peak = peak;
  p.paper = 0.5 * peak;
  p.adapt = 1.0;
  p.sdr_white = 203.0;
  p.shadows = 0.0;  // "Deep blacks" at 0: the chain's curve alone
  p.shadow_knee = 0.25 * 203.0;
  std::ranges::copy(kDefaultMixes, p.look_mixes.begin());
  p.look_pq = 1.0;
  p.look_clean = 1.0;
  return p;
}

// The displayed nits of an 8-bit SDR code (gamma 2.4, white at 203 nits) before the grade.
inline double sdr_code_nits(double code) {
  return std::pow(code / 255.0, 2.4) * 203.0;
}

// The player, HDR10 output: the stack set, the last pass tuned for the display (SDR white of 203 nits).
inline void set_player_output(Gpu& gpu, const Pile& pile, double peak) {
  REQUIRE(gpu.grade->set_looks(pile.luts));
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = peak});
}

// The center of a uniform image passed through the chain: its nits (R).
inline double chain_level(Gpu& gpu, double nits, const GradeParams& params) {
  return graded(gpu, uniform(nits), params)[kSide / 2];
}

}  // namespace kirari::render::gpu_test
