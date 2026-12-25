// The HDR10 grade computed pixel by pixel in double precision, without the table nor the shortcuts of the
// GPU's pass (render/grade_pass.h): what its image is compared with. The steps and their order are those of
// docs/anime-hdr.md; the LUTs go through sample_chain, the toe and the settings through output_tune.h.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <vector>

#include "render/cube_lut.h"
#include "render/display_model.h"
#include "render/grade_params.h"
#include "render/output_tune.h"

namespace kirari::render::gpu_test {

using Color = std::array<double, 3>;

inline double smoothstep(double lo, double hi, double x) {
  const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
inline double highest(const Color& c) {
  return std::max({c[0], c[1], c[2]});
}
inline double lowest(const Color& c) {
  return std::min({c[0], c[1], c[2]});
}
inline double luminance(const Color& c) {
  return 0.2627 * c[0] + 0.6780 * c[1] + 0.0593 * c[2];
}
inline Color times(const std::array<Color, 3>& rows, const Color& v) {
  Color out{};
  for (std::size_t i = 0; i < 3; ++i) out[i] = rows[i][0] * v[0] + rows[i][1] * v[1] + rows[i][2] * v[2];
  return out;
}
template <typename F>
Color each(const Color& c, F&& f) {
  return {f(c[0]), f(c[1]), f(c[2])};
}
inline Color scaled(const Color& c, double k) {
  return each(c, [k](double v) { return v * k; });
}
inline Color blend(const Color& a, const Color& b, double t) {
  return {std::lerp(a[0], b[0], t), std::lerp(a[1], b[1], t), std::lerp(a[2], b[2], t)};
}

// BT.709 light to BT.2020, and back.
inline constexpr std::array<Color, 3> kTo2020{{{0.6274040, 0.3292820, 0.0433136},
                                               {0.0690970, 0.9195400, 0.0113612},
                                               {0.0163916, 0.0880132, 0.8955950}}};
inline constexpr std::array<Color, 3> kTo709{{{1.6604910, -0.5876411, -0.0728499},
                                              {-0.1245505, 1.1328999, -0.0083494},
                                              {-0.0181508, -0.1005789, 1.1187297}}};

// BT.2020 light to the cone responses of Oklab, and back.
inline constexpr std::array<Color, 3> kToOklabLms{{{0.6166884418, 0.3601590705, 0.0230432935},
                                                   {0.2651401962, 0.6358564847, 0.0990302336},
                                                   {0.1001506451, 0.2040043234, 0.6963246774}}};
inline constexpr std::array<Color, 3> kFromOklabLms{{{2.1401404110, -1.2463559505, 0.1064317259},
                                                     {-0.8848324528, 2.1631727207, -0.2783615921},
                                                     {-0.0485790580, -0.4544909080, 1.5023562946}}};

// The gap between two colors given as PQ codes of BT.2020, in dE ITP (BT.2124): 1 is about the least one
// sees.
inline double itp_gap(const Color& a, const Color& b) {
  const auto itp = [](const Color& code) {
    const Color lms = each(times({{{1688.0 / 4096.0, 2146.0 / 4096.0, 262.0 / 4096.0},
                                   {683.0 / 4096.0, 2951.0 / 4096.0, 462.0 / 4096.0},
                                   {99.0 / 4096.0, 309.0 / 4096.0, 3688.0 / 4096.0}}},
                                 each(code, pq::to_nits)),
                           pq::from_nits);
    return Color{0.5 * (lms[0] + lms[1]), (6610.0 * lms[0] - 13613.0 * lms[1] + 7003.0 * lms[2]) / 8192.0,
                 (17933.0 * lms[0] - 17390.0 * lms[1] - 543.0 * lms[2]) / 4096.0};
  };
  const Color x = itp(a);
  const Color y = itp(b);
  return 720.0 * std::hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
}

class ReferenceGrade {
 public:
  ReferenceGrade(const GradeParams& params, const std::array<const CubeLut*, kLookSlots>& luts,
                 const std::optional<OutputTune>& tune)
      : params_(params), luts_(luts), tune_(tune), toe_(look_toe(source_white(params) * kAnimeLift)) {}

  // The PQ codes of an image given in nits of BT.2020, row by row.
  std::vector<Color> operator()(const std::vector<Color>& light, int width) const {
    const int height = static_cast<int>(light.size()) / width;
    std::vector<Color> graded(light.size());
    std::ranges::transform(light, graded.begin(), [this](const Color& c) { return anime(c); });
    std::vector<Color> looked = graded;
    if (chain().active()) {
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) looked[index(x, y, width)] = look_at(graded, x, y, width, height);
    }
    std::vector<Color> out(light.size());
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        out[index(x, y, width)] =
            each(display(scaled(looked[index(x, y, width)], black_at(looked, x, y, width, height)),
                         graded[index(x, y, width)]),
                 pq::from_nits);
    return out;
  }

  // --- The steps, in nits of BT.2020 ---

  // The anime pass: lift, deep blacks, punch, saturation, shoulder.
  Color anime(Color c) const {
    const GradeParams& p = params_;
    c = scaled(c, p.an_lift);
    const double u = std::max(1.0 - highest(c) / p.shadow_knee, 0.0);
    c = scaled(c, 1.0 - black_depth(p) * u * u);
    double y = luminance(c);
    if (y > 1e-4 && p.an_punch != 0.0) {
      const double x = y / (0.4 * source_white(p));
      const double gain = std::pow(x, p.an_punch * std::lerp(0.40, 0.55, smoothstep(0.7, 1.4, x)));
      c = scaled(c, gain);
      y *= gain;
    }
    if (y > 1e-4 && p.an_chroma != 1.0)
      c = saturated(c, y, 1.0 + (p.an_chroma - 1.0) * (1.0 - 0.6 * smoothstep(0.35 * p.peak, p.peak, y)));
    const double m = highest(c);
    const double knee = 0.80 * p.peak;
    const double room = p.peak - knee;
    return m > knee ? scaled(c, (knee + room * (1.0 - std::exp(-(m - knee) / room))) / m) : c;
  }

  // The LUT stack and its softened toe.
  Color look(const Color& n) const {
    const Color code = each(n, pq::from_nits);
    const std::array<float, 3> out = sample_chain(
        chain(), {static_cast<float>(code[0]), static_cast<float>(code[1]), static_cast<float>(code[2])});
    const Color stack{pq::to_nits(out[0]), pq::to_nits(out[1]), pq::to_nits(out[2])};
    const double m = std::max(highest(n), 1e-9);
    return m >= toe_.join ? stack : blend(scaled(n, toe_level(toe_, m) / m), stack, toe_pile_share(toe_, m));
  }

  // The compression toward the display, the gamut expansion, the lights and vivid colors, the clip at the
  // peak. `source`: the light before the look.
  Color display(const Color& n, const Color& source) const {
    if (!tune_) return n;
    const double k = tune_->reference / kContentReferenceNits;
    static constexpr std::array<Color, 3> kToLms{{{1688.0 / 4096.0, 2146.0 / 4096.0, 262.0 / 4096.0},
                                                  {683.0 / 4096.0, 2951.0 / 4096.0, 462.0 / 4096.0},
                                                  {99.0 / 4096.0, 309.0 / 4096.0, 3688.0 / 4096.0}}};
    static constexpr std::array<Color, 3> kFromLms{{{3.436606694325, -2.506452118656, 0.069845424323},
                                                    {-0.791329555599, 1.983600451793, -0.192270896194},
                                                    {-0.025949899691, -0.098913714712, 1.124863614402}}};
    const Color lms = each(times(kToLms, scaled(n, k)), pq::from_nits);
    const double intensity = 0.5 * (lms[0] + lms[1]);
    const double mapped =
        pq::from_nits(compress_neutral(pq::to_nits(intensity) / k, tune_->reference, tune_->curve_peak));
    Color out = times(kFromLms, each(lms, [&](double e) { return pq::to_nits(e + mapped - intensity); }));
    out = expanded(each(out, [&](double v) { return std::max(v, 0.0) * tune_->curve_gain; }));
    if (tune_->top > 0.0) out = lit(source, out);
    const double m = highest(out);
    return scaled(out, (m > tune_->panel_peak ? tune_->panel_peak / m : 1.0) / k);
  }

 private:
  LookChain chain() const { return LookChain{.luts = luts_, .mixes = params_.look_mixes}; }
  static std::size_t index(int x, int y, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
  }

  // Oklab around the gray of the same lightness, luminance `y` kept, less of it at the edge of BT.2020.
  static Color saturated(const Color& c, double y, double k) {
    const Color q = each(times(kToOklabLms, c), [](double v) { return std::cbrt(std::max(v, 0.0)); });
    const double level = 0.2104542553 * q[0] + 0.7936177850 * q[1] - 0.0040720468 * q[2];
    const auto at = [&](double share) {
      return times(kFromOklabLms, each(q, [&](double v) {
                     const double r = level + (v - level) * share;
                     return r * r * r;
                   }));
    };
    double hi = k;
    if (lowest(at(k)) < 0.0) {
      double lo = 1.0;
      for (int i = 0; i < 48; ++i) {
        const double middle = 0.5 * (lo + hi);
        (lowest(at(middle)) < 0.0 ? hi : lo) = middle;
      }
      hi = lo;
    }
    const Color out = each(at(hi), [](double v) { return std::max(v, 0.0); });
    const double after = luminance(out);
    return after > 1e-9 ? scaled(out, y / after) : c;
  }

  // The look of a pixel at its neighborhood's level, its own difference put back (GradeParams::look_clean).
  Color look_at(const std::vector<Color>& n, int x, int y, int width, int height) const {
    const Color& here = n[index(x, y, width)];
    if (params_.look_clean <= 0.5) return look(here);
    const auto level = [&](int dx, int dy) {
      const int px = std::clamp(x + dx, 0, width - 1);
      const int py = std::clamp(y + dy, 0, height - 1);
      return std::max(luminance(n[index(px, py, width)]), 1e-4);
    };
    const double own = level(0, 0);
    double mean = 0.0;
    double square = 0.0;
    for (int dy = -6; dy <= 6; dy += 6) {
      for (int dx = -6; dx <= 6; dx += 6) {
        const double gap = level(dx, dy) - own;
        mean += gap / 9.0;
        square += gap * gap / 9.0;
      }
    }
    const double grain = 0.03765 * own * std::pow(233.45 / own, 0.41667);
    const double spread = std::max(square - mean * mean, 0.0) / (grain * grain);
    const double ratio = own / std::max(own + mean / (1.0 + spread * spread), 1e-4);
    const double share = 1.0 - smoothstep(0.06, 0.20, std::abs(std::log(ratio)));
    if (share <= 0.0) return look(here);
    const Color clean = scaled(look(scaled(here, 1.0 / ratio)), ratio);
    // The shares are those of the PQ codes, as in the shader.
    return share >= 1.0
               ? clean
               : each(blend(each(look(here), pq::from_nits), each(clean, pq::from_nits), share), pq::to_nits);
  }

  // The gain of the OLED true black: the brightest of the pixel and of its surroundings (the maxima of 8 x 8
  // blocks, read bilinearly) between its two thresholds.
  double black_at(const std::vector<Color>& n, int x, int y, int width, int height) const {
    if (params_.black_hi <= params_.black_lo) return 1.0;
    const auto block = [&](int bx, int by) {
      bx = std::clamp(bx, 0, (width - 1) / 8);
      by = std::clamp(by, 0, (height - 1) / 8);
      double m = 0.0;
      for (int py = 8 * by; py < std::min(8 * by + 8, height); ++py)
        for (int px = 8 * bx; px < std::min(8 * bx + 8, width); ++px)
          m = std::max(m, highest(n[index(px, py, width)]));
      return m;
    };
    const double fx = (x + 0.5) / 8.0 - 0.5;
    const double fy = (y + 0.5) / 8.0 - 0.5;
    const int bx = static_cast<int>(std::floor(fx));
    const int by = static_cast<int>(std::floor(fy));
    const double around = std::lerp(std::lerp(block(bx, by), block(bx + 1, by), fx - bx),
                                    std::lerp(block(bx, by + 1), block(bx + 1, by + 1), fx - bx), fy - by);
    return smoothstep(params_.black_lo, params_.black_hi, std::max(highest(n[index(x, y, width)]), around));
  }

  // BT.709 toward P3 at equal luminance, apart from grays and skins.
  Color expanded(const Color& n) const {
    constexpr std::array<Color, 3> kAsP3{{{0.7538330, 0.1985974, 0.0475696},
                                          {0.0457438, 0.9417772, 0.0124790},
                                          {-0.0012103, 0.0176017, 0.9836086}}};
    const Color c = times(kTo709, n);
    const double hi = highest(c);
    const double d = hi - lowest(c);
    if (hi <= 1e-6 || params_.an_gamut <= 0.0) return n;
    const double saturation = std::min(d / hi, 1.0);
    if (saturation <= 0.15) return n;
    double hue = hi == c[0]   ? (c[1] - c[2]) / d
                 : hi == c[1] ? (c[2] - c[0]) / d + 2.0
                              : (c[0] - c[1]) / d + 4.0;
    if (hue < 0.0) hue += 6.0;
    hue /= 6.0;
    const double skin = smoothstep(0.0, 0.03, hue) * (1.0 - smoothstep(0.11, 0.15, hue)) *
                        (1.0 - smoothstep(0.85, 0.95, saturation));
    const double turned = hue > 0.5 ? hue - 1.0 : hue;
    const double shade = smoothstep(-0.045, -0.015, turned) * (1.0 - smoothstep(0.03, 0.06, turned)) *
                         (1.0 - smoothstep(0.82, 0.95, saturation));
    const Color wide =
        blend(n, times(kAsP3, c),
              params_.an_gamut * smoothstep(0.15, 0.60, saturation) * (1.0 - std::max(skin, shade)));
    const double y = luminance(wide);
    return y > 1e-9 ? scaled(wide, luminance(n) / y) : n;
  }

  // What the display gives a gray of light `nits` before the look, displayed nits.
  double gray(double nits) const {
    const double shown =
        compress_neutral(look_neutral(chain(), toe_, nits), tune_->reference, tune_->curve_peak) *
        tune_->curve_gain;
    return open_top(shown, tune_->top_from, tune_->top);
  }

  static Color lab(const Color& n) {
    const Color q = each(times(kToOklabLms, n), [](double v) { return std::cbrt(std::max(v, 0.0)); });
    return times({{{0.2104542553, 0.7936177850, -0.0040720468},
                   {1.9779984951, -2.4285922050, 0.4505937099},
                   {0.0259040371, 0.7827717662, -0.8086757660}}},
                 q);
  }

  // The opened top and the vivid colors (kg_vivid, grade-table.glsl), displayed nits.
  Color lit(const Color& source, Color shown) const {
    const double y = luminance(shown);
    if (y <= 1e-6) return shown;
    const double opened = open_top(y, tune_->top_from, tune_->top);
    shown = scaled(shown, opened / y);
    const double white = source_white(params_) * kAnimeLift;
    const auto level = [white](double code) { return std::pow(code, 2.4) * white; };
    const Color c =
        each(times(kTo709, source), [&](double v) { return std::pow(std::max(v, 0.0) / white, 1.0 / 2.4); });
    const double hi = highest(c);
    const double d = hi - lowest(c);
    if (hi <= 0.02 || d <= 0.25 * hi) return shown;
    const double saturation = d / hi;
    double hue = (hi == c[0]   ? (c[1] - c[2]) / d
                  : hi == c[1] ? (c[2] - c[0]) / d + 2.0
                               : (c[0] - c[1]) / d + 4.0) /
                 6.0;
    if (hue > 0.5) hue -= 1.0;
    const double warm = smoothstep(-0.07, -0.015, hue) * (1.0 - smoothstep(0.115, 0.165, hue));
    const double pale = std::lerp(0.25, 0.48, warm);
    const double w = smoothstep(pale, std::lerp(0.75, 0.90, warm), saturation) * smoothstep(0.02, 0.10, hi);
    if (w <= 0.0) return shown;

    const double share = 0.5 + 0.25 * smoothstep(0.033, 0.083, std::abs(hue));
    double wanted = luminance(source) / level(hi) * gray(level(hi));
    const double room = std::max(1.0 - wanted / tune_->top, 0.0);
    wanted *= std::exp(0.30 * smoothstep(0.55, 1.0, hi) * room * room / share);
    const Color paler = each(c, [&](double v) { return level(hi - (hi - v) * pale / saturation); });
    const double most = std::max(gray(0.2126 * paler[0] + 0.7152 * paler[1] + 0.0722 * paler[2]), 1e-6);
    wanted *= std::pow(1.0 + std::pow(wanted / most, 8.0), -1.0 / 8.0);
    double lift = std::pow(std::max(wanted / opened, 1.0), w * share);
    const double was = highest(shown);
    const double knee = 0.8 * tune_->panel_peak;
    const double over = tune_->panel_peak - knee;
    if (was * lift > knee)
      lift = std::max((knee + over * (1.0 - std::exp((knee - was * lift) / over))) / was, 1.0);
    shown = scaled(shown, lift);
    if (warm <= 0.0) return shown;

    const Color before = lab(source);
    const Color after = lab(shown);
    double turn = std::atan2(before[2], before[1]) - std::atan2(after[2], after[1]);
    turn = 0.5 * w * warm * std::remainder(turn, 2.0 * std::numbers::pi);
    const double a = after[1] * std::cos(turn) - after[2] * std::sin(turn);
    const double b = after[1] * std::sin(turn) + after[2] * std::cos(turn);
    const Color q{after[0] + 0.3963377774 * a + 0.2158037573 * b,
                  after[0] - 0.1055613458 * a - 0.0638541728 * b,
                  after[0] - 0.0894841775 * a - 1.2914855480 * b};
    const Color out = each(times(kFromOklabLms, each(q, [](double v) { return v * v * v; })),
                           [](double v) { return std::max(v, 0.0); });
    const double kept = luminance(out);
    return kept > 1e-9 ? scaled(out, opened * lift / kept) : shown;
  }

  GradeParams params_;
  std::array<const CubeLut*, kLookSlots> luts_;
  std::optional<OutputTune> tune_;
  LookToe toe_;
};

}  // namespace kirari::render::gpu_test
