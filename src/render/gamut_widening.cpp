// The edges of BT.709 and P3 in Oklab, and their ratio (gamut_widening.h).
#include "render/gamut_widening.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace kirari::render {
namespace {

using Row = std::array<double, 3>;
using Matrix = std::array<Row, 3>;

// The matrices of the shader: Oklab's cone responses to BT.2020 (grade-common.glsl), then BT.2020 to BT.709
// and to P3 (grade-table.glsl).
constexpr Matrix kLmsTo2020{{{2.1401404110, -1.2463559505, 0.1064317259},
                             {-0.8848324528, 2.1631727207, -0.2783615921},
                             {-0.0485790580, -0.4544909080, 1.5023562946}}};
constexpr Matrix kTo709{{{1.6604910, -0.5876411, -0.0728499},
                         {-0.1245505, 1.1328999, -0.0083494},
                         {-0.0181508, -0.1005789, 1.1187297}}};
constexpr Matrix kToP3{{{1.3435783, -0.2821797, -0.0613986},
                        {-0.0652975, 1.0757879, -0.0104905},
                        {0.0028218, -0.0195985, 1.0167767}}};

Row times(const Matrix& rows, const Row& v) {
  Row out{};
  for (std::size_t i = 0; i < 3; ++i) out[i] = rows[i][0] * v[0] + rows[i][1] * v[1] + rows[i][2] * v[2];
  return out;
}

double least_channel(const Matrix& to, double hue, double chroma) {
  const double a = chroma * std::cos(hue);
  const double b = chroma * std::sin(hue);
  Row lms{1.0 + 0.3963377774 * a + 0.2158037573 * b, 1.0 - 0.1055613458 * a - 0.0638541728 * b,
          1.0 - 0.0894841775 * a - 1.2914855480 * b};
  for (double& root : lms) root = root * root * root;
  return std::ranges::min(times(to, times(kLmsTo2020, lms)));
}

// The chroma, for a lightness of 1, where the first channel reaches 0.
double edge(const Matrix& to, double hue) {
  constexpr double kStep = 0.02;
  double hi = kStep;
  while (hi < 2.0 && least_channel(to, hue, hi) > 0.0) hi += kStep;
  double lo = hi - kStep;
  for (int i = 0; i < 24; ++i) {
    const double middle = 0.5 * (lo + hi);
    (least_channel(to, hue, middle) > 0.0 ? lo : hi) = middle;
  }
  return lo;
}

std::array<float, kWideningHues> widening() {
  constexpr int kFine = 4;  // edges per value: every half degree
  constexpr int kEdges = kWideningHues * kFine;
  constexpr double kSpread = 10.0;  // of the average, in edges: 5 degrees
  constexpr int kReach = 40;
  std::array<double, kEdges> ratios{};
  for (int i = 0; i < kEdges; ++i) {
    const double hue = 2.0 * std::numbers::pi * i / kEdges;
    ratios.at(static_cast<std::size_t>(i)) = edge(kToP3, hue) / edge(kTo709, hue);
  }
  std::array<float, kWideningHues> out{};
  for (int i = 0; i < kWideningHues; ++i) {
    double sum = 0.0;
    double weights = 0.0;
    for (int k = -kReach; k <= kReach; ++k) {
      const double weight = std::exp(-k * k / (2.0 * kSpread * kSpread));
      sum += weight * ratios.at(static_cast<std::size_t>((i * kFine + k + kEdges) % kEdges));
      weights += weight;
    }
    out.at(static_cast<std::size_t>(i)) = static_cast<float>(sum / weights);
  }
  return out;
}

}  // namespace

const std::array<float, kWideningHues>& p3_widening() {
  static const std::array<float, kWideningHues> values = widening();
  return values;
}

}  // namespace kirari::render
