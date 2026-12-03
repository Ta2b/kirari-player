// Le choix du mélange du RIFE natif, en C++ pur (nets/rife/mix_choice.h).
#include "gpu/nvidia/nets/rife/mix_choice.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace kirari::gpu::cuda::rife_mix {

std::string piece_name(int piece) {
  return piece == 0 ? std::string("encodeur") : std::format("bloc {}", piece - 1);
}

std::vector<std::pair<std::size_t, std::size_t>> groups_of(bool motion) {
  if (motion) return {{0, 4}, {4, 5}};
  return {{0, 3}};
}

std::vector<double> group_peak(const std::vector<float>& want, std::size_t plane, bool motion) {
  std::vector<double> peak;
  for (const auto& [first, end] : groups_of(motion)) {
    double top = 1.0;
    for (std::size_t i = first * plane; i < end * plane; ++i)
      if (std::isfinite(want[i])) top = std::max(top, static_cast<double>(std::abs(want[i])));
    peak.push_back(top);
  }
  return peak;
}

std::vector<double> group_mse(const std::vector<float>& want, const std::vector<float>& got,
                              std::size_t plane, bool motion) {
  std::vector<double> mse;
  for (const auto& [first, end] : groups_of(motion)) {
    double sum = 0.0;
    for (std::size_t i = first * plane; i < end * plane && std::isfinite(sum); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
      sum = std::isfinite(got[i]) && std::isfinite(want[i]) ? sum + d * d
                                                            : std::numeric_limits<double>::infinity();
    }
    mse.push_back(sum / static_cast<double>((end - first) * plane));
  }
  return mse;
}

double db_of(double peak, double mse) {
  if (!std::isfinite(mse)) return -std::numeric_limits<double>::infinity();
  return mse == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak / mse);
}

double worst_db(const std::vector<double>& peak, const std::vector<double>& mse) {
  double worst = std::numeric_limits<double>::infinity();
  for (std::size_t g = 0; g < peak.size(); ++g) worst = std::min(worst, db_of(peak[g], mse[g]));
  return worst;
}

std::vector<double> group_db(const std::vector<float>& want, const std::vector<float>& got, std::size_t plane,
                             bool motion) {
  const std::vector<double> peak = group_peak(want, plane, motion);
  const std::vector<double> mse = group_mse(want, got, plane, motion);
  std::vector<double> db(peak.size());
  for (std::size_t g = 0; g < peak.size(); ++g) db[g] = db_of(peak[g], mse[g]);
  return db;
}

double worst_psnr(const std::vector<float>& want, const std::vector<float>& got, std::size_t plane,
                  bool motion) {
  return worst_db(group_peak(want, plane, motion), group_mse(want, got, plane, motion));
}

bool all_trt(const Options& options) {
  return std::ranges::all_of(options, [](int o) { return o == 0; });
}

}  // namespace kirari::gpu::cuda::rife_mix
