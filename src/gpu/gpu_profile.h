// The GPU profile of a playback: each stage measured by the backend (event pairs on its stream), summed up as
// a number of measurements, total, median and 95th percentile. Pure, without CUDA: the backend fills it
// (KernelOps::gpu_profile), the player writes it into <stats>.gpu.tsv and into the bench measurement.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kirari::gpu {

struct GpuStageSummary {
  std::string name;
  std::size_t count = 0;
  double total_ms = 0.0;
  double median_ms = 0.0;
  double p95_ms = 0.0;
  friend bool operator==(const GpuStageSummary&, const GpuStageSummary&) = default;
};

// Median of sorted measurements: the mean of the two middle ones for an even count; 0 without a measurement.
inline double sorted_median(std::span<const float> sorted) {
  const std::size_t n = sorted.size();
  if (n == 0) return 0.0;
  if (n % 2 == 1) return sorted[n / 2];
  return (static_cast<double>(sorted[(n / 2) - 1]) + static_cast<double>(sorted[n / 2])) / 2.0;
}

// The 95th percentile of sorted measurements, at the nearest rank (ceil(0.95 n), counted from 1): 95 for
// 1..100, and not the maximum of every sample of fewer than 20; 0 without a measurement.
inline double sorted_p95(std::span<const float> sorted) {
  const std::size_t n = sorted.size();
  if (n == 0) return 0.0;
  const std::size_t rank = ((n * 95) + 99) / 100;  // ceil(0.95 n), at least 1
  return sorted[rank - 1];
}

// The summary of measurements in milliseconds (in any order); empty: count 0. A measurement that is not
// finite (event read back wrongly) is discarded: it would make the sort undefined.
inline GpuStageSummary summarize(std::string name, std::vector<float> samples_ms) {
  std::erase_if(samples_ms, [](float ms) { return !std::isfinite(ms); });
  GpuStageSummary out{.name = std::move(name), .count = samples_ms.size()};
  if (samples_ms.empty()) return out;
  std::ranges::sort(samples_ms);
  out.total_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
  out.median_ms = sorted_median(samples_ms);
  out.p95_ms = sorted_p95(samples_ms);
  return out;
}

inline constexpr std::string_view kGpuProfileHeader = "etape\tmesures\ttotal_ms\tmediane_ms\tp95_ms\n";

// <stats>.gpu.tsv: one line per stage, after the header.
inline std::string gpu_profile_tsv(std::span<const GpuStageSummary> stages) {
  std::string out(kGpuProfileHeader);
  for (const GpuStageSummary& s : stages)
    out +=
        std::format("{}\t{}\t{:.3f}\t{:.3f}\t{:.3f}\n", s.name, s.count, s.total_ms, s.median_ms, s.p95_ms);
  return out;
}

}  // namespace kirari::gpu
