// Per-node parity, on the model of llama.cpp's test-backend-ops: each native kernel (SPAN, RIFE, warp,
// TemporalFix, GMFSS) is compared with its reference (CPU in double) by the same measure, the normalized
// squared error NMSE = Σ (got − want)² / Σ want², under a threshold specific to the node. The cases carry the
// [parity] tag: `kirari_backend_cuda_tests "[parity]"` runs them all on a CUDA machine, and the CTest test
// "parity: native nodes" does the same. Each measurement is also written to the test's log (INFO) and to the
// KIRARI_PARITE_REPORT report, one TSV row per node, to track the margins from one version to the next.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/worse.h"

namespace kirari::test {

struct NodeParity {
  double nmse = 0.0;
  double worst = 0.0;  // largest absolute difference
  // The NMSE of the worst piece of kLocalSpan contiguous values, relative to the tensor's mean energy (a dark
  // piece does not divide by almost nothing). A wrong tile, border or band dilutes in the global NMSE (a
  // wrong 8 × 8 block off by 0.44 passes the warp's 1e-2 threshold): this one sees them.
  double local_nmse = 0.0;
  std::size_t count = 0;
};

inline constexpr std::size_t kLocalSpan = 4096;

// The cap of the local NMSE, as a multiple of the node's global threshold. Measured on an RTX 4070 Ti (driver
// 620.85, ctest -L parite): the highest local NMSE is 0.29 of the global threshold (warp.poses.flot), 0.21
// for RIFE's X2 glue; 4 keeps more than ten times the margin and refuses a wrong tile that the tensor's mean
// diluted under the global threshold.
inline constexpr double kLocalFactor = 4.0;

template <typename A, typename B>
NodeParity node_parity(std::span<const A> got, std::span<const B> want) {
  REQUIRE(got.size() == want.size());
  NodeParity p{.count = got.size()};
  double error = 0.0;
  double energy = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double d = static_cast<double>(got[i]) - w;
    error += d * d;
    energy += w * w;
    p.worst = worse(p.worst, std::abs(d));
  }
  p.nmse = energy > 0.0 ? error / energy : error;
  const double mean_energy = got.empty() ? 0.0 : energy / static_cast<double>(got.size());
  for (std::size_t from = 0; from < got.size(); from += kLocalSpan) {
    const std::size_t to = std::min(got.size(), from + kLocalSpan);
    double local_error = 0.0;
    double local_energy = 0.0;
    for (std::size_t i = from; i < to; ++i) {
      const double w = static_cast<double>(want[i]);
      const double d = static_cast<double>(got[i]) - w;
      local_error += d * d;
      local_energy += std::max(w * w, mean_energy);
    }
    if (local_energy > 0.0) p.local_nmse = std::max(p.local_nmse, local_error / local_energy);
  }
  return p;
}

// The node passes if its NMSE stays under max_nmse and its local NMSE under kLocalFactor · max_nmse; the
// report row is written in every case.
template <typename A, typename B>
void check_node(const std::string& node, const std::vector<A>& got, const std::vector<B>& want,
                double max_nmse) {
  const NodeParity p = node_parity(std::span<const A>(got), std::span<const B>(want));
  INFO("parity " << node << ": NMSE " << p.nmse << " (threshold " << max_nmse << "), maximal deviation "
                 << p.worst << ", local NMSE " << p.local_nmse);
#ifdef KIRARI_PARITE_REPORT
  std::ofstream(KIRARI_PARITE_REPORT, std::ios::app)
      << node << '\t' << p.nmse << '\t' << max_nmse << '\t' << p.worst << '\t' << p.count << '\t'
      << p.local_nmse << '\n';
#endif
  CHECK(p.nmse <= max_nmse);
  CHECK(p.local_nmse <= kLocalFactor * max_nmse);
}

}  // namespace kirari::test
