// The KIRARI_AB_ORDERED_REDUCTIONS=1 trial (bench variable, trial_options.h): the pair measurement
// (pair_diff) and the grade analysis (frame_stats) replayed on the same input give the same bits from one run
// to the next, and only differ from the sums by atomics by a rounding: in double for the pair (relative 1e-12
// at most, expected around 1e-16), in float for the analysis (relative 1e-5 at most, expected around 1e-7).
// Without an NVIDIA GPU: SKIP.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/backend.h"
#include "kernels/spec/frame_stats.h"

namespace {

using namespace kirari;
using namespace kirari::test;
namespace k = kirari::kernels;

constexpr int kW = 1920, kH = 1080;

// A coloured gradient, with a grain that gives each block a different sum.
std::vector<float> picture(float phase) {
  std::vector<float> planes(static_cast<std::size_t>(3 * kW * kH));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < kH; ++y)
      for (int x = 0; x < kW; ++x) {
        const float grain = 0.01F * static_cast<float>((x * 13 + y * 7 + c * 5) % 11);
        planes[static_cast<std::size_t>((c * kH + y) * kW + x)] =
            0.4F + 0.3F * std::sin(0.013F * static_cast<float>(x) + phase + static_cast<float>(c)) +
            0.2F * static_cast<float>(y) / kH + grain;
      }
  return planes;
}

struct Measures {
  double scene = 0.0;
  std::array<float, 8> stats{};
};

Measures measure(gpu::Backend& backend, const gpu::Tensor& a, const gpu::Tensor& b) {
  gpu::KernelOps& ops = *backend.kernels();
  Measures m;
  const auto pair = ops.scores_start(a, b);
  REQUIRE(pair);
  const auto scores = ops.scores_take(*pair);
  REQUIRE(scores);
  m.scene = scores->scene_score;
  const auto ticket = ops.frame_stats_start(a, k::FrameTransfer::Sdr);
  REQUIRE(ticket);
  std::optional<k::FrameStats> got;
  for (int tries = 0; tries < 2000 && !got; ++tries) {
    auto taken = ops.frame_stats_take(*ticket);
    REQUIRE(taken);
    got = *taken;
    if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  REQUIRE(got);
  m.stats = {got->mean,     got->blue,     got->chroma,   got->apl_nits, got->maxrgb_mean_nits,
             got->zones[0], got->zones[5], got->zones[15]};
  return m;
}

std::vector<Measures> runs(bool ordered, int count) {
  const BenchVariable variable("KIRARI_AB_ORDERED_REDUCTIONS", ordered ? "1" : "0");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto a = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, kH, kW}});
  auto b = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, kH, kW}});
  REQUIRE(a);
  REQUIRE(b);
  upload((*a)->tensor(), picture(0.0F));
  upload((*b)->tensor(), picture(0.3F));
  std::vector<Measures> out;
  for (int i = 0; i < count; ++i) out.push_back(measure(*loaded.backend, (*a)->tensor(), (*b)->tensor()));
  return out;
}

bool same_bits(const Measures& x, const Measures& y) {
  return std::memcmp(&x.scene, &y.scene, sizeof(double)) == 0 &&
         std::memcmp(x.stats.data(), y.stats.data(), sizeof(float) * x.stats.size()) == 0;
}

}  // namespace

TEST_CASE("Backend CUDA : les réductions à ordre fixe rejouent la paire et l'analyse au bit près",
          "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const std::vector<Measures> ordered = runs(true, 8);
  for (const Measures& m : ordered) CHECK(same_bits(m, ordered.front()));
  const std::vector<Measures> atomic = runs(false, 1);
  const Measures& o = ordered.front();
  const Measures& a = atomic.front();
  REQUIRE(a.scene > 0.0);
  INFO("score de scène : " << a.scene << " par atomiques, " << o.scene << " à ordre fixe");
  CHECK(std::abs(o.scene - a.scene) <= 1e-12 * a.scene);
  for (std::size_t i = 0; i < o.stats.size(); ++i) {
    INFO("mesure " << i << " : " << a.stats[i] << " contre " << o.stats[i]);
    CHECK(std::abs(o.stats[i] - a.stats[i]) <= 1e-5F * std::max(std::abs(a.stats[i]), 1e-3F));
  }
}
