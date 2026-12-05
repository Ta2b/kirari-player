// Mouvement d'ensemble du warp par le backend CUDA (pan_global et warp_pixel de warp.cu) contre
// kernels/ref ; puis l'essai KIRARI_AB_WARP_PAN_ONCE=1 (variable de banc), qui garde l'estimation de la paire
// d'un warp à l'autre : mêmes images au bit près, y compris après une image b réécrite. Sans GPU NVIDIA, le
// test se SKIP.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../kernels/warp_pan_test.h"
#include "backend_fixture.h"
#include "gpu/backend.h"
#include "kernels/ref/half.h"
#include "kernels/ref/warp.h"

namespace {

using namespace kirari;
using namespace kirari::test;

constexpr int kW = 64;
constexpr int kH = 48;

std::vector<float> planes_of(const kernels::RgbImage& image) {
  std::vector<float> v(static_cast<std::size_t>(3 * kW * kH));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < kH; ++y)
      for (int x = 0; x < kW; ++x)
        v[static_cast<std::size_t>((c * kH + y) * kW + x)] =
            image.planes[static_cast<std::size_t>(c)].at(x, y);
  return v;
}

// Trois warps sur la paire (a, b), puis b réécrite par le backend (write_tensor) et trois autres : les six
// sorties bout à bout.
std::vector<float> pan_sequence(bool once) {
  const BenchVariable variable("KIRARI_AB_WARP_PAN_ONCE", once ? "1" : "0");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto alloc = [&](std::int64_t c) {
    auto t = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, c, kH, kW}});
    REQUIRE(t);
    return std::move(*t);
  };
  auto ta = alloc(3);
  auto tb = alloc(3);
  auto out = alloc(3);
  auto tflow = alloc(4);
  auto tmask = alloc(1);
  upload(ta->tensor(), planes_of(pan_image(kW, kH, 0.0F, 0.0F)));
  upload(tb->tensor(), planes_of(pan_image(kW, kH, kPanDx, kPanDy)));
  upload(tflow->tensor(), std::vector<float>(static_cast<std::size_t>(4 * kW * kH), 0.0F));
  upload(tmask->tensor(), std::vector<float>(static_cast<std::size_t>(kW * kH), 0.5F));
  const kernels::ref::Motion motion = pan_motion(kW, kH, 0.0F, 0.0F, 0.0F, 0.0F);
  const gpu::Motion gm{
      .flow = tflow->tensor(), .mask = tmask->tensor(), .area = motion.area, .pan_lock = true};
  std::vector<float> outputs;
  const auto warps = [&] {
    for (const float t : {0.25F, 0.5F, 0.75F}) {
      REQUIRE(loaded.backend->kernels()->warp_blend(ta->tensor(), tb->tensor(), gm, t, out->tensor()));
      const auto got = download(out->tensor());
      outputs.insert(outputs.end(), got.begin(), got.end());
    }
  };
  warps();
  // Un autre décalage : une estimation gardée de la première paire se verrait.
  const std::vector<float> moved = planes_of(pan_image(kW, kH, -2.0F * kPanDx, 3.0F * kPanDy));
  std::vector<std::uint16_t> half(moved.size());
  for (std::size_t i = 0; i < moved.size(); ++i) half[i] = kernels::ref::float_to_half(moved[i]);
  REQUIRE(loaded.backend->kernels()->write_tensor(tb->tensor(), std::as_bytes(std::span(half))));
  warps();
  return outputs;
}

}  // namespace

TEST_CASE("Backend CUDA : warp avec le mouvement d'ensemble, contre la référence",
          "[backend_cuda][cuda][pan]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int w = 64;
  constexpr int h = 48;
  const auto q = [](float v) { return kernels::ref::half_to_float(kernels::ref::float_to_half(v)); };
  const auto planar = [&](const kernels::RgbImage& image) {
    std::vector<float> v(static_cast<std::size_t>(3 * w * h));
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x)
          v[static_cast<std::size_t>((c * h + y) * w + x)] =
              image.planes[static_cast<std::size_t>(c)].at(x, y);
      }
    }
    return v;
  };
  kernels::RgbImage a = pan_image(w, h, 0.0F, 0.0F);
  kernels::RgbImage b = pan_image(w, h, kPanDx, kPanDy);
  for (auto* image : {&a, &b}) {
    for (auto& plane : image->planes) std::ranges::transform(plane.data, plane.data.begin(), q);
  }
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto alloc = [&](std::int64_t c) {
    auto t = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, c, h, w}});
    REQUIRE(t);
    return std::move(*t);
  };
  auto ta = alloc(3);
  auto tb = alloc(3);
  auto out = alloc(3);
  auto tflow = alloc(4);
  auto tmask = alloc(1);
  upload(ta->tensor(), planar(a));
  upload(tb->tensor(), planar(b));
  for (const bool blind : {true, false}) {
    INFO("flot " << (blind ? "nul" : "exact"));
    // Flot nul (RIFE aveugle) ou égal au mouvement d'ensemble au milieu ; valeurs exactes en FP16.
    const float hx = blind ? 0.0F : q(kPanDx / 2);
    const float hy = blind ? 0.0F : q(kPanDy / 2);
    kernels::ref::Motion motion = pan_motion(w, h, -hx, -hy, hx, hy);
    motion.pan_lock = true;
    std::vector<float> flow(static_cast<std::size_t>(4 * w * h));
    for (int c = 0; c < 4; ++c)
      std::ranges::fill_n(flow.begin() + static_cast<std::ptrdiff_t>(c * w * h), w * h,
                          motion.flow[static_cast<std::size_t>(c)].at(0, 0));
    upload(tflow->tensor(), flow);
    upload(tmask->tensor(), std::vector<float>(static_cast<std::size_t>(w * h), 0.5F));
    // at_instant : le flot est celui de t (DistilDRBA, RIFE direct), le mouvement d'ensemble suit t.
    for (const bool at : {false, true}) {
      motion.at_instant = at;
      const gpu::Motion gm{.flow = tflow->tensor(),
                           .mask = tmask->tensor(),
                           .area = motion.area,
                           .pan_lock = true,
                           .at_instant = at};
      for (const float t : {0.5F, 0.25F, 0.75F}) {
        CAPTURE(at, t);
        REQUIRE(loaded.backend->kernels()->warp_blend(ta->tensor(), tb->tensor(), gm, t, out->tensor()));
        const auto got = download(out->tensor());
        const auto want = kernels::ref::warp_blend_at(a, b, motion, t);
        REQUIRE(want);
        double worst = 0.0;
        for (int c = 0; c < 3; ++c) {
          for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
              worst = std::max(
                  worst, static_cast<double>(std::fabs(want->planes[static_cast<std::size_t>(c)].at(x, y) -
                                                       got[static_cast<std::size_t>((c * h + y) * w + x)])));
            }
          }
        }
        CHECK(worst < 2e-3);
      }
    }
  }
}

TEST_CASE(
    "Backend CUDA : le mouvement d'ensemble gardé par paire rend les mêmes images que l'estimation à chaque "
    "warp",
    "[backend_cuda][cuda][pan]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const std::vector<float> each = pan_sequence(false);
  const std::vector<float> once = pan_sequence(true);
  REQUIRE(each.size() == once.size());
  // La seconde paire bouge autrement que la première : la comparaison voit une estimation périmée.
  const std::size_t half = each.size() / 2;
  CHECK_FALSE(std::equal(each.begin(), each.begin() + static_cast<std::ptrdiff_t>(half),
                         each.begin() + static_cast<std::ptrdiff_t>(half)));
  CHECK(each == once);
}
