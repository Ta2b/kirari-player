// Global motion of the warp by the CUDA backend (kernels/warp/pan.cu and warp.cu) against kernels/ref; then
// the estimate, kept from one warp of a pair to the next: the same images to the bit as a new estimate at
// each warp, including after an image b is rewritten. Without an NVIDIA GPU, the test SKIPs.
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

// Three warps on the pair (a, b), then b rewritten by the backend (write_tensor) and three more: the six
// outputs end to end. anew: a rewritten as it is before each warp, which drops the estimate.
std::vector<float> pan_sequence(bool anew) {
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
  const auto write = [&](gpu::TensorBuffer& tensor, const std::vector<float>& values) {
    std::vector<std::uint16_t> half(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) half[i] = kernels::ref::float_to_half(values[i]);
    REQUIRE(loaded.backend->kernels()->write_tensor(tensor.tensor(), std::as_bytes(std::span(half))));
  };
  const std::vector<float> first = planes_of(pan_image(kW, kH, 0.0F, 0.0F));
  write(*ta, first);
  write(*tb, planes_of(pan_image(kW, kH, kPanDx, kPanDy)));
  upload(tflow->tensor(), std::vector<float>(static_cast<std::size_t>(4 * kW * kH), 0.0F));
  upload(tmask->tensor(), std::vector<float>(static_cast<std::size_t>(kW * kH), 0.5F));
  const kernels::ref::Motion motion = pan_motion(kW, kH, 0.0F, 0.0F, 0.0F, 0.0F);
  const gpu::Motion gm{
      .flow = tflow->tensor(), .mask = tmask->tensor(), .area = motion.area, .pan_lock = true};
  std::vector<float> outputs;
  const auto warps = [&] {
    for (const float t : {0.25F, 0.5F, 0.75F}) {
      if (anew) write(*ta, first);
      REQUIRE(loaded.backend->kernels()->warp_blend(ta->tensor(), tb->tensor(), gm, t, out->tensor()));
      const auto got = download(out->tensor());
      outputs.insert(outputs.end(), got.begin(), got.end());
    }
  };
  warps();
  // Another shift: an estimate kept from the first pair would show.
  write(*tb, planes_of(pan_image(kW, kH, -2.0F * kPanDx, 3.0F * kPanDy)));
  warps();
  return outputs;
}

}  // namespace

TEST_CASE("CUDA backend: warp with the overall motion, against the reference",
          "[backend_cuda][cuda][pan][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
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
    INFO("flow " << (blind ? "zero" : "exact"));
    // Zero flow (blind RIFE) or equal to the global motion in the middle; exact values in FP16.
    const float hx = blind ? 0.0F : q(kPanDx / 2);
    const float hy = blind ? 0.0F : q(kPanDy / 2);
    kernels::ref::Motion motion = pan_motion(w, h, -hx, -hy, hx, hy);
    motion.pan_lock = true;
    std::vector<float> flow(static_cast<std::size_t>(4 * w * h));
    for (int c = 0; c < 4; ++c)
      std::ranges::fill_n(flow.begin() + static_cast<std::ptrdiff_t>(c * w * h), w * h,
                          motion.flow[static_cast<std::size_t>(c)].at(0, 0));
    upload(tflow->tensor(), flow_by_point(flow));
    upload(tmask->tensor(), std::vector<float>(static_cast<std::size_t>(w * h), 0.5F));
    // at_instant: the flow is t's (DistilDRBA, direct RIFE), the global motion follows t.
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
    "CUDA backend: the overall motion kept per pair renders the same frames as an estimate at each warp",
    "[backend_cuda][cuda][pan]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  const std::vector<float> each = pan_sequence(true);
  const std::vector<float> once = pan_sequence(false);
  REQUIRE(each.size() == once.size());
  // The second pair moves differently from the first: the comparison sees an expired estimate.
  const std::size_t half = each.size() / 2;
  CHECK_FALSE(std::equal(each.begin(), each.begin() + static_cast<std::ptrdiff_t>(half),
                         each.begin() + static_cast<std::ptrdiff_t>(half)));
  CHECK(each == once);
}
