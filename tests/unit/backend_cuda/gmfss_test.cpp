// GMFSS Fortuna Union under CUDA against kernels/ref: the splats that fill the inputs of the GridNet
// (gpu/nvidia/nets/gmfss/splat.h), and the pair's input (gpu/kernel_ops.h), on its grid with coverage, at the
// work size. Without an NVIDIA GPU, the test SKIPs.
#include "kernels/ref/gmfss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/worse.h"
#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmfss/splat.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tolerance.h"
#include "node_parity.h"

namespace {

using namespace kirari;
using namespace kirari::test;
namespace k = kirari::kernels;
namespace cuda = kirari::gpu::cuda;
using cuda::DeviceBuffer;
using cuda::splat::GridInputs;
using cuda::splat::kLevels;

// Planes in [lo, hi], already rounded to FP16 as the tensor keeps them.
std::vector<k::PlaneF> planes(int count, int seed, float lo, float hi, int w, int h) {
  std::vector<k::PlaneF> out;
  for (int c = 0; c < count; ++c) {
    k::PlaneF plane(w, h);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float u = 0.5F + 0.5F * std::sin(0.37F * static_cast<float>(x + seed * 7 + c * 3) +
                                               0.23F * static_cast<float>(y - seed));
        plane.at(x, y) = k::ref::half_to_float(k::ref::float_to_half(lo + (hi - lo) * u));
      }
    }
    out.push_back(std::move(plane));
  }
  return out;
}

std::vector<float> flat(const std::vector<k::PlaneF>& planes) {
  std::vector<float> out;
  for (const k::PlaneF& plane : planes) out.insert(out.end(), plane.data.begin(), plane.data.end());
  return out;
}

// Parity threshold of the splats against the CPU reference (node_parity.h).
constexpr double kGmfssNmse = 5e-7;  // measured at most 3.4e-8 (RTX 4070 Ti)

float worst_of(const std::vector<float>& got, const std::vector<float>& expected) {
  REQUIRE(got.size() == expected.size());
  float worst = 0.0F;
  for (std::size_t i = 0; i < got.size(); ++i) worst = worse(worst, std::fabs(got[i] - expected[i]));
  return worst;
}

// --- Splats ---

constexpr int kW = 44, kH = 24;  // of the fusion, and its half and its quarter: no whole number of blocks
constexpr std::array<int, kLevels> kChannels{32, 64, 32};  // of a side

Values values_of(const std::vector<k::PlaneF>& planes) {
  Values out(planes[0].height, planes[0].width, static_cast<int>(planes.size()));
  for (int c = 0; c < out.channels; ++c)
    for (int y = 0; y < out.height; ++y)
      for (int x = 0; x < out.width; ++x)
        out.at(y, x, c) = static_cast<double>(planes[static_cast<std::size_t>(c)].at(x, y));
  return out;
}

struct OnCard {
  DeviceBuffer memory;
  OnCard(const std::vector<k::PlaneF>& planes, Layout layout) {
    const std::vector<std::uint16_t> halves =
        packed(values_of(planes), layout, static_cast<int>(planes.size()));
    REQUIRE(memory.upload(halves.data(), halves.size() * sizeof(halves[0])) == cudaSuccess);
  }
  const void* data() const { return memory.as<void>(); }
};

// What a side pushes at each level, and where: on the host, then on the card.
struct Pushed {
  std::vector<k::PlaneF> image;
  std::array<std::vector<k::PlaneF>, kLevels> features;
  std::array<k::ref::SplatMotion, kLevels> motions;
};
struct PushedOnCard {
  OnCard image;
  std::vector<OnCard> features, motions;

  explicit PushedOnCard(const Pushed& from) : image(from.image, Layout::kPlanes) {
    for (const auto& planes : from.features) features.emplace_back(planes, Layout::kGroups);
    for (const auto& motion : from.motions)
      motions.emplace_back(std::vector<k::PlaneF>(motion.planes.begin(), motion.planes.end()),
                           Layout::kPlanes);
  }
  cuda::splat::Side side() const {
    cuda::splat::Side out{.image = image.data()};
    for (std::size_t l = 0; l < kLevels; ++l)
      out.features[l] = features[l].data(), out.motions[l] = motions[l].data();
    return out;
  }
};

// flow(x, y, w, h): where a pixel of a level goes, for an instant of 1.
template <class Flow>
Pushed pushed(int seed, Flow&& flow) {
  Pushed out;
  out.image = planes(k::kGmfssImagePlanes, seed, 0.F, 1.F, kW, kH);
  for (int l = 0; l < kLevels; ++l) {
    const int w = kW >> l, h = kH >> l;
    const auto level = static_cast<std::size_t>(l);
    out.features[level] = planes(kChannels[level], seed + 2 * l + 1, -1.F, 1.F, w, h);
    k::PlaneF fx(w, h), fy(w, h);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const std::array<float, 2> to = flow(x, y, w, h);
        fx.at(x, y) = k::ref::half_to_float(k::ref::float_to_half(to[0]));
        fy.at(x, y) = k::ref::half_to_float(k::ref::float_to_half(to[1]));
      }
    // Beyond the limit too, which the weights stop at.
    const std::vector<k::PlaneF> metric =
        planes(1, seed + 2 * l + 2, -1.1F * k::kGmfssMetricLimit, 1.1F * k::kGmfssMetricLimit, w, h);
    out.motions[level] = {{fx, fy, metric[0]}};
  }
  return out;
}

// The inputs of the GridNet as they lie on the card: the first by pixels, the others by groups of eight.
cuda::resident::Tensor shape_of(int input, int rows) {
  const int level = std::max(input - 1, 0);
  return {.height = rows,
          .width = kW >> level,
          .channels = input == 0 ? 16 : 2 * kChannels[static_cast<std::size_t>(level)],
          .form = input == 0 ? cuda::resident::Form::kPixels : cuda::resident::Form::kGroups};
}
std::size_t size_of(const cuda::resident::Tensor& t) {
  return static_cast<std::size_t>(t.height) * static_cast<std::size_t>(t.width) *
         static_cast<std::size_t>(t.channels);
}
std::vector<std::uint16_t> read(const DeviceBuffer& memory, std::size_t halves) {
  std::vector<std::uint16_t> out(halves);
  REQUIRE(cudaMemcpy(out.data(), memory.as<void>(), halves * sizeof(out[0]), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  return out;
}
Layout layout_of(int input) {
  return input == 0 ? Layout::kPixels : Layout::kGroups;
}

// The input `input`, whole.
Values filled(const GridInputs& inputs, int input, const std::array<cuda::splat::Side, 2>& sides) {
  const cuda::resident::Tensor shape = shape_of(input, kH >> std::max(input - 1, 0));
  DeviceBuffer out;
  REQUIRE(out.allocate(size_of(shape) * sizeof(std::uint16_t)) == cudaSuccess);
  const auto from = [&](const cuda::splat::Side& side) {
    return input == 0 ? side.image : side.features[static_cast<std::size_t>(input - 1)];
  };
  inputs.fill(nullptr, input, from(sides[0]), from(sides[1]), cuda::resident::whole(shape, out.as<void>()),
              {.from = 0, .to = shape.height});
  REQUIRE(cudaGetLastError() == cudaSuccess);
  return unpacked(read(out, size_of(shape)), layout_of(input), shape.height, shape.width, shape.channels);
}
// The same by bands of eight rows, in a ring that holds one.
Values filled_by_bands(const GridInputs& inputs, int input, const std::array<cuda::splat::Side, 2>& sides) {
  constexpr int kBand = 8;
  const int height = kH >> std::max(input - 1, 0);
  const cuda::resident::Tensor shape = shape_of(input, kBand);
  DeviceBuffer ring;
  REQUIRE(ring.allocate(size_of(shape) * sizeof(std::uint16_t)) == cudaSuccess);
  const auto from = [&](const cuda::splat::Side& side) {
    return input == 0 ? side.image : side.features[static_cast<std::size_t>(input - 1)];
  };
  Values out(height, shape.width, shape.channels);
  for (int y = 0; y < height; y += kBand) {
    const int rows = std::min(kBand, height - y);
    cuda::resident::Place place = cuda::resident::whole(shape, ring.as<void>());
    place.ring.origin = y;
    inputs.fill(nullptr, input, from(sides[0]), from(sides[1]), place, {.from = y, .to = y + rows});
    REQUIRE(cudaGetLastError() == cudaSuccess);
    const Values band =
        unpacked(read(ring, size_of(shape)), layout_of(input), kBand, shape.width, shape.channels);
    std::copy_n(band.v.begin(), band.place(rows, 0, 0),
                out.v.begin() + static_cast<std::ptrdiff_t>(out.place(y, 0, 0)));
  }
  return out;
}

std::vector<float> channels(const Values& t, int first, int count) {
  std::vector<float> out;
  for (int c = first; c < first + count; ++c)
    for (int y = 0; y < t.height; ++y)
      for (int x = 0; x < t.width; ++x) out.push_back(static_cast<float>(t.at(y, x, c)));
  return out;
}

}  // namespace

TEST_CASE("GMFSS: what both sides push to the inputs of the GridNet, against the reference",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  using To = std::array<float, 2>;
  const auto wave = [](float lo, float hi) {
    return [lo, hi](int x, int y, int /*w*/, int /*h*/) {
      const auto u = [&](float phase) {
        return lo + (hi - lo) * (.5F + .5F * std::sin(.37F * static_cast<float>(x) +
                                                      .23F * static_cast<float>(y) + phase));
      };
      return To{u(0.F), u(1.7F)};
    };
  };
  // Towards the middle, by so much of the way: many sources per pixel.
  const auto shrink = [](float part) {
    return [part](int x, int y, int w, int h) {
      return To{part * (static_cast<float>(w / 2) - static_cast<float>(x)),
                part * (static_cast<float>(h / 2) - static_cast<float>(y))};
    };
  };
  const auto judge = [](const std::string& name, const Pushed& a, const Pushed& b, float t) {
    CAPTURE(name, t);
    std::string error;
    const auto inputs = GridInputs::create(kH, kW, kChannels, error);
    INFO(error);
    REQUIRE(inputs != nullptr);
    const PushedOnCard first(a), second(b);
    const std::array sides{first.side(), second.side()};
    REQUIRE(inputs->index(nullptr, sides, t) == cudaSuccess);

    std::uint16_t instant = 0;
    REQUIRE(cudaMemcpy(&instant, inputs->instant(), sizeof(instant), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(instant == k::ref::float_to_half(t));
    const std::vector<k::PlaneF> middle = planes(k::kGmfssImagePlanes, 99, 0.F, 1.F, kW, kH);
    const std::vector<std::uint16_t> halves =
        packed(values_of(middle), Layout::kPlanes, k::kGmfssImagePlanes);
    REQUIRE(cudaMemcpy(inputs->middle(), halves.data(), halves.size() * sizeof(halves[0]),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    for (int input = 0; input <= kLevels; ++input) {
      CAPTURE(input);
      const auto level = static_cast<std::size_t>(std::max(input - 1, 0));
      const Values got = filled(*inputs, input, sides);
      const int count = input == 0 ? k::kGmfssImagePlanes : kChannels[level];
      for (int side = 0; side < 2; ++side) {
        CAPTURE(side);
        const Pushed& from = side == 0 ? a : b;
        const auto want = k::ref::soft_splat(input == 0 ? from.image : from.features[level],
                                             from.motions[level], k::gmfss_side_time(side, t));
        REQUIRE(want);
        const std::vector<float> mine = channels(got, side * (input == 0 ? 6 : count), count);
        // The order of the additions, then the rounding to a half.
        CHECK(worst_of(mine, flat(*want)) <= k::tolerance::kRgbF16);
        check_node("gmfss.splat." + name, mine, flat(*want), kGmfssNmse);
      }
      if (input == 0) {
        CHECK(channels(got, 3, k::kGmfssImagePlanes) == flat(middle));
        CHECK(channels(got, 9, 7) == std::vector<float>(static_cast<std::size_t>(7 * kW * kH), 0.F));
      }
      // The order of the contributions to a pixel changes from a launch to another, not the sums' rounding
      // to a half by more than its last bit.
      CHECK(worst_of(channels(filled_by_bands(*inputs, input, sides), 0, got.channels),
                     channels(got, 0, got.channels)) == 0.F);
    }
  };
  // ±6 pixels; then far, partly out of the image; then dozens of sources to a pixel, and hundreds.
  judge("near", pushed(10, wave(-6.F, 6.F)), pushed(30, wave(-6.F, 6.F)), .3F);
  judge("far", pushed(11, wave(-14.F, 22.F)), pushed(31, wave(-60.F, 9.F)), .75F);
  judge("dense", pushed(12, shrink(.8F)), pushed(32, shrink(.9F)), .5F);
  judge("crowd", pushed(13, shrink(2.F)), pushed(33, shrink(1.9F)), .5F);
  judge("still", pushed(14, shrink(0.F)), pushed(34, shrink(1.F)), 0.F);
}

TEST_CASE("GMFSS: a grid that the index of the splats does not hold is refused",
          "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::string error;
  CHECK(GridInputs::create(kH + 2, kW, kChannels, error) == nullptr);  // its quarter is not whole
  CHECK_FALSE(error.empty());
  CHECK(GridInputs::create(kH, kW, {32, 24, 32}, error) == nullptr);
  CHECK(GridInputs::create(1 << 14, 1 << 14, kChannels, error) == nullptr);
}

TEST_CASE("CUDA backend: the input of the GMFSS pair, a then b in their window, edges copied",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  gpu::KernelOps& ops = *loaded.backend->kernels();
  constexpr int w = 50;
  constexpr int h = 30;
  const k::RifeGeometry g = k::rife_geometry(w, h, k::kGmfssAlign);
  auto a = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto b = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto frames = loaded.backend->alloc_tensor(
      gpu::TensorType::F16, {.dims = {1, k::kGmfssFramePlanes, g.padded_height, g.padded_width}});
  REQUIRE((a && b && frames));
  const std::vector<k::PlaneF> pa = planes(3, 1, 0.0F, 1.0F, w, h);
  const std::vector<k::PlaneF> pb = planes(3, 2, 0.0F, 1.0F, w, h);
  upload((*a)->tensor(), flat(pa));
  upload((*b)->tensor(), flat(pb));
  REQUIRE(ops.gmfss_frames((*a)->tensor(), (*b)->tensor(), (*frames)->tensor()));
  const std::vector<float> got = download((*frames)->tensor());
  const std::size_t plane =
      static_cast<std::size_t>(g.padded_width) * static_cast<std::size_t>(g.padded_height);
  for (int c = 0; c < k::kGmfssFramePlanes; ++c) {
    const k::PlaneF& source = c < 3 ? pa[static_cast<std::size_t>(c)] : pb[static_cast<std::size_t>(c - 3)];
    for (int y = 0; y < g.padded_height; ++y) {
      for (int x = 0; x < g.padded_width; ++x) {
        // The border copies the image's nearest pixel.
        const float want = source.at(std::clamp(x - g.left, 0, w - 1), std::clamp(y - g.top, 0, h - 1));
        const float value = got[static_cast<std::size_t>(c) * plane +
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(g.padded_width) +
                                static_cast<std::size_t>(x)];
        if (value != want)
          FAIL_CHECK("plane " << c << " (" << x << ", " << y << "): " << value << " instead of " << want);
      }
    }
  }
  const auto odd = ops.gmfss_frames((*a)->tensor(), (*frames)->tensor(), (*frames)->tensor());
  REQUIRE_FALSE(odd);
  CHECK(odd.error().code == RefusalCode::ShapeInvalid);
}
