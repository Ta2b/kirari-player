// The encoder that RIFE, DistilDRBA and TemporalFix share on CUDA (kernels/conv/encoder.cuh), without a
// model: random weights and images, against the four layers in double (conv_reference.h). The sizes: a few
// pixels, strips that are not whole, enough rows for a block to stay in its loop. Around the image, and
// between the texels that the encoder writes, the card holds what must not count: NaN there, words to find
// again here.
#include "gpu/nvidia/nets/rife/encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/tfix/encoder.h"
#include "interpolation_rig.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;
namespace rife = gpu::cuda::rife;
namespace tfix = gpu::cuda::tfix;

// The largest NMSE of an encoding: its sums are in f16 (docs/engines.md).
constexpr double kEncoding = 4e-6;

struct Size {
  int height, width;
};
// Of an encoding, all even.
constexpr std::array<Size, 7> kSizes{
    {{2, 2}, {2, 250}, {6, 240}, {4, 242}, {96, 352}, {62, 726}, {160, 1200}}};

// --- The layers ---

struct Net {
  std::vector<onnx::GmfssGridConv> convs;
  std::vector<cuda::RifeNativeConv> layers;
};
// The three common layers, then the network's own.
Net network(Draw& draw, const onnx::GmfssGridConv& last) {
  Net net{.convs = {draw.conv(3, 16, 2, false, 1.F, kSlope), draw.conv(16, 16, 1, false, 1.F, kSlope),
                    draw.conv(16, 16, 1, false, 1.F, kSlope), last},
          .layers = {}};
  std::ranges::transform(net.convs, std::back_inserter(net.layers), native);
  return net;
}
Values encoded(const Net& net, const Values& image) {
  Values v = image;
  for (const onnx::GmfssGridConv& conv : net.convs) v = convolved(conv, v, nullptr);
  return v;
}

// --- The images ---

// Around [0, 1], a little out of it: the colours kept are clamped, the encoding is not.
Values some_image(Draw& draw, int height, int width) {
  Values image = draw.values(height, width, 3, .55F);
  for (double& v : image.v) v = as_half(v + .5);
  return image;
}
// by times smaller: the mean of the four pixels around the centre of each square.
Values reduced(const Values& image, int by) {
  if (by == 1) return image;
  Values out(image.height / by, image.width / by, image.channels);
  const int first = by / 2 - 1;
  for (int y = 0; y < out.height; ++y)
    for (int x = 0; x < out.width; ++x)
      for (int c = 0; c < out.channels; ++c) {
        const int i = by * y + first, j = by * x + first;
        out.at(y, x, c) =
            (image.at(i, j, c) + image.at(i, j + 1, c) + image.at(i + 1, j, c) + image.at(i + 1, j + 1, c)) /
            4.;
      }
  return out;
}
Values in_halves(Values values) {
  std::ranges::transform(values.v, values.v.begin(), as_half);
  return values;
}

// An image on the card, by planes of halves, between two rows of NaN.
class Guarded {
 public:
  explicit Guarded(const Values& image) : around_(4096), card_(2 * (image.v.size() + 2 * around_)) {
    std::vector<std::uint16_t> halves(image.v.size() + 2 * around_, 0x7e00U);
    std::ranges::copy(packed(image, Layout::kPlanes, image.channels),
                      halves.begin() + static_cast<std::ptrdiff_t>(around_));
    send(card_.get(), halves);
  }
  const std::uint16_t* get() const { return static_cast<const std::uint16_t*>(card_.get()) + around_; }

 private:
  std::size_t around_;  // halves
  Device card_;
};

// --- What the encoder writes ---

// The area that the images of texels are in, one after the other, filled with a word to find again.
class Written {
 public:
  explicit Written(std::size_t words) : words_(words + kAround, kUntouched), card_(words_.size() * 4) {
    send(card_.get(), words_);
  }

  // The place of `images` images, `stride` words from one to the next.
  std::uint32_t* place(std::size_t stride, int images = 1) {
    std::uint32_t* const at = static_cast<std::uint32_t*>(card_.get()) + next_;
    next_ += stride * static_cast<std::size_t>(images);
    REQUIRE(next_ + kAround / 2 <= words_.size());
    return at;
  }
  // Once the device is done.
  void fetch() { words_ = read<std::uint32_t>(card_.get(), words_.size()); }

  // The halves of the points of an image, `depth` words each, in rows of `row` words.
  std::vector<double> halves(const std::uint32_t* from, int height, int width, int depth, int row) {
    std::vector<double> planes(static_cast<std::size_t>(2 * depth * height * width));
    each(from, height, width, depth, row, [&](std::size_t i, int d, std::uint32_t word) {
      const std::array<std::uint16_t, 2> two{static_cast<std::uint16_t>(word),
                                             static_cast<std::uint16_t>(word >> 16U)};
      const Values values = unpacked(two, Layout::kPixels, 1, 1, 2);
      for (std::size_t c = 0; c < 2; ++c)
        planes[(2 * static_cast<std::size_t>(d) + c) * static_cast<std::size_t>(height * width) + i] =
            values.v[c];
    });
    return planes;
  }
  // How far the colours of an image are from these ones, brought into [0, 1], in levels.
  double colours_apart(const std::uint32_t* from, const Values& want) {
    double most = 0.;
    each(from, want.height, want.width, 1, cuda::texel_row(want.width),
         [&](std::size_t i, int, std::uint32_t word) {
           for (std::size_t c = 0; c < 3; ++c)
             most = std::max(most, std::abs(static_cast<double>(word >> (10U * c) & 1023U) -
                                            1023. * std::clamp(want.v[3 * i + c], 0., 1.)));
         });
    return most;
  }
  // Whether the rest is as it was: what was read above no longer counts.
  bool untouched() const {
    return std::ranges::all_of(words_, [](std::uint32_t word) { return word == kUntouched; });
  }

 private:
  static constexpr std::uint32_t kUntouched = 0x7e017e01U;  // two NaN
  static constexpr std::size_t kAround = 1024;

  template <class Use>
  void each(const std::uint32_t* from, int height, int width, int depth, int row, const Use& use) {
    const auto first = static_cast<std::size_t>(from - static_cast<const std::uint32_t*>(card_.get()));
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        for (int d = 0; d < depth; ++d) {
          std::uint32_t& word = words_[first + static_cast<std::size_t>(y * row + x * depth + d)];
          use(static_cast<std::size_t>(y * width + x), d, std::exchange(word, kUntouched));
        }
  }

  std::vector<std::uint32_t> words_;
  Device card_;
  std::size_t next_ = kAround / 2;
};

// --- RIFE and DistilDRBA ---

// An image where it is in what the network reads, zeros around it.
Values surrounded(const Values& image, const kernels::Window& at, int height, int width) {
  Values whole(height, width, image.channels);
  for (int y = 0; y < image.height; ++y)
    for (int x = 0; x < image.width; ++x)
      for (int c = 0; c < image.channels; ++c) whole.at(at.y + y, at.x + x, c) = image.at(y, x, c);
  return whole;
}

// reduce: how many times what the network reads is larger than the encoding, 1 for RIFE. place: of the image
// in it, all of it by default.
void check_rife(int reduce, const Size& size, std::uint32_t seed, std::optional<kernels::Window> place = {}) {
  const auto [height, width] = size;
  const kernels::Window at =
      place.value_or(kernels::Window{.x = 0, .y = 0, .width = reduce * width, .height = reduce * height});
  INFO(std::format("{}x{}, reduced by {}, image {}x{} at {}, {}", width, height, reduce, at.width, at.height,
                   at.x, at.y));
  const int pairs = reduce == 1 ? 2 : 8, sizes = reduce == 1 ? 1 : 3;
  Draw draw(seed);
  const Net net = network(draw, draw.conv(16, 2 * pairs, 2, true));
  const Values image = some_image(draw, at.height, at.width);
  const Values whole = surrounded(image, at, reduce * height, reduce * width);
  cudaError_t error = cudaSuccess;
  const auto encoder = rife::Encoder::create(net.layers, height, width, reduce, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(encoder != nullptr);

  const Guarded from(image);
  const Device workspace(static_cast<std::size_t>(std::max<std::int64_t>(encoder->workspace_bytes(), 4)));
  const auto stride = [&](int by) { return cuda::Textures::stride(height / by, width / by); };
  Written area(static_cast<std::size_t>(pairs + 1) * (stride(1) + stride(2)) + stride(4));
  rife::Encoded to{};
  for (int i = 0; i < sizes; ++i) to.colours[i] = area.place(stride(1 << i));
  for (int i = 0; i < (reduce == 1 ? 1 : 2); ++i) to.pairs[i] = area.place(stride(1 << i), pairs);
  REQUIRE(encoder->run(nullptr, {.planes = from.get(), .window = at}, to, workspace.get()) == cudaSuccess);
  area.fetch();

  for (int i = 0; i < sizes; ++i)
    CHECK(area.colours_apart(to.colours[i], reduced(whole, reduce << i)) <= .5001);
  Values want = encoded(net, reduce == 1 ? whole : in_halves(reduced(whole, reduce)));
  for (int i = 0; i < (reduce == 1 ? 1 : 2); ++i) {
    if (i == 1) want = reduced(want, 2);
    std::vector<double> got;
    for (int k = 0; k < pairs; ++k)
      std::ranges::copy(area.halves(to.pairs[i] + static_cast<std::size_t>(k) * stride(1 << i), want.height,
                                    want.width, 1, cuda::texel_row(want.width)),
                        std::back_inserter(got));
    check_node(std::format("encoder.{}.{}", reduce == 1 ? "rife" : "drba", i == 0 ? "whole" : "half"), got,
               by_planes(want), kEncoding);
  }
  CHECK(area.untouched());
}

// --- TemporalFix ---

// half: the frame is twice as large as the image of the network. size: of this one.
void check_tfix(bool half, const Size& size, std::uint32_t seed) {
  INFO(std::format("{}x{}{}", size.width, size.height, half ? ", half of the frame" : ""));
  const auto [height, width] = size;
  Draw draw(seed);
  const Net net = network(draw, draw.conv(16, 4));
  const int scale = half ? 2 : 1;
  const Values frame = some_image(draw, scale * height, scale * width);
  cudaError_t error = cudaSuccess;
  const auto encoder = tfix::Encoder::create(net.layers, height, width, half, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(encoder != nullptr);

  const Guarded from(frame);
  const std::size_t texels = cuda::Textures::stride(height, width);
  Written area(texels + static_cast<std::size_t>(encoder->encoded_bytes()) / 4);
  std::uint32_t* const colours = area.place(texels);
  std::uint32_t* const points = area.place(static_cast<std::size_t>(encoder->encoded_bytes()) / 4);
  REQUIRE(encoder->run(nullptr, from.get(), colours, points) == cudaSuccess);
  area.fetch();

  const Values image = reduced(frame, scale);
  CHECK(area.colours_apart(colours, image) <= .5001);
  const Values want = encoded(net, half ? in_halves(image) : image);
  check_node(half ? "encoder.tfix.half" : "encoder.tfix.whole",
             area.halves(points, want.height, want.width, 2, 2 * want.width), by_planes(want), kEncoding);
  CHECK(area.untouched());
}

}  // namespace

TEST_CASE("Encoder: RIFE's follows the double-precision reference", "[backend_cuda][cuda][encoder][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::uint32_t seed = 1;
  for (const Size& size : kSizes) check_rife(1, size, seed++);
  check_rife(1, {.height = 64, .width = 128}, seed++,
             kernels::Window{.x = 2, .y = 2, .width = 124, .height = 60});
  check_rife(1, {.height = 160, .width = 1200}, seed++,
             kernels::Window{.x = 0, .y = 4, .width = 1200, .height = 152});
  check_rife(1, {.height = 64, .width = 768}, seed++,
             kernels::Window{.x = 26, .y = 14, .width = 714, .height = 34});
}

TEST_CASE("Encoder: DistilDRBA's follows the double-precision reference",
          "[backend_cuda][cuda][encoder][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_rife(4, {.height = 4, .width = 4}, 1);
  check_rife(4, {.height = 48, .width = 88}, 2);
  check_rife(4, {.height = 68, .width = 244}, 3);
  check_rife(4, {.height = 272, .width = 480}, 4);
  check_rife(8, {.height = 32, .width = 64}, 5);
  // The four pixels of a mean are on both sides of an edge.
  check_rife(4, {.height = 68, .width = 244}, 6,
             kernels::Window{.x = 6, .y = 2, .width = 962, .height = 268});
  check_rife(4, {.height = 272, .width = 480}, 7,
             kernels::Window{.x = 0, .y = 4, .width = 1920, .height = 1080});
  check_rife(8, {.height = 32, .width = 64}, 8, kernels::Window{.x = 4, .y = 4, .width = 502, .height = 246});
}

TEST_CASE("Encoder: TemporalFix's follows the double-precision reference",
          "[backend_cuda][cuda][encoder][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::uint32_t seed = 1;
  for (const bool half : {false, true})
    for (const Size& size : kSizes) check_tfix(half, size, seed++);
}

TEST_CASE("Encoder: other layers and sizes are refused", "[backend_cuda][cuda][encoder]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Draw draw(1);
  const auto four = network(draw, draw.conv(16, 4, 2, true)).layers,
             sixteen = network(draw, draw.conv(16, 16, 2, true)).layers,
             flat = network(draw, draw.conv(16, 4)).layers;
  cudaError_t error = cudaSuccess;
  const auto refused = [&](const auto& encoder) {
    return encoder == nullptr && std::exchange(error, cudaSuccess) == cudaErrorInvalidValue;
  };
  CHECK(refused(rife::Encoder::create(sixteen, 64, 64, 1, nullptr, error)));
  CHECK(refused(rife::Encoder::create(four, 64, 64, 4, nullptr, error)));
  CHECK(refused(rife::Encoder::create(flat, 64, 64, 1, nullptr, error)));
  CHECK(refused(rife::Encoder::create(sixteen, 64, 64, 2, nullptr, error)));  // the four pixels would leave
  CHECK(refused(rife::Encoder::create(sixteen, 64, 66, 4, nullptr, error)));  // the smallest colours
  CHECK(refused(rife::Encoder::create(four, 63, 64, 1, nullptr, error)));
  CHECK(refused(tfix::Encoder::create(four, 64, 64, false, nullptr, error)));
  CHECK(refused(tfix::Encoder::create(flat, 64, 63, true, nullptr, error)));
  auto slopes = four;
  slopes[2].slope[5] *= 2.F;
  CHECK(refused(rife::Encoder::create(slopes, 64, 64, 1, nullptr, error)));
}

}  // namespace kirari::test
