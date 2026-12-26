// GMFSS's IFNet on the card (nets/gmfss/net.h, GmfssIfnetNative), without a model: a network of its layers at
// random weights, against the same steps in double, the layers by conv_reference.h, what comes between them
// as the exported graph does it (kernels/ref/gmfss_ifnet.h). The kernels of its blocks are also those of
// RIFE, which rife_fused_test.cpp judges one by one.
#include "kernels/ref/gmfss_ifnet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/gmfss/net.h"
#include "interpolation_rig.h"
#include "kernels/spec/gmfss.h"

namespace kirari::test {
namespace {

using gpu::cuda::GmfssIfnetNative;
using gpu::cuda::RifeNativePiece;
namespace ref = kernels::ref;

// Of a block: the outputs of its first convolution, then those of the second and of its residual layers.
struct Shape {
  int first, body;
};
constexpr std::array<Shape, 4> kShapes{{{96, 192}, {64, 128}, {48, 96}, {32, 64}}};
constexpr int kLayers = 8;  // residual, of a block
constexpr double kTime = .3125;

// The least PSNR of the image, whose motion has gone through forty-four layers of random weights.
constexpr double kImageDb = 55.;

// An image of waves, as halves.
std::vector<double> waves(int height, int width, int seed) {
  std::vector<double> planes;
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        planes.push_back(as_half(.5 + .25 * std::sin(.31 * (x + 7 * seed) + .17 * y + c) +
                                 .2 * std::cos(.11 * x - .23 * (y + 3 * seed) + 2 * c)));
  return planes;
}

// A pass of the network in double, which draws its weights on the way.
class Reference {
 public:
  Reference(int height, int width, std::uint32_t seed)
      : draw_(seed),
        state_(ref::gmfss_ifnet_start(height, width, {waves(height, width, 1), waves(height, width, 2)},
                                      kTime)) {
    for (int k = 0; k < kernels::kGmfssIfnetBlocks; ++k) pieces_[static_cast<std::size_t>(k)] = block(k);
  }

  const std::array<RifeNativePiece, 4>& pieces() const { return pieces_; }
  const std::vector<double>& image(std::size_t n) const { return state_.images[n]; }
  std::vector<double> middle() const { return ref::gmfss_ifnet_image(state_); }

 private:
  RifeNativePiece block(int k) {
    const Shape& shape = kShapes[static_cast<std::size_t>(k)];
    const int reduce = kernels::gmfss_ifnet_reduce(k);
    const Values in = by_pixels(ref::gmfss_ifnet_input(state_, k), state_.height / reduce,
                                state_.width / reduce, kernels::gmfss_ifnet_inputs(k));
    RifeNativePiece piece{native(first_conv(draw_, in, shape.first)),
                          native(draw_.conv(shape.first, shape.body, 2, false, 1.F, kSlope))};
    for (int i = 0; i < kLayers; ++i) piece.push_back(residual_layer(draw_, shape.body));
    piece.push_back(native(draw_.conv(shape.body, kernels::kGmfssIfnetOutputs, 2, true)));
    Values x = in;
    for (const auto& layer : piece) x = replayed(layer, x);
    ref::gmfss_ifnet_find(state_, k, by_planes(x));
    return piece;
  }

  Draw draw_;
  ref::GmfssIfnetState state_;
  std::array<RifeNativePiece, 4> pieces_;
};

}  // namespace

TEST_CASE("Native GMFSS: the IFNet on CUDA follows the same network in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  struct Size {
    int height, width;
  };
  std::uint32_t seed = 1;
  for (const auto& [height, width] : {Size{64, 96}, Size{128, 96}, Size{96, 224}}) {
    const Reference reference(height, width, seed++);
    std::string error;
    const auto net = GmfssIfnetNative::create(reference.pieces(), height, width, nullptr, error);
    INFO(std::format("{}x{}: {}", width, height, error));
    REQUIRE(net != nullptr);
    const std::vector<double> want = reference.middle();
    const std::size_t bytes = want.size() * sizeof(std::uint16_t);
    const Device a(bytes), b(bytes), time(sizeof(std::uint16_t)), out(bytes);
    upload_half(a.get(), reference.image(0));
    upload_half(b.get(), reference.image(1));
    upload_half(time.get(), {kTime});
    REQUIRE(net->run(nullptr, a.get(), b.get(), time.get(), out.get()) == cudaSuccess);
    const double score = psnr_of(download_half(out.get(), want.size()), want);
    INFO(std::format("PSNR {:.1f} dB", score));
    CHECK(score >= kImageDb);
  }
}

TEST_CASE("Native GMFSS: an IFNet no CUDA kernel does is refused", "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  const Reference reference(64, 96, 1);
  const auto refused = [](const std::array<RifeNativePiece, 4>& pieces, int height, int width) {
    std::string error;
    return GmfssIfnetNative::create(pieces, height, width, nullptr, error) == nullptr && !error.empty();
  };
  CHECK(refused(reference.pieces(), 64, 112));  // not a multiple of 32
  CHECK(refused({}, 64, 96));
  std::array<RifeNativePiece, 4> pieces = reference.pieces();
  std::swap(pieces[1], pieces[2]);
  CHECK(refused(pieces, 64, 96));
}

}  // namespace kirari::test
