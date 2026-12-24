// GMFSS's IFNet on the card (nets/gmfss/net.h, GmfssIfnetNative), without a model: a network of its layers at
// random weights, against the same steps in double, the layers by conv_reference.h, the warps and the resizes
// as the exported graph does them (kernels/ref/graph_ops.h). The kernels of its blocks are also those of
// RIFE, which rife_fused_test.cpp judges one by one.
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
#include "kernels/ref/graph_ops.h"

namespace kirari::test {
namespace {

using gpu::cuda::GmfssIfnetNative;
using gpu::cuda::RifeNativePiece;
using kernels::ref::graph::Plane;
namespace graph = kernels::ref::graph;

struct Shape {
  int reduce, first, body;
};
constexpr std::array<Shape, 4> kShapes{{{8, 96, 192}, {4, 64, 128}, {2, 48, 96}, {1, 32, 64}}};
constexpr int kLayers = 8, kOutputs = 24;  // residual layers of a block; outputs, by four phases
constexpr double kTime = .3125;

// The least PSNR of the image, whose motion has gone through forty-four layers of random weights.
constexpr double kImageDb = 55.;

using Planes = std::vector<Plane>;

// Three planes of waves, as halves.
Planes waves(int height, int width, int seed) {
  Planes planes;
  for (int c = 0; c < 3; ++c) {
    Plane& plane = planes.emplace_back();
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        plane.push_back(as_half(.5 + .25 * std::sin(.31 * (x + 7 * seed) + .17 * y + c) +
                                .2 * std::cos(.11 * x - .23 * (y + 3 * seed) + 2 * c)));
  }
  return planes;
}
std::vector<double> joined(const Planes& planes) {
  std::vector<double> out;
  for (const Plane& plane : planes) out.insert(out.end(), plane.begin(), plane.end());
  return out;
}

// A pass of the network in double, which draws its weights on the way.
class Reference {
 public:
  Reference(int height, int width, std::uint32_t seed)
      : height_(height),
        width_(width),
        draw_(seed),
        a_(waves(height, width, 1)),
        b_(waves(height, width, 2)),
        motion_(5, Plane(area(), 0.)) {
    for (std::size_t k = 0; k < kShapes.size(); ++k) pieces_[k] = block(kShapes[k], k == 0);
  }

  const std::array<RifeNativePiece, 4>& pieces() const { return pieces_; }
  std::vector<double> image(int n) const { return joined(n == 0 ? a_ : b_); }
  std::vector<double> middle() const {
    const Planes a = moved(a_, 0), b = moved(b_, 2);
    std::vector<double> out;
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t i = 0; i < area(); ++i) {
        const double alpha = 1. / (1. + std::exp(-motion_[4][i]));
        out.push_back(a[c][i] * alpha + b[c][i] * (1. - alpha));
      }
    return out;
  }

 private:
  std::size_t area() const { return static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_); }
  // The image, moved by the flow whose first plane is `flow`.
  Planes moved(const Planes& image, std::size_t flow) const {
    Planes out;
    for (const Plane& plane : image)
      out.push_back(graph::warp(plane.data(), height_, width_, motion_[flow], motion_[flow + 1]));
    return out;
  }

  // The two images, the instant, the mask and the flow, those of the first block having no motion.
  Values input(int reduce, bool first) const {
    Planes planes = moved(a_, 0);
    for (Plane& plane : moved(b_, 2)) planes.push_back(std::move(plane));
    planes.emplace_back(area(), kTime);
    if (!first) {
      planes.push_back(motion_[4]);
      for (std::size_t c = 0; c < 4; ++c) {
        Plane& flow = planes.emplace_back(motion_[c]);
        for (double& v : flow) v /= reduce;
      }
    }
    const int h = height_ / reduce, w = width_ / reduce;
    for (Plane& plane : planes) plane = graph::resize(plane.data(), height_, width_, h, w);
    return by_pixels(joined(planes), h, w, static_cast<int>(planes.size()));
  }

  RifeNativePiece block(const Shape& shape, bool first) {
    const Values in = input(shape.reduce, first);
    RifeNativePiece piece{native(first_conv(draw_, in, shape.first)),
                          native(draw_.conv(shape.first, shape.body, 2, false, 1.F, kSlope))};
    for (int i = 0; i < kLayers; ++i) piece.push_back(residual_layer(draw_, shape.body));
    piece.push_back(native(draw_.conv(shape.body, kOutputs, 2, true)));
    Values x = in;
    for (const auto& layer : piece) x = replayed(layer, x);
    const std::vector<double> y = by_planes(x);
    for (std::size_t c = 0; c < motion_.size(); ++c) {
      const Plane fine = graph::depth_to_space(y, x.height, x.width, static_cast<int>(c));
      const Plane whole = graph::resize(fine.data(), 2 * x.height, 2 * x.width, height_, width_);
      const double length = c == 4 ? 1. : shape.reduce;
      for (std::size_t i = 0; i < area(); ++i) motion_[c][i] += length * whole[i];
    }
    return piece;
  }

  int height_, width_;
  Draw draw_;
  Planes a_, b_;
  Planes motion_;  // the flow to each image, then the mask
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
