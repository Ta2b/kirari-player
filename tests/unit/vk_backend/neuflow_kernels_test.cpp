// The kernels that join the networks of NeuFlow v2 (nets/gmfss/neuflow_motion.h), without a model: features,
// states and flows drawn at random, against the same computation in double. Some flows lead beyond the image.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../backend_cuda/conv_reference.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/memory.h"
#include "net_rig.h"
#include "onnx/neuflow.h"
#include "onnx/neuflow_pieces.h"

namespace kirari::gpu::vk::test {
namespace {

using kirari::test::Draw;
using onnx::kNeuflowContext;
using onnx::kNeuflowCorrelations;
using onnx::kNeuflowFeatures;
using onnx::kNeuflowRadius;
using onnx::kNeuflowSide;

constexpr std::uint32_t kHeight = 18, kWidth = 26, kCells = kHeight * kWidth;
constexpr std::size_t kLast = 80, kMoving = 224, kMaskInput = 144;  // channels of a cell by pixel

struct SizePush {
  std::uint32_t width = kWidth;
  std::uint32_t height = kHeight;
};

std::vector<double> drawn(Draw& draw, std::size_t count, float reach) {
  const std::vector<float> v = draw.numbers(count, reach);
  return halves_of({v.begin(), v.end()});
}

// The correlation of a cell of `side` with the features between the cells of the other image, zero outside.
double correlation(const std::vector<double>& features, std::size_t side, std::size_t cell, double x,
                   double y) {
  const double left = std::floor(x), top = std::floor(y);
  double sum = 0.;
  for (const int down : {0, 1})
    for (const int right : {0, 1}) {
      const double column = left + right, row = top + down;
      if (column < 0. || column >= kWidth || row < 0. || row >= kHeight) continue;
      const std::size_t other =
          ((1 - side) * kCells) + (static_cast<std::size_t>(row) * kWidth) + static_cast<std::size_t>(column);
      double product = 0.;
      for (std::size_t c = 0; c < kNeuflowFeatures; ++c)
        product += features[((side * kCells + cell) * kNeuflowFeatures) + c] *
                   features[(other * kNeuflowFeatures) + c];
      sum += product * (right == 1 ? x - left : 1. - (x - left)) * (down == 1 ? y - top : 1. - (y - top));
    }
  return sum / std::sqrt(static_cast<double>(kNeuflowFeatures));
}

// What an iteration reads, by pixel.
std::vector<double> looked_up(const std::vector<double>& features, const std::vector<double>& context,
                              const std::vector<double>& last, const std::vector<double>& flow, bool first) {
  std::vector<double> out(2 * kCells * kMoving, 0.);
  for (std::size_t side = 0; side < 2; ++side)
    for (std::size_t cell = 0; cell < kCells; ++cell) {
      const std::size_t here = side * kCells + cell;
      double* to = &out[here * kMoving];
      const double u = flow[2 * here], v = flow[(2 * here) + 1];
      const double x = static_cast<double>(cell % kWidth) + u, y = static_cast<double>(cell / kWidth) + v;
      for (int i = 0; i < kNeuflowSide; ++i)
        for (int j = 0; j < kNeuflowSide; ++j)
          *to++ = correlation(features, side, cell, x + i - kNeuflowRadius, y + j - kNeuflowRadius);
      for (std::size_t c = 0; c < kNeuflowContext; ++c) *to++ = context[(here * kNeuflowContext) + c];
      for (std::size_t c = 0; c < kNeuflowContext; ++c)
        *to++ = first ? 0. : std::clamp(last[(here * kLast) + 2 + c], -4., 4.);
      *to++ = u;
      *to++ = v;
      *to++ = kNeuflowRadius;
    }
  return out;
}

Buffer upload_float(NetRig& rig, const std::vector<double>& values) {
  std::vector<float> floats(values.size());
  std::ranges::transform(values, floats.begin(), [](double v) { return static_cast<float>(v); });
  Buffer buffer =
      require_value(Buffer::create(*rig.context, *rig.memory, floats.size() * 4, MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, buffer, 0, std::as_bytes(std::span(floats))));
  return buffer;
}

void check_db(const std::vector<double>& got, const std::vector<double>& want, double least) {
  double worst = 0.;
  const double db = psnr_of(got, want, worst);
  INFO(db << " dB, largest gap " << worst);
  CHECK(db >= least);
}

}  // namespace

TEST_CASE("NeuFlow: what its networks read, against the same in double", "[vk_backend][gmfss]") {
  static_assert(onnx::kNeuflowRefineInputs == kNeuflowCorrelations + (2 * kNeuflowContext) + 3);
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.context->caps().enabled.shader_float16) SKIP("no float16 compute");
  Draw draw(7);
  const std::size_t both = 2 * kCells;
  const std::vector<double> features = drawn(draw, both * kNeuflowFeatures, 1.F),
                            context = drawn(draw, both * kNeuflowContext, 2.F),
                            last = drawn(draw, both * kLast, 6.F), pictures = drawn(draw, both * 128, 1.F);
  std::vector<double> flow(2 * both), start(2 * both);  // by cell, then in planes
  {
    const std::vector<float> near = draw.numbers(2 * both, 5.F), far = draw.numbers(2 * both, 3000.F);
    for (std::size_t i = 0; i < flow.size(); ++i) flow[i] = i / 2 % 17 == 0 ? far[i] : near[i];
    for (std::size_t here = 0; here < both; ++here)
      for (std::size_t axis = 0; axis < 2; ++axis)
        start[((2 * (here / kCells) + axis) * kCells) + (here % kCells)] = flow[(2 * here) + axis];
  }
  std::vector<double> moved = flow;  // once the last correction is added
  for (std::size_t here = 0; here < both; ++here)
    for (std::size_t axis = 0; axis < 2; ++axis)
      moved[(2 * here) + axis] = static_cast<float>(static_cast<float>(flow[(2 * here) + axis]) +
                                                    static_cast<float>(last[(here * kLast) + axis]));

  const Buffer own = upload_half(rig, features), around = upload_half(rig, context),
               left = upload_half(rig, last), begun = upload_float(rig, start),
               images = upload_half(rig, [&] {
                 std::vector<double> planes(pictures.size());
                 for (std::size_t i = 0; i < planes.size(); ++i) {
                   const std::size_t here = i / 128, c = i % 128;
                   planes[(((here / kCells * 128) + c) * kCells) + (here % kCells)] = pictures[i];
                 }
                 return planes;
               }());
  for (const bool first : {true, false}) {
    INFO((first ? "first iteration" : "another iteration"));
    const Buffer led = upload_float(rig, first ? std::vector<double>(2 * both, 99.) : flow);
    const Buffer moving = half_buffer(rig, both * kMoving);
    dirty_shared_memory(rig);
    run_recorded(rig, [&](Recorder& r) {
      gmflow::Chain chain(r, *rig.pipelines);
      chain.run("neuflow_look_up", gmflow::flag(first),
                std::array{own.view(), around.view(), begun.view(), left.view(), led.view(), moving.view()},
                SizePush{}, {detail::groups_for(kWidth, 8), detail::groups_for(kHeight, 4), 2});
      return chain.done();
    });
    check_db(download_half(rig, moving, both * kMoving),
             halves_of(looked_up(features, context, last, first ? flow : moved, first)), 75.);
  }

  const Buffer led = upload_float(rig, flow), input = half_buffer(rig, both * kMaskInput);
  run_recorded(rig, [&](Recorder& r) {
    gmflow::Chain chain(r, *rig.pipelines);
    chain.run("neuflow_mask_input", std::array{left.view(), images.view(), led.view(), input.view()}, kCells,
              {detail::groups_for(kCells, 64), 2, 1});
    return chain.done();
  });
  std::vector<double> want(both * kMaskInput, 0.);
  for (std::size_t here = 0; here < both; ++here) {
    double* const to = &want[here * kMaskInput];
    to[0] = moved[2 * here], to[1] = moved[(2 * here) + 1];
    std::copy_n(pictures.begin() + static_cast<std::ptrdiff_t>(here * 128), 128, to + 2);
  }
  CHECK(download_half(rig, input, both * kMaskInput) == halves_of(want));
}

}  // namespace kirari::gpu::vk::test
