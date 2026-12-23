// The second convolutions of the blocks (down.h): the kernel of each number of inputs, the blocks of a
// launch, the weights packed. Measured on an L4 (docs/engines.md, "Second convolutions and heads").
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <memory>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/down.cuh"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/plan.h"

namespace kirari::gpu::cuda {
namespace {

// --- Kernels ---

struct Make {
  int inputs = 0, slices = 0, teams = 0, threads = 0;
  int (*shared)(bool turing) = nullptr;
  void (*kernel)(down::Params) = nullptr;
  std::vector<std::uint32_t> (*packed)(const conv_native::Dense&) = nullptr;
};

template <int Cin, conv_native::Acc A>
Make make() {
  using S = down::Shape<Cin, A>;
  return {.inputs = Cin,
          .slices = S::kSlices,
          .teams = S::kTeams,
          .threads = S::kThreads,
          .shared = S::shared,
          .kernel = down::down<Cin, A>,
          .packed = [](const conv_native::Dense& dense) {
            return down::pack<Cin>(
                [&](int output, int tap, int input) { return dense.bits(output, tap, input); },
                [&](int output) -> std::uint32_t {
                  return __half_as_ushort(__float2half_rn(dense.bias[static_cast<std::size_t>(output)]));
                });
          }};
}

// The coarse blocks add in f32: the networks make more of what they round (docs/engines.md, "Residual
// layers").
constexpr conv_native::Acc kFine = conv_native::Acc::kF16, kCoarse = conv_native::Acc::kF32;

constexpr int padded(int channels) {
  return (channels + 15) / 16 * 16;
}

const Make* make_for(int cin) {
  static const std::array<Make, 5> kMakes{make<16, kFine>(), make<32, kFine>(), make<48, kCoarse>(),
                                          make<64, kCoarse>(), make<96, kCoarse>()};
  const auto found = std::ranges::find(kMakes, padded(cin), &Make::inputs);
  return found == kMakes.end() ? nullptr : &*found;
}

// --- Layer ---

class Loaded final : public Down {
 public:
  Loaded(const Make& make, int height, int width) : make_(make) {
    down::cut(params_, height, width);
    params_.in_row = 2 * width * make.inputs * static_cast<int>(sizeof(__half));
  }

  cudaError_t load(const RifeNativeConv& layer, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    // A block per SM, for whole slices, none without a row for each of its teams.
    const int most = (params_.units + make_.teams - 1) / make_.teams;
    blocks_ = std::clamp(card.sms / make_.slices, 1, most) * make_.slices;
    shared_ = make_.shared(card.turing);
    if (const cudaError_t error = allow_shared(make_.kernel, shared_); error != cudaSuccess) return error;
    params_.slope = layer.slope.front();
    const std::vector<std::uint32_t> packed =
        make_.packed(conv_native::dense_weights(layer, conv_native::Kind::kHalf, make_.inputs));
    const cudaError_t error = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    params_.w = weights_.as<const uint4>();
    return error;
  }

  cudaError_t run(cudaStream_t stream, const void* in, void* out, int gap) const override {
    down::Params p = params_;
    p.in = static_cast<const char*>(in);
    p.out = static_cast<char*>(out);
    p.out_row = (p.width + gap) * 2 * make_.inputs * static_cast<int>(sizeof(__half));
    make_
        .kernel<<<static_cast<unsigned>(blocks_), make_.threads, static_cast<std::size_t>(shared_), stream>>>(
            p);
    return cudaGetLastError();
  }

 private:
  Make make_;
  down::Params params_;
  int blocks_ = 1, shared_ = 0;
  DeviceBuffer weights_;
};

}  // namespace

bool Down::takes(const RifeNativeConv& layer) {
  if (make_for(layer.cin) == nullptr || layer.transposed || layer.stride != 2 ||
      layer.cout != 2 * padded(layer.cin) || !layer.scale.empty() || layer.slope.empty())
    return false;
  const float slope = layer.slope.front();
  return slope <= 1.F && std::ranges::all_of(layer.slope, [&](float s) { return s == slope; });
}

std::unique_ptr<Down> Down::create(const RifeNativeConv& layer, int height, int width, cudaStream_t stream,
                                   cudaError_t& error) {
  if (height <= 0 || width <= 0 || !takes(layer)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto down = std::make_unique<Loaded>(*make_for(layer.cin), height, width);
  error = down->load(layer, stream);
  return error == cudaSuccess ? std::move(down) : nullptr;
}

}  // namespace kirari::gpu::cuda
