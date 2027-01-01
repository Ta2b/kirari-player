// The launches of DistilDRBA's assembly (glue.h): the kernels of each block, their weights, the sums they
// keep. Measured on an L4 (docs/cuda-kernels.md, "DistilDRBA").
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/drba/glue.cuh"
#include "gpu/nvidia/nets/drba/glue.h"

namespace kirari::gpu::cuda::drba {
namespace {

using assembly::Acc;
using assembly::Params;
using assembly::Part;

// --- The first block ---

// All that moves in its input is the instant, one channel of the same value everywhere: the kept sums, plus
// the instant times the sum of its weights. Those of the taps inside the image: the first row and the first
// column have others, which makes four cases.
constexpr int kInstant = 57;  // the channel (kernels/spec/drba_fused.h)
struct FirstParams {
  const uint2* fixed = nullptr;
  const float* instant = nullptr;  // by cases, then by outputs
  const __half* time = nullptr;
  std::uint32_t* out = nullptr;
  int height = 0, width = 0, outputs = 0, tiles = 0;  // tiles: of eight outputs, in a slice
  float slope = 1.F;
};
constexpr int kFirstThreads = 256;

__global__ void __launch_bounds__(kFirstThreads) first(const FirstParams p) {
  // A thread has two outputs of a pixel.
  const int i = static_cast<int>(blockIdx.x * kFirstThreads + threadIdx.x), twos = p.outputs / 2;
  const int pixel = i / twos, two = i - pixel * twos;
  if (pixel >= p.height * p.width) return;
  const int y = pixel / p.width, x = pixel - y * p.width;
  const int strip = x / assembly::kAcross, column = x - strip * assembly::kAcross;
  const int slice = (two >> 2) / p.tiles, tile = (two >> 2) - slice * p.tiles;
  const uint2 kept =
      __ldg(p.fixed + assembly::kept_at(slice, strip, y, tile, assembly::strips(p.width), p.height, p.tiles) +
            (column & 7) * 4 + (two & 3));
  const float2 sum = ptx::unpack_half2(column < 8 ? kept.x : kept.y);
  const float2 weight =
      __ldg(reinterpret_cast<const float2*>(p.instant) + ((y == 0 ? 2 : 0) + (x == 0 ? 1 : 0)) * twos + two);
  const float time = 2.F * __half2float(__ldg(p.time));
  const float2 v = {fmaf(time, weight.x, sum.x), fmaf(time, weight.y, sum.y)};
  p.out[i] = ptx::half2_bits(fmaxf(v.x, p.slope * v.x), fmaxf(v.y, p.slope * v.y));
}

std::vector<float> instant_weights(const RifeNativeConv& conv) {
  std::vector<float> sums;
  for (int at = 0; at < 4; ++at)
    for (int o = 0; o < conv.cout; ++o) {
      float sum = 0.F;
      for (int tap = 0; tap < 9; ++tap)
        if ((at / 2 == 0 || tap / 3 > 0) && (at % 2 == 0 || tap % 3 > 0))
          sum += conv.weights[static_cast<std::size_t>((o * 9 + tap) * conv.cin + kInstant)];
      sums.push_back(sum);
    }
  return sums;
}

// --- Kernels ---

struct Make {
  int inputs = 0, outputs = 0;
  int slices = 1, tiles = 0;  // of the outputs; of a slice
  int threads = 0, shared = 0;
  void (*fixed)(Params) = nullptr;
  void (*moving)(Params) = nullptr;  // null: first()
  std::vector<std::uint32_t> (*packed)(const RifeNativeConv&, Part) = nullptr;
};

template <int Cout>
std::vector<std::uint32_t> packed(const RifeNativeConv& conv, Part part) {
  const auto weight = [&conv](int output, int tap, int input) {
    return conv.weights[static_cast<std::size_t>((output * 9 + tap) * conv.cin + input)];
  };
  return part == Part::kFixed ? assembly::pack<Cout, Part::kFixed>(conv.cout, weight)
                              : assembly::pack<Cout, Part::kMoving>(conv.cout, weight);
}

template <int Cout>
Make make(int inputs, int slices, void (*moving)(Params)) {
  using S = assembly::Shape<Cout>;
  return {.inputs = inputs,
          .outputs = Cout * slices,
          .slices = slices,
          .tiles = S::kMultipliers,
          .threads = S::kThreads,
          .shared = S::kShared,
          .fixed = assembly::glue<Cout, Part::kFixed, Acc::kMixed>,
          .moving = moving,
          .packed = packed<Cout>};
}

// Of the block.
const Make& make_for(int block) {
  static const std::array<Make, kLevels> kMakes{
      make<48>(58, 2, nullptr), make<32>(109, 2, assembly::glue<32, Part::kMoving, Acc::kMixed>),
      make<48>(109, 1, assembly::glue<48, Part::kMoving, Acc::kMixed>)};
  return kMakes[static_cast<std::size_t>(block)];
}

class Loaded final : public Glue {
 public:
  Loaded(int block, int height, int width)
      : make_(make_for(block)), block_(static_cast<std::size_t>(block)), height_(height), width_(width) {}

  static bool takes(const RifeNativeConv& conv, int block) {
    if (block < 0 || block >= kLevels) return false;
    const Make& make = make_for(block);
    return conv.cin == make.inputs && conv.cout == make.outputs && !conv.transposed && conv.stride == 2 &&
           conv.scale.empty() && !conv.slope.empty() && conv.slope.front() <= 1.F &&
           std::ranges::all_of(conv.slope, [&](float s) { return s == conv.slope.front(); });
  }

  cudaError_t load(const RifeNativeConv& conv, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    grid_ = dim3(static_cast<unsigned>((card.sms + make_.slices - 1) / make_.slices),
                 static_cast<unsigned>(make_.slices));
    slope_ = conv.slope.front();
    const auto up = [stream](DeviceBuffer& to, const auto& from) {
      return to.upload(from.data(), from.size() * sizeof(from.front()), stream);
    };
    cudaError_t error = allow_shared(make_.fixed, make_.shared);
    if (error == cudaSuccess && make_.moving != nullptr) error = allow_shared(make_.moving, make_.shared);
    if (error == cudaSuccess) error = up(fixed_, make_.packed(conv, Part::kFixed));
    if (error == cudaSuccess)
      error = make_.moving == nullptr ? up(moving_, instant_weights(conv))
                                      : up(moving_, make_.packed(conv, Part::kMoving));
    if (error == cudaSuccess) error = up(bias_, conv.bias);
    if (error == cudaSuccess)
      error = kept_.allocate(
          assembly::kept_at(make_.slices, 0, 0, 0, assembly::strips(width_), height_, make_.tiles) *
          sizeof(uint2));
    return error;
  }

  cudaError_t prepare(cudaStream_t stream, const Trio& images) const override {
    Params p = params(images);
    p.w = fixed_.as<const uint4>();
    p.bias = bias_.as<const float>();
    p.spread = block_ == 0 ? static_cast<float>(kFirstSpread) : 1.F;
    make_.fixed<<<grid_, make_.threads, static_cast<std::size_t>(make_.shared), stream>>>(p);
    return cudaGetLastError();
  }

  cudaError_t run(cudaStream_t stream, const Trio& images, const void* time, const rife::Tables& tables,
                  void* out) const override {
    if (make_.moving == nullptr) return run_first(stream, time, out);
    const auto own =
        std::ranges::find_if(tables.flow, [&](const rife::FlowTable& t) { return t.height == height_; });
    if (own == std::ranges::end(tables.flow)) return cudaErrorInvalidValue;
    Params p = params(images);
    p.w = moving_.as<const uint4>();
    p.tables = {.flow = static_cast<const uint2*>(own->data),
                .features = static_cast<const uint4*>(tables.features),
                .mask = static_cast<const __half*>(tables.mask),
                .height = own->height,
                .width = own->width};
    p.time = static_cast<const __half*>(time);
    p.out = static_cast<char*>(out);
    p.pixel = make_.outputs * static_cast<int>(sizeof(__half));
    p.slope = slope_;
    make_.moving<<<grid_, make_.threads, static_cast<std::size_t>(make_.shared), stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Params params(const Trio& images) const {
    Params p;
    for (std::size_t i = 0; i < images.size(); ++i) p.image[i] = images[i]->blocks[block_];
    p.fixed = kept_.as<uint2>();
    p.oh = height_;
    p.ow = width_;
    return p;
  }
  cudaError_t run_first(cudaStream_t stream, const void* time, void* out) const {
    const FirstParams p{.fixed = kept_.as<const uint2>(),
                        .instant = moving_.as<const float>(),
                        .time = static_cast<const __half*>(time),
                        .out = static_cast<std::uint32_t*>(out),
                        .height = height_,
                        .width = width_,
                        .outputs = make_.outputs,
                        .tiles = make_.tiles,
                        .slope = slope_};
    const int threads = height_ * width_ * make_.outputs / 2;
    first<<<static_cast<unsigned>((threads + kFirstThreads - 1) / kFirstThreads), kFirstThreads, 0, stream>>>(
        p);
    return cudaGetLastError();
  }

  Make make_;
  std::size_t block_;
  int height_, width_;
  dim3 grid_;
  float slope_ = 1.F;
  DeviceBuffer fixed_, moving_, bias_, kept_;
};

}  // namespace

std::unique_ptr<Glue> Glue::create(const RifeNativeConv& conv, int block, int height, int width,
                                   cudaStream_t stream, cudaError_t& error) {
  if (!Loaded::takes(conv, block) || height <= 0 || width <= 0) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto glue = std::make_unique<Loaded>(block, height, width);
  error = glue->load(conv, stream);
  return error == cudaSuccess ? std::move(glue) : nullptr;
}

}  // namespace kirari::gpu::cuda::drba
