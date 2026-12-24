// The launches of RIFE's assembly (glue.h): the kernel of each shape the two networks have, its weights and
// its blocks, one per SM.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/rife/glue.cuh"
#include "gpu/nvidia/nets/rife/glue.h"

namespace kirari::gpu::cuda::rife {
namespace {

using assembly::Acc;
using assembly::Net;
using assembly::Params;
using assembly::Shape;

// --- Weights ---

// What the kernel keeps of a channel of the input: value = stored · scale. What the textures give is left as
// it is, the samples are added and not averaged, the features interpolated by whole numbers: the weights
// make up for it.
struct Channel {
  int from = -1;  // of the network's input (kernels/spec/rife_fused.h); −1: nothing
  float scale = 1.F;
};
template <class S>
std::array<Channel, S::kChannels> channels() {
  std::array<Channel, S::kChannels> c;
  const float n = 1.F / static_cast<float>(S::kSide * S::kSide), flow = n / static_cast<float>(S::kReduce);
  const auto put = [&](int at, int from, int count, float scale) {
    for (int k = 0; k < count; ++k) c[static_cast<std::size_t>(at + k)] = {from + k, scale};
  };
  if constexpr (S::kPlain) {
    put(0, 0, 3, n);
    put(4, 3, 3, n);
    put(13, 6, 1, 1.F);
    if (S::kFirst) return c;
    put(8, 8, 4, flow);
    put(12, 7, 1, n);
  } else {
    for (int i = 0; i < 2; ++i) {
      put(8 * i, 3 * i, 3, n);
      put(8 * i + 4, 6 + 4 * i, 4, n);
    }
    const float feature = S::kFirst ? 1.F : S::kAcross == 3 ? 225.F / 256.F : 1.F / 16.F;
    put(29, 14, 1, feature);
    if (S::kFirst) return c;
    put(16, 16, 8, feature);
    put(24, 24, 4, flow);
    put(28, 15, 1, feature);
  }
  return c;
}

// The weights of a convolution in the order of the B fragments of its products, by slices of outputs.
template <class S>
std::vector<std::uint32_t> pack(const RifeNativeConv& conv) {
  constexpr int kOutputs = S::kTiles * 8;  // of a slice
  constexpr std::size_t kSlice = std::size_t{S::kProducts} * 32 * 2;
  const auto kept = channels<S>();
  const auto at = [&](int o, int tap, int c) -> std::uint32_t {
    const Channel& channel = kept[static_cast<std::size_t>(c)];
    if (channel.from < 0) return 0U;
    const std::size_t from = static_cast<std::size_t>(o * 9 + tap) * static_cast<std::size_t>(conv.cin);
    return __half_as_ushort(
        __float2half_rn(conv.weights[from + static_cast<std::size_t>(channel.from)] * channel.scale));
  };
  std::vector<std::uint32_t> to(kSlice * static_cast<std::size_t>(conv.cout / kOutputs));
  for (std::size_t word = 0; word < to.size(); ++word) {
    const int slice = static_cast<int>(word / kSlice), in_slice = static_cast<int>(word % kSlice);
    // Held in registers: a lane loads two products by 16 bytes. In shared memory: one, by 8 bytes.
    const int lane = S::kHeld ? in_slice / 4 % 32 : in_slice / 2 % 32, i = in_slice % 2;
    const int product = S::kHeld ? in_slice / 128 * 2 + in_slice / 2 % 2 : in_slice / 64;
    const int tile = product % S::kTiles, k = product / S::kTiles % S::kSixteens,
              tap = product / S::kTiles / S::kSixteens;
    const int g = lane >> 2;
    const int o = slice * kOutputs + 16 * (tile >> 1) + 4 * (g >> 1) + 2 * (tile & 1) + (g & 1);
    const int c = 16 * k + 2 * (lane & 3) + 8 * i;
    to[word] = at(o, tap, c) | at(o, tap, c + 1) << 16U;
  }
  return to;
}

// --- Kernels ---

struct Make {
  int reduce = 0, before = 0, inputs = 0, outputs = 0;
  int slices = 1;  // of the outputs
  int shared = 0;
  unsigned wide = 1;  // strips abreast
  Both<void(Params)> kernel{};
  std::vector<std::uint32_t> (*packed)(const RifeNativeConv&) = nullptr;
};

template <int D, int Last, int Cout, Acc A, Net Of = Net::kRife>
Make make(int slices = 1) {
  using S = Shape<D, Last, Cout, Of>;
  // The engine puts the outputs where the flow of the image goes (nets/rife/engine.h).
  static_assert(S::kPlain || Cout <= 16 * D * D);
  return {.reduce = D,
          .before = Last,
          .inputs = S::kPlain ? (S::kFirst ? 7 : 12) : (S::kFirst ? 15 : 28),
          .outputs = Cout * slices,
          .slices = slices,
          .shared = S::kShared,
          .wide = S::kWide,
          .kernel = {assembly::glue<D, Last, Cout, A, true, Of>, assembly::glue<D, Last, Cout, A, false, Of>},
          .packed = pack<S>};
}

const Make* make_for(const RifeNativeConv& conv, int reduce, int before) {
  // The noise of the first blocks grows through the network: f32 for them.
  static const std::array<Make, 10> kMakes{make<8, 0, 48, Acc::kF32>(2),
                                           make<8, 8, 64, Acc::kF32>(),
                                           make<4, 8, 48, Acc::kF32>(),
                                           make<4, 8, 64, Acc::kF32>(),
                                           make<2, 4, 32, Acc::kF16>(),
                                           make<1, 2, 16, Acc::kF16>(),
                                           make<8, 0, 48, Acc::kF32, Net::kPlain>(2),
                                           make<4, 8, 64, Acc::kF32, Net::kPlain>(),
                                           make<2, 4, 48, Acc::kF32, Net::kPlain>(),
                                           make<1, 2, 32, Acc::kF32, Net::kPlain>()};
  const auto found = std::ranges::find_if(kMakes, [&](const Make& m) {
    return m.reduce == reduce && m.before == before && m.inputs == conv.cin && m.outputs == conv.cout;
  });
  return found == kMakes.end() ? nullptr : &*found;
}

class Loaded final : public Glue {
 public:
  explicit Loaded(const Make& make) : make_(make) {}

  cudaError_t load(const RifeNativeConv& conv, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    if (const cudaError_t error = allow_shared(make_.kernel, make_.shared); error != cudaSuccess)
      return error;
    grid_ = dim3(static_cast<unsigned>((card.sms + make_.slices - 1) / make_.slices),
                 static_cast<unsigned>(make_.slices));
    slope_ = conv.slope.front();
    outputs_ = conv.cout;
    const std::vector<std::uint32_t> weights = make_.packed(conv);
    const cudaError_t error = weights_.upload(weights.data(), weights.size() * sizeof(std::uint32_t), stream);
    if (error != cudaSuccess) return error;
    return bias_.upload(conv.bias.data(), conv.bias.size() * sizeof(float), stream);
  }

  cudaError_t run(cudaStream_t stream, const Inputs& in, int height, int width, void* out) const override {
    Params p;
    for (int k = 0; k < kTextures; ++k) {
      p.image[0][k] = in.a->textures[static_cast<std::size_t>(k)];
      p.image[1][k] = in.b->textures[static_cast<std::size_t>(k)];
    }
    p.tables = in.tables;
    std::ranges::copy(in.masks, p.masks);
    p.time = static_cast<const __half*>(in.time);
    p.out = static_cast<char*>(out);
    p.pixel = outputs_ * static_cast<int>(sizeof(__half));
    p.oh = height / make_.reduce / 2;
    p.ow = width / make_.reduce / 2;
    p.w = weights_.as<const uint4>();
    p.bias = bias_.as<const float>();
    p.slope = slope_;
    p.dead = in.dead;
    share(p, in.walk);
    make_.kernel.of(p.dead)<<<grid_, assembly::kThreads, static_cast<std::size_t>(make_.shared), stream>>>(p);
    return cudaGetLastError();
  }

 private:
  // The rows of the outputs between the blocks, and the way of each over its own.
  void share(Params& p, const Walk& walk) const {
    const unsigned sharers = grid_.x * (static_cast<unsigned>(assembly::kGroups) / make_.wide);
    p.strips = static_cast<unsigned>((p.ow + assembly::kPitch - 1) / assembly::kPitch);
    p.rows = static_cast<unsigned>(p.oh) * ((p.strips + make_.wide - 1U) / make_.wide);
    p.shares = static_cast<unsigned>(walk.parts) * sharers;
    p.first = walk.back ? p.shares - sharers : 0U;
    p.step = walk.back ? 0U - sharers : sharers;
  }

  Make make_;
  dim3 grid_;
  float slope_ = 1.F;
  int outputs_ = 0;
  DeviceBuffer weights_, bias_;
};

}  // namespace

std::unique_ptr<Glue> Glue::create(const RifeNativeConv& conv, int reduce, int before, cudaStream_t stream,
                                   cudaError_t& error) {
  const Make* const make = make_for(conv, reduce, before);
  const bool plain = !conv.transposed && conv.stride == 2 && conv.scale.empty() && !conv.slope.empty() &&
                     conv.slope.front() <= 1.F &&
                     std::ranges::all_of(conv.slope, [&](float s) { return s == conv.slope.front(); });
  if (make == nullptr || !plain) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto glue = std::make_unique<Loaded>(*make);
  error = glue->load(conv, stream);
  return error == cudaSuccess ? std::move(glue) : nullptr;
}

}  // namespace kirari::gpu::cuda::rife
