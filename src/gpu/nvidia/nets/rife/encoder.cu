// Sections: The reduced image; The last layer; Launches.
//
// The encoder (encoder.h). One launch makes the four layers (kernels/conv/encoder.cuh), in f16 sums, and
// stores the colours of the image that it reads. DistilDRBA has one before, which reduces the image and
// stores the colours of the three sizes.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/encoder.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/rife/encoder.h"

namespace kirari::gpu::cuda::rife {
namespace {

using namespace conv_native;

using encoder::kLayers;

// --- The reduced image ---

struct Reduction {
  Source from;
  int reduce = 1, height = 0, width = 0;  // of what the network reads, reduced
  __half* planes = nullptr;
  std::uint32_t *colours = nullptr, *by_two = nullptr, *by_four = nullptr;
};

// The pixel (y, x) of the image reduced by step: the mean of the four around its centre, which can be on both
// sides of an edge of the image.
__device__ __forceinline__ float3 pixel(const Source& p, int step, int y, int x) {
  const int wide = p.window.width, high = p.window.height, first = step / 2 - 1;
  const int top = step * y + first - p.window.y, left = step * x + first - p.window.x;
  const auto* const planes = static_cast<const __half*>(p.planes);
  const auto at = [&](int c, int dy, int dx) {
    const int row = top + dy, column = left + dx;
    if (!resident::within(row, high) || !resident::within(column, wide)) return 0.F;
    return __half2float(planes[static_cast<long>(c * high + row) * wide + column]);
  };
  const auto colour = [&](int c) {
    return ((at(c, 0, 0) + at(c, 0, 1)) + (at(c, 1, 0) + at(c, 1, 1))) * .25F;
  };
  return {colour(0), colour(1), colour(2)};
}

// A thread per pixel, of the three sizes one after the other.
constexpr int kPixels = 256;
__global__ void __launch_bounds__(kPixels) reduced_image(const Reduction p) {
  int i = static_cast<int>(blockIdx.x * kPixels + threadIdx.x), step = p.reduce, height = p.height,
      width = p.width;
  std::uint32_t* to = p.colours;
#pragma unroll
  for (int size = 1; size < 3; ++size) {
    if (i < height * width) break;
    i -= height * width;
    step *= 2, height /= 2, width /= 2;
    to = size == 1 ? p.by_two : p.by_four;
  }
  if (i >= height * width) return;
  const int y = i / width, x = i - y * width;
  const float3 v = pixel(p.from, step, y, x);
  to[y * texel_row(width) + x] = ten_bits(v);
  if (step != p.reduce) return;
  const int plane = height * width;
  p.planes[i] = __float2half_rn(v.x);
  p.planes[plane + i] = __float2half_rn(v.y);
  p.planes[2 * plane + i] = __float2half_rn(v.z);
}

// --- The last layer ---

// The transposed convolution as one of 3 × 3 at half the size, with four times as many outputs: 2C · py + C ·
// px + c is the channel c of C of the pixel (py, px) of the four an input pixel becomes, its phase. The tap
// (dy, dx) serves it if dy is py or py + 1, dx px or px + 1.
RifeNativeConv by_fours(const RifeNativeConv& conv) {
  const int channels = conv.cout;
  RifeNativeConv out{.cin = conv.cin,
                     .cout = 4 * channels,
                     .weights = {},
                     .depth = {},
                     .bias = {},
                     .slope = {},
                     .scale = {}};
  const auto inputs = static_cast<std::size_t>(conv.cin);
  out.weights.resize(static_cast<std::size_t>(out.cout) * 9 * inputs);
  for (int o = 0; o < out.cout; ++o) {
    const int py = o / channels / 2, px = o / channels % 2, c = o % channels;
    for (int tap = 0; tap < 9; ++tap) {
      const int ty = tap / 3 - py, tx = tap % 3 - px;
      if (ty < 0 || ty > 1 || tx < 0 || tx > 1) continue;
      const int from = (3 - py - 2 * ty) * 4 + (3 - px - 2 * tx);
      std::copy_n(
          conv.weights.begin() +
              static_cast<std::ptrdiff_t>((static_cast<std::size_t>(c * 16 + from)) * inputs),
          inputs,
          out.weights.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(o * 9 + tap) * inputs));
    }
    out.bias.push_back(conv.bias[static_cast<std::size_t>(c)]);
  }
  return out;
}

struct NetParams : encoder::Params {
  // The channels by twos, an image for each pair, `stride` texels after the one before; then those reduced.
  std::uint32_t *pairs = nullptr, *halves = nullptr;
  int stride = 0, half_stride = 0;
  const uint4* last = nullptr;  // the weights of this layer, if they are not with the others
};

// A product has the outputs of four channels at both rows of a column of phases. The row above takes the
// inputs y - 1 and y, the one below y and y + 1: a lane has one of them, so that two rows of inputs make all
// its outputs.
template <int Channels>
struct Net : encoder::Whole {
  static_assert(Channels == 4 || Channels == 16);
  using Params = NetParams;
  static constexpr int kFours = Channels / 4;
  // By a row of inputs, a column of phases and four channels: the four words of two taps next to each other.
  // Then those of the biases. The weights of sixteen channels do not fit in the registers, they stay in
  // shared memory.
  static constexpr int kTaps = 4 * kFours, kQuads = kTaps + 1;
  static constexpr bool kKept = Channels == 4;
  static constexpr int kWords = kKept ? 4 * kQuads : 0;
  // Then what the lanes of the row above leave to those of the row below, for the mean of the four phases.
  static constexpr int kQuadsAt = encoder::kShared, kMeansAt = kQuadsAt + kQuads * 32 * 16;
  static constexpr int kShared = kKept ? encoder::kShared : kMeansAt + encoder::kWarps * 16 * 32;
  using Sums = Frag<Acc::kF16>[2][kFours];  // the outputs that lack a row of inputs

  template <class W>
  __device__ __forceinline__ static void image(const W& w, const encoder::Two& v, int i,
                                               const typename W::Spot& at) {
    if constexpr (kKept) encoder::Whole::image(w, v, i, at);
  }
  template <class W>
  __device__ __forceinline__ static void start(const W& w) {
    if constexpr (!kKept) {
#pragma unroll
      for (int i = w.warp * 32 + w.lane; i < kQuads * 32; i += encoder::kThreads)
        ptx::sts128(w.base + static_cast<std::uint32_t>(kQuadsAt + i * 16), __ldg(w.p.last + i));
      __syncthreads();  // a warp reads those of all the others
    }
  }
  __device__ __forceinline__ static void clear(Sums& sum) {
#pragma unroll
    for (int k = 0; k < 2 * kFours; ++k) sum[k / kFours][k % kFours].clear();
  }
  template <class W>
  __device__ __forceinline__ static uint4 quad(const W& w, const encoder::Held<kWords>& b, int at) {
    if constexpr (kKept) {
      const int from = encoder::kLastAt + 4 * at;
      return {b[from], b[from + 1], b[from + 2], b[from + 3]};
    } else {
      return ptx::lds128(w.base + static_cast<std::uint32_t>(kQuadsAt + (at * 32 + w.lane) * 16));
    }
  }
  template <class W>
  __device__ __forceinline__ static void add(const W& w, Sums& sum, const encoder::Columns& a,
                                             const encoder::Held<kWords>& b, int row) {
#pragma unroll
    for (int k = 0; k < 2 * kFours; ++k) {
      const int px = k / kFours;
      const uint4 v = quad(w, b, 2 * kFours * row + k);
      sum[px][k % kFours].mma(a[px], v.x, v.y);
      sum[px][k % kFours].mma(a[px + 1], v.z, v.w);
    }
  }
  // a: the unit i of the features; spot(i): where it is.
  template <class W, class Spots>
  __device__ __forceinline__ static void last(const W& w, Sums& sum, const encoder::Columns& a,
                                              const encoder::Held<kWords>& b, int i, const Spots& spot) {
    add(w, sum, a, b, 1);
    const int t = w.lane & 3, below = t >> 1, unit = i - below;
    const auto at = spot(unit);
    const int x = w.warp * encoder::kTile + (w.lane >> 2), column = w.column(at.strip, x);
    const bool given[2] = {w.gives(unit, at, x), w.gives(unit, at, x + 8)};
    const uint4 biases = quad(w, b, kTaps);
    const std::uint32_t bias[4] = {biases.x, biases.y, biases.z, biases.w};
    std::uint32_t both[2][kFours];  // the sums of two phases
    std::uint32_t* to =
        w.p.pairs + ((t & 1) * w.p.stride + (2 * at.y + below) * texel_row(2 * w.p.width) + 2 * column);
#pragma unroll
    for (int four = 0; four < kFours; ++four) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const std::uint32_t left = W::biased(sum[0][four], bias[four], h),
                            right = W::biased(sum[1][four], bias[four], h);
        w.give(given[h], to + 16 * h, left, right);
        both[h][four] = resident::as_word(__hadd2(resident::as_half2(left), resident::as_half2(right)));
      }
      to += 2 * w.p.stride;
    }
    if constexpr (!kKept) {
      const std::uint32_t place =
          w.base + static_cast<std::uint32_t>(kMeansAt + ((w.warp * 2 + (t & 1)) * 8 + (w.lane >> 2)) * 32);
      std::uint32_t* half = w.p.halves + ((t & 1) * w.p.half_stride + at.y * texel_row(w.p.width) + column);
      uint4 above[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        above[h] = ptx::lds128(place + 16 * h);
        if (below == 0) ptx::sts128(place + 16 * h, {both[h][0], both[h][1], both[h][2], both[h][3]});
      }
#pragma unroll
      for (int four = 0; four < kFours; ++four) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const std::uint32_t first[4] = {above[h].x, above[h].y, above[h].z, above[h].w};
          const __half2 all = __hadd2(resident::as_half2(first[four]), resident::as_half2(both[h][four]));
          w.give(given[h] && below != 0, half + 8 * h,
                 resident::as_word(__hmul2(all, __float2half2_rn(.25F))));
        }
        half += 2 * w.p.half_stride;
      }
    }
    clear(sum);
    add(w, sum, a, b, 0);
  }

  // The word k of the four `at` of a lane.
  static std::uint32_t word(const Dense& dense, int at, int k, int lane) {
    const int n = lane / 4, below = n / 4, row = at / (2 * kFours), px = at / kFours % 2;
    if (at == kTaps) {
      const auto bias = [&](int c) -> std::uint32_t {
        return __half_as_ushort(__float2half_rn(dense.bias[static_cast<std::size_t>(4 * k + c)]));
      };
      return k < kFours ? bias(lane % 2 * 2) | bias(lane % 2 * 2 + 1) << 16U : 0U;
    }
    const int output = Channels * (2 * below + px) + 4 * (at % kFours) + n % 4,
              tap = 3 * (below + row) + px + k / 2, input = 2 * (lane % 4) + 8 * (k % 2);
    return dense.bits(output, tap, input) | std::uint32_t{dense.bits(output, tap, input + 1)} << 16U;
  }
};

template <int Channels>
__global__ void __launch_bounds__(encoder::kThreads, 1) net_encoder(const NetParams p) {
  extern __shared__ __align__(16) unsigned char raw[];
  encoder::Worker<Net<Channels>>(p, raw).run();
}

// --- Launches ---

// Channels: of the encoding, 4 for RIFE and 16 for DistilDRBA.
template <int Channels>
class Loaded final : public Encoder {
 public:
  Loaded(int height, int width, int reduce) : height_(height), width_(width), reduce_(reduce) {}

  static bool takes(std::span<const RifeNativeConv> layers) {
    return encoder::takes(layers) && layers[3].cout == Channels && layers[3].stride == 2 &&
           layers[3].transposed;
  }

  cudaError_t load(std::span<const RifeNativeConv> convs, cudaStream_t stream) {
    using Of = Net<Channels>;
    std::array<Dense, kLayers> dense;
    for (std::size_t i = 0; i < kLayers; ++i)
      dense[i] =
          dense_weights(i + 1 == kLayers ? by_fours(convs[i]) : convs[i], Kind::kSame, encoder::kChannels);
    const Dense& last = dense.back();
    std::vector<std::uint32_t> packed =
        encoder::pack<Of>(dense, [&](int at, int lane) { return Of::word(last, at / 4, at % 4, lane); });
    const std::size_t common = packed.size();
    if (!Of::kKept)
      for (int i = 0; i < Of::kQuads * 32 * 4; ++i)
        packed.push_back(Of::word(last, i / 4 / 32, i % 4, i / 4 % 32));
    if (const cudaError_t error =
            weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
        error != cudaSuccess)
      return error;
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    encoder::cut(params_, height_ / 2, width_ / 2);
    params_.w = weights_.as<const uint4>();
    params_.last = params_.w + common / 4;
    params_.slope = convs[0].slope.front();
    params_.stride = static_cast<int>(Textures::stride(height_, width_));
    params_.half_stride = static_cast<int>(Textures::stride(height_ / 2, width_ / 2));
    blocks_ = std::min(card.sms, params_.units);
    return allow_shared(net_encoder<Channels>, Of::kShared);
  }

  // The planes of the reduced image.
  std::int64_t workspace_bytes() const override {
    return reduce_ == 1 ? 0 : std::int64_t{3} * height_ * width_ * static_cast<int>(sizeof(__half));
  }

  cudaError_t run(cudaStream_t stream, const Source& image, const Encoded& to,
                  void* workspace) const override {
    NetParams p = params_;
    p.colours = to.colours[0];
    p.pairs = to.pairs[0];
    p.halves = to.pairs[1];
    if (reduce_ == 1) {
      read(p, image);
    } else {
      const Reduction reduction{.from = image,
                                .reduce = reduce_,
                                .height = height_,
                                .width = width_,
                                .planes = static_cast<__half*>(workspace),
                                .colours = to.colours[0],
                                .by_two = to.colours[1],
                                .by_four = to.colours[2]};
      const int pixels = height_ * width_ + height_ * width_ / 4 + height_ * width_ / 16;
      reduced_image<<<static_cast<unsigned>((pixels + kPixels - 1) / kPixels), kPixels, 0, stream>>>(
          reduction);
      read(p, {.planes = workspace, .window = {.width = width_, .height = height_}});
    }
    net_encoder<Channels>
        <<<static_cast<unsigned>(blocks_), encoder::kThreads, Net<Channels>::kShared, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  static void read(NetParams& p, const Source& image) {
    const kernels::Window& at = image.window;
    p.in = static_cast<const char*>(image.planes);
    p.in_row = at.width * static_cast<int>(sizeof(__half));
    p.in_plane = static_cast<long>(at.height) * p.in_row;
    p.top = at.y / 2;
    p.left = at.x / 2;
    p.rows = at.height / 2;
    p.columns = at.width / 2;
  }

  int height_, width_, reduce_, blocks_ = 1;
  NetParams params_;
  DeviceBuffer weights_;
};

template <int Channels>
std::unique_ptr<Encoder> loaded(std::span<const RifeNativeConv> layers, int height, int width, int reduce,
                                cudaStream_t stream, cudaError_t& error) {
  if (!Loaded<Channels>::takes(layers)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto encoder = std::make_unique<Loaded<Channels>>(height, width, reduce);
  error = encoder->load(layers, stream);
  return error == cudaSuccess ? std::move(encoder) : nullptr;
}

}  // namespace

std::unique_ptr<Encoder> Encoder::create(std::span<const RifeNativeConv> layers, int height, int width,
                                         int reduce, cudaStream_t stream, cudaError_t& error) {
  if (height <= 0 || width <= 0 || height % 2 != 0 || width % 2 != 0 ||
      (reduce != 1 && (reduce % 4 != 0 || height % 4 != 0 || width % 4 != 0))) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  return reduce == 1 ? loaded<4>(layers, height, width, reduce, stream, error)
                     : loaded<16>(layers, height, width, reduce, stream, error);
}

}  // namespace kirari::gpu::cuda::rife
