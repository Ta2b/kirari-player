// The convolutions of GMFlow's backbone (backbone_units.h): for each, the kernel that does it, its weights
// packed for it, its launches. From the RTX 30 on, the 7 × 7 and the 3 × 3 of stride 1 go to resident kernels
// (nets/gmflow/backbone_stem.cuh, backbone_winograd.cuh); the others, and all of them on an RTX 20, to the
// direct kernels (nets/gmflow/backbone.cuh), whose products are in f16 and whose sums go from one tap to the
// next in f32.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/gmflow/backbone.cuh"
#include "gpu/nvidia/nets/gmflow/backbone_stem.cuh"
#include "gpu/nvidia/nets/gmflow/backbone_units.h"
#include "gpu/nvidia/nets/gmflow/backbone_winograd.cuh"

namespace kirari::gpu::cuda::gmflow_backbone {
namespace {

using onnx::GmflowBackbone;
using onnx::GmflowConv;

static_assert(kStemK == onnx::kGmflowStemK && kMaxChannels == onnx::kGmflowMaxChannels);
static_assert(onnx::kGmflowStemTaps <= kStemK);

constexpr unsigned rounded_up(int count, int by) {
  return static_cast<unsigned>((count + by - 1) / by);
}

bool sent(cudaError_t result, std::string& error) {
  if (result == cudaSuccess) return true;
  static_cast<void>(cudaGetLastError());
  error = std::string("weights of GMFlow's backbone: ") + cudaGetErrorString(result);
  return false;
}
template <class T>
bool load(DeviceBuffer& to, const std::vector<T>& from, std::string& error) {
  return sent(to.upload(from.data(), from.size() * sizeof(T)), error);
}

// --- The 7 × 7 ---

class Stem final : public Unit {
 public:
  static bool takes(const GmflowConv& c, const Use& use) {
    return c.kernel == 7 && c.cout == stem::kOut && use.stride == 2 && use.summed && use.in.width % 8 == 0;
  }

  Stem(const Use& use, const Card& card) : grid_(stem::Way::blocks(use.out.width, use.out.height, card.sms)) {
    p_.ih = use.in.height;
    p_.iw = use.in.width;
    p_.oh = use.out.height;
    p_.ow = use.out.width;
  }

  bool load(const GmflowBackbone& b, const GmflowConv& c, std::string& error) {
    const bool normalizes = b.stem_input == onnx::GmflowStemInput::kNormalizeF16;
    std::vector<__half> outside;
    std::array<float, stem::kPlanes> rest{};  // what the gain, in f16, leaves to the weights
    for (int plane = 0; plane < stem::kPlanes; ++plane) {
      const float gain = normalizes ? 1.F / b.deviation[static_cast<std::size_t>(plane)] : 1.F;
      p_.shift[plane] = normalizes ? b.pad[static_cast<std::size_t>(plane)] : 0.F;
      p_.gain[plane] = __half2float(__float2half_rn(gain));
      rest[static_cast<std::size_t>(plane)] = gain / p_.gain[plane];
      outside.insert(outside.end(), 8, __float2half_rn(b.pad[static_cast<std::size_t>(plane)]));
    }
    if (!gmflow_backbone::load(weights_, packed(c, rest), error) ||
        !gmflow_backbone::load(bias_, c.bias, error) || !gmflow_backbone::load(outside_, outside, error))
      return false;
    p_.w = weights_.as<const uint4>();
    p_.bias = bias_.as<const float>();
    p_.outside = outside_.as<const __half>();
    return true;
  }

  int parts() const override { return static_cast<int>(grid_); }
  void launch(cudaStream_t stream, const __half* in, const float2*, __half* out, float* sums) const override {
    stem::Params p = p_;
    p.in = in;
    p.out = out;
    p.sums = sums;
    stem::stem_kernel<<<grid_, stem::kThreads, stem::kShared, stream>>>(p);
  }

 private:
  // In the order of Worker::weights: a lane has one output of each tile, two inputs out of eight.
  static std::vector<std::uint32_t> packed(const GmflowConv& c,
                                           const std::array<float, stem::kPlanes>& rest) {
    std::vector<std::uint32_t> out(static_cast<std::size_t>(stem::kWords) * stem::kThreads);
    for (int tid = 0; tid < stem::kThreads; ++tid) {
      int n = 0;
      for (int after = 0; after <= stem::kUnder; ++after)
        for (int step = 0; step < stem::kSteps; ++step) {
          if (stem::skipped(after, step)) continue;
          for (int tile = 0; tile < stem::kTiles; ++tile)
            for (int half = 0; half < 2; ++half, ++n) {
              const stem::Line line = stem::line(2 * step + half);
              const int o = stem::output(tid / 32 / stem::kGroup, tile, tid >> 2 & 7);
              const int row = stem::tap(after, line.row);
              const auto weight = [&](int column) -> std::uint32_t {
                if (row < 0 || column < 0) return 0U;
                const int at = ((o * stem::kTaps + row) * stem::kTaps + column) * stem::kPlanes + line.plane;
                return __half_as_ushort(__float2half_rn(c.weights[static_cast<std::size_t>(at)] *
                                                        rest[static_cast<std::size_t>(line.plane)]));
              };
              const int column = 2 * (tid & 3) - 1;  // the first of the eight columns is not in the kernel
              out[static_cast<std::size_t>((n / 4 * stem::kThreads + tid) * 4 + n % 4)] =
                  weight(column) | weight(column + 1) << 16U;
            }
        }
    }
    return out;
  }

  unsigned grid_;
  stem::Params p_;
  DeviceBuffer weights_, bias_, outside_;
};

// --- Winograd ---

template <int C>
class Winograd final : public Unit {
 public:
  static bool takes(const GmflowConv& c, const Use& use) {
    return c.kernel == 3 && use.stride == 1 && c.cout % C == 0 && (C == 64 || c.cin % C == 0) &&
           last_piece(c) >= 0;
  }

  Winograd(const GmflowConv& c, const Use& use, const Card& card)
      : use_(use),
        groups_(static_cast<int>(rounded_up(c.cin, C))),
        last_piece_(last_piece(c)),
        grid_(winograd::blocks_for(winograd::tiles_for(use.out.width, use.out.height),
                                   std::max(card.sms / (c.cout / C), 1)),
              static_cast<unsigned>(c.cout / C)) {}

  bool load(const GmflowConv& c, std::string& error) {
    const auto weight = [&](int o, int tap, int i) -> std::uint32_t {
      if (i >= c.cin) return 0U;
      const auto at = (static_cast<std::size_t>(o) * 9 + static_cast<std::size_t>(tap)) *
                          static_cast<std::size_t>(c.cin) +
                      static_cast<std::size_t>(i);
      return __half_as_ushort(__float2half_rn(c.weights[at]));
    };
    weights_ = std::vector<DeviceBuffer>(static_cast<std::size_t>(groups_));
    for (int g = 0; g < groups_; ++g) {
      std::vector<std::uint32_t> packed;
      for (int piece = 0; piece < c.cout / C; ++piece) {
        const std::vector<std::uint32_t> part =
            winograd::pack<C>([&](int o, int tap, int i) { return weight(piece * C + o, tap, g * C + i); },
                              [](int place) { return place; });
        packed.insert(packed.end(), part.begin(), part.end());
      }
      if (!gmflow_backbone::load(weights_[static_cast<std::size_t>(g)], packed, error)) return false;
      if (!sent(cudaFuncSetAttribute(kernel(g), cudaFuncAttributeMaxDynamicSharedMemorySize, kShared), error))
        return false;
    }
    const std::vector<float> zeros(c.bias.size(), 0.F);
    const std::vector<std::uint16_t> lowest(8, 0xfc00);  // −∞
    return gmflow_backbone::load(zeros_, zeros, error) && gmflow_backbone::load(bias_, c.bias, error) &&
           gmflow_backbone::load(outside_, lowest, error);
  }

  int parts() const override { return static_cast<int>(grid_.x); }
  void launch(cudaStream_t stream, const __half* in, const float2* stats, __half* out,
              float* sums) const override {
    WinogradParams p;
    p.out = reinterpret_cast<char*>(out);
    p.in_pixel = use_.in.channels * 2;
    p.out_pixel = use_.out.channels * 2;
    p.fh = p.y1 = use_.out.height;
    p.fw = use_.out.width;
    p.sums = sums;
    p.outside = outside_.as<const char>();
    for (int g = 0; g < groups_; ++g) {
      const bool last = g + 1 == groups_;
      p.in = reinterpret_cast<const char*>(in + g * C);
      p.in_stats = use_.normalized ? stats + g * C : nullptr;
      p.w = weights_[static_cast<std::size_t>(g)].as<const uint4>();
      p.bias = (last ? bias_ : zeros_).as<const float>();
      p.last_piece = last ? last_piece_ : 7;
      kernel(g)<<<grid_, winograd::kThreads, kShared, stream>>>(p);
    }
  }

 private:
  using Kernel = void (*)(WinogradParams);
  static constexpr int kShared = WinogradLayer<C, true, true, true>::kShared;

  // Of the inputs of the last launch, less one (WinogradParams::last_piece); −1 if they cannot be repeated.
  // At 48 channels every input is there.
  static int last_piece(const GmflowConv& c) {
    const int pieces = (c.cin - 1) % C / 8 + 1;
    if (C != 64) return 7;
    return c.cin % 8 == 0 && (pieces & (pieces - 1)) == 0 ? pieces - 1 : -1;
  }

  // Each launch after the first adds to what the one before has left; the last one sums what it writes.
  Kernel kernel(int g) const {
    static constexpr Kernel kernels[2][2][2]{
        {{winograd_kernel<C, false, false, false>, winograd_kernel<C, false, false, true>},
         {winograd_kernel<C, false, true, false>, winograd_kernel<C, false, true, true>}},
        {{winograd_kernel<C, true, false, false>, winograd_kernel<C, true, false, true>},
         {winograd_kernel<C, true, true, false>, winograd_kernel<C, true, true, true>}}};
    return kernels[use_.normalized][g > 0][use_.summed && g + 1 == groups_];
  }

  Use use_;
  int groups_, last_piece_;
  dim3 grid_;
  std::vector<DeviceBuffer> weights_;
  DeviceBuffer bias_, zeros_, outside_;
};

// --- Direct sums ---

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p);

template <int Kc, int CT, int KH, int S, int Rows, In I>
void launch_conv(dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  conv_kernel<Kc, CT, KH, S, Rows, I, Acc::kMixed>
      <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}
template <int CT>
void launch_stem(dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  stem_kernel<CT, Acc::kF16><<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

// What chooses the kernel: the convolution, the slice of its inputs, a normalized read.
struct Shape {
  int kernel = 3;
  int stride = 1;
  int kc = 32;
  bool norm = false;

  int rows() const { return kernel == 7 ? kStemRows : kernel == 3 && stride == 2 ? 1 : 2; }
};

template <int Kc, int KH, int S, int Rows, In I>
Launch by_tile(int ct) {
  if (ct == 16) return launch_conv<Kc, 16, KH, S, Rows, I>;
  if (ct == 32) return launch_conv<Kc, 32, KH, S, Rows, I>;
  return nullptr;
}

Launch pick(const Shape& s, int ct) {
  if (s.kernel == 7) return ct == 64 ? launch_stem<64> : ct == 32 ? launch_stem<32> : nullptr;
  if (s.kernel == 3 && s.stride == 1) {
    if (s.kc == 64)
      return s.norm ? by_tile<64, 3, 1, 2, In::kNorm>(ct) : by_tile<64, 3, 1, 2, In::kPlain>(ct);
    return s.norm ? by_tile<32, 3, 1, 2, In::kNorm>(ct) : by_tile<32, 3, 1, 2, In::kPlain>(ct);
  }
  if (s.norm) return nullptr;
  if (s.kernel == 3) return s.kc == 32 ? by_tile<32, 3, 2, 1, In::kPlain>(ct) : nullptr;
  if (s.kernel != 1) return nullptr;
  if (s.stride == 1)
    return s.kc == 64 ? by_tile<64, 1, 1, 2, In::kPlain>(ct) : by_tile<32, 1, 1, 2, In::kPlain>(ct);
  return s.kc == 64 ? by_tile<64, 1, 2, 2, In::kPlain>(ct) : by_tile<32, 1, 2, 2, In::kPlain>(ct);
}

// A block's shared memory: the input tile, or the output and the statistics reduction.
int smem_of(const Shape& s, int ct) {
  const int th = kWarps * s.rows();
  const int out = th * kTW * (ct + 8) * 2 + kReduceBytes;
  if (s.kernel == 7) return std::max(kThreads * kStemLds * 2 + 3 * kStemPatchRows * kStemPatchCols * 2, out);
  const int gs = s.kernel == 1 ? 1 : s.stride;
  const int in = ((th - 1) * gs + s.kernel) * ((kTW - 1) * gs + s.kernel) * (s.kc + 8) * 2;
  return std::max(in, out);
}

class Direct final : public Unit {
 public:
  bool build(const GmflowBackbone& b, const GmflowConv& c, const Use& use, const Card& card,
             std::string& error) {
    // The stride-2 halo takes the 3 × 3 input tile beyond 48 KiB with Kc = 64.
    const bool stem = c.kernel == 7, strided = c.kernel == 3 && use.stride == 2;
    const Shape shape{.kernel = c.kernel,
                      .stride = use.stride,
                      .kc = !strided && c.cin % 64 == 0 ? 64 : 32,
                      .norm = use.normalized};
    grid_ = dim3(rounded_up(use.out.width, kTW), rounded_up(use.out.height, kWarps * shape.rows()));
    const int ct = tile(shape, c.cout, parts(), card.sms);
    launch_ = c.cout % ct == 0 && c.cout <= kMaxChannels ? pick(shape, ct) : nullptr;
    smem_ = smem_of(shape, ct);
    if (launch_ == nullptr || smem_ > kSmemLimit) {
      error = "no kernel for this convolution";
      return false;
    }
    grid_.z = static_cast<unsigned>(c.cout / ct);
    if (!load(weights_, packed(c, ct), error) || !load(bias_, c.bias, error)) return false;
    p_ = {.in_ld = use.in.channels,
          .ih = use.in.height,
          .iw = use.in.width,
          .out_ld = use.out.channels,
          .oh = use.out.height,
          .ow = use.out.width,
          .w = weights_.as<const uint4>(),
          .bias = bias_.as<const float>(),
          .cin = stem ? kStemK : c.cin};
    if (stem) {
      p_.normalize_image = b.stem_input == onnx::GmflowStemInput::kNormalizeF16;
      std::ranges::copy(b.pad, p_.pad);
      std::ranges::copy(b.deviation, p_.deviation);
    }
    return true;
  }

  int parts() const override { return static_cast<int>(grid_.x * grid_.y); }
  void launch(cudaStream_t stream, const __half* in, const float2* stats, __half* out,
              float* sums) const override {
    Params p = p_;
    p.in = in;
    p.in_stats = stats;
    p.out = out;
    p.sums = sums;
    launch_(grid_, smem_, stream, p);
  }

 private:
  static constexpr int kSmemLimit = 48 * 1024;

  // The output channel tile: the widest that leaves two waves of blocks on the card.
  static int tile(const Shape& s, int cout, long cells, int sms) {
    for (int ct = s.kernel == 7 ? 64 : 32; ct >= 32; ct /= 2)
      if (cout % ct == 0 && cells * (cout / ct) >= 2L * sms) return ct;
    return s.kernel == 7 ? 32 : 16;
  }
  // The 7 × 7 is a 1 × 1 of 160 inputs, k = tap · 3 + plane, what stem_kernel's unfolding lines up with.
  static std::vector<std::uint32_t> packed(const GmflowConv& c, int ct) {
    const bool stem = c.kernel == 7;
    const int taps = stem ? 1 : c.kernel * c.kernel;
    const int real = stem ? onnx::kGmflowStemTaps : c.cin;
    conv_native::Dense dense{.cout = c.cout, .taps = taps, .cin = stem ? kStemK : c.cin, .w = {}, .bias = {}};
    const auto rows = static_cast<std::size_t>(c.cout * taps);
    const auto from = static_cast<std::size_t>(real), to = static_cast<std::size_t>(dense.cin);
    dense.w.resize(rows * to, __float2half_rn(0.F));
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t i = 0; i < from; ++i)
        dense.w[row * to + i] = __float2half_rn(c.weights[row * from + i]);
    return conv_native::packed_weights(dense, ct);
  }

  Launch launch_ = nullptr;
  int smem_ = 0;
  dim3 grid_;
  Params p_;
  DeviceBuffer weights_, bias_;
};

template <int C>
std::unique_ptr<Unit> resident(const GmflowConv& c, const Use& use, const Card& card, std::string& error) {
  auto unit = std::make_unique<Winograd<C>>(c, use, card);
  if (!unit->load(c, error)) return nullptr;
  return unit;
}

}  // namespace

std::unique_ptr<Unit> make_unit(const GmflowBackbone& backbone, const GmflowConv& conv, const Use& use,
                                const Card& card, std::string& error) {
  if (card.resident) {
    if (Stem::takes(conv, use)) {
      auto unit = std::make_unique<Stem>(use, card);
      if (!unit->load(backbone, conv, error)) return nullptr;
      return unit;
    }
    if (Winograd<48>::takes(conv, use)) return resident<48>(conv, use, card, error);
    if (Winograd<64>::takes(conv, use)) return resident<64>(conv, use, card, error);
  }
  auto unit = std::make_unique<Direct>();
  if (!unit->build(backbone, conv, use, card, error)) return nullptr;
  return unit;
}

}  // namespace kirari::gpu::cuda::gmflow_backbone
