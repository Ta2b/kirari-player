// The fused MLP of native GMFlow (nets/gmflow/net.h): the weights of each layer packed once into a stream of
// stages for the kernel's ring (nets/gmflow/mlp.cuh), and each launch split according to its grid: the hidden
// layer is shared between several blocks (splits) when the token blocks do not fill the card.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/mlp.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "gpu/nvidia/tuned_device.h"

namespace kirari::gpu::cuda {
namespace {

namespace gm = gmflow_mlp;
using onnx::GmflowMlp;
using onnx::GmflowMlpLayer;

static_assert(gm::kChannels == onnx::kGmflowMlpChannels && gm::kHiddenTile == onnx::kGmflowMlpHiddenTile);

constexpr int kMaxSplits = 8;
constexpr int kLastFastScaleLayer = 5;

// The kernel reads and writes the tokens by 16 bytes (cp.async, uint4): a buffer offset in a shared workspace
// must stay aligned.
bool aligned16(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}
constexpr int kDefaultSmem = 48 * 1024;

// A lane's B fragment for the pair of n8 tiles [n0, n0 + 16) at k step [k0, k0 + 16), w FP16 [n][ld] (output
// n, input k): b0 = (k 2t, 2t + 1) and b1 = (k 2t + 8, 2t + 9) of output n0 + g, then of output n0 + 8 + g.
uint4 fragment(const std::vector<__half>& w, int ld, int n0, int k0, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const auto bits = [&](int n, int k) -> std::uint32_t {
    return __half_as_ushort(
        w[static_cast<std::size_t>(n) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(k)]);
  };
  std::uint32_t v[4];
  for (int j = 0; j < 2; ++j) {
    const int n = n0 + 8 * j + g;
    v[2 * j] = bits(n, k0 + 2 * t) | (bits(n, k0 + 2 * t + 1) << 16U);
    v[2 * j + 1] = bits(n, k0 + 2 * t + 8) | (bits(n, k0 + 2 * t + 9) << 16U);
  }
  return make_uint4(v[0], v[1], v[2], v[3]);
}

std::vector<__half> to_half(const std::vector<float>& from) {
  std::vector<__half> out(from.size());
  std::ranges::transform(from, out.begin(), [](float v) { return __float2half_rn(v); });
  return out;
}

// A layer's stream of stages, in the order the kernel takes them: for each slice c of 64 hidden channels, 8
// stages of W1 (k steps 2i and 2i + 1, 4 pairs of tiles, 32 lanes) then 4 stages of W2 (k step j of the
// slice, 8 pairs, 32 lanes).
std::vector<uint4> stages(const GmflowMlpLayer& layer, int hidden, bool paired) {
  const std::vector<__half> w1 = to_half(layer.w1);  // [hidden][256]
  const std::vector<__half> w2 = to_half(layer.w2);  // [128][hidden]
  std::vector<uint4> out;
  out.reserve(static_cast<std::size_t>(hidden / gm::kHiddenTile) * gm::kChunkStages * gm::kStageVec);
  const int group = paired ? 2 : 1;
  for (int c = 0; c < hidden / gm::kHiddenTile; c += group) {
    // In a group of two, the W1 stages at the same K are adjacent; W2 keeps its order.
    for (int ks = 0; ks < gm::kK1; ks += 2)
      for (int part = 0; part < group; ++part)
        for (int kl = 0; kl < 2; ++kl)
          for (int np = 0; np < gm::kNP1; ++np)
            for (int lane = 0; lane < 32; ++lane)
              out.push_back(
                  fragment(w1, gm::kIn, (c + part) * gm::kHiddenTile + 16 * np, 16 * (ks + kl), lane));
    for (int part = 0; part < group; ++part)
      for (int j = 0; j < gm::kK2; ++j)
        for (int np = 0; np < gm::kNP2; ++np)
          for (int lane = 0; lane < 32; ++lane)
            out.push_back(fragment(w2, hidden, 16 * np, (c + part) * gm::kHiddenTile + 16 * j, lane));
  }
  return out;
}

template <int Warps, bool Paired = false, gm::Acc A = gm::Acc::kF32>
void launch(dim3 grid, cudaStream_t stream, const gm::Params& p) {
  constexpr auto smem = Paired ? gm::Block<Warps>::kWideSmemBytes : gm::Block<Warps>::kSmemBytes;
  gm::mlp_kernel<Warps, A, Paired><<<grid, gm::Block<Warps>::kThreads, smem, stream>>>(p);
}

// The kernel of the requested block, set up for its shared memory (beyond 48 KB, and the shared memory
// carveout at its highest for two blocks per SM).
template <int Warps, bool Paired = false, gm::Acc A = gm::Acc::kF32>
cudaError_t prepare_kernel() {
  const auto kernel = gm::mlp_kernel<Warps, A, Paired>;
  constexpr auto smem = Paired ? gm::Block<Warps>::kWideSmemBytes : gm::Block<Warps>::kSmemBytes;
  if (const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      e != cudaSuccess)
    return e;
  return cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                              cudaSharedmemCarveoutMaxShared);
}

struct Layer {
  DeviceBuffer w, gamma, beta;
  float eps = 1e-5F;
};

class Net final : public GmflowMlpNet {
 public:
  Net(GmflowMlpBlock block, long max_tokens)
      : warps_(block == GmflowMlpBlock::k128 ? 8 : 4),
        max_tokens_(max_tokens),
        compact_requested_(block == GmflowMlpBlock::k96Fast) {}

  bool build(const GmflowMlp& mlp, std::string& error, bool fast) {
    if (!fits(mlp)) {
      error = "GMFlow MLP: 128 channels, hidden layer by 64 and weights at their size expected";
      return false;
    }
    hidden_ = mlp.hidden;
    if (!prepare_device(fast, error)) return false;
    if (!prepare_compact(error)) return false;
    if (!upload_layers(mlp, error)) return false;
    partial_floats_ = partial_floats();
    if (!sent(partial_.allocate(static_cast<std::size_t>(partial_floats_) * sizeof(float)), error))
      return false;
    return prepare_compact_strict(error);
  }

  std::int64_t workspace_bytes() const override { return partial_floats_ * 4; }

  cudaError_t run(cudaStream_t stream, int layer, const void* x, const void* message, void* out,
                  long tokens) const override {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || x == nullptr || message == nullptr ||
        out == nullptr || tokens < 1 || tokens > max_tokens_ || !aligned16(x) || !aligned16(message) ||
        !aligned16(out))
      return cudaErrorInvalidValue;
    const Layer& l = layers_[static_cast<std::size_t>(layer)];
    const bool fast = fast_ && layer < kLastFastScaleLayer;
    const bool compact = fast && compact_fast_ && tokens == max_tokens_;
    const long block_tokens = compact ? gm::CompactBlock::kTokens : tokens_per_block();
    const long blocks = (tokens + block_tokens - 1) / block_tokens;
    gm::Params p;
    p.x = static_cast<const __half*>(x);
    p.message = static_cast<const __half*>(message);
    p.out = static_cast<__half*>(out);
    p.tokens = tokens;
    p.hidden = hidden_;
    p.splits = fast ? 1 : splits_for(blocks);
    p.partial = p.splits > 1 ? partial_.as<float>() : nullptr;
    const bool compact_strict = compact_strict_ && !fast && tokens == max_tokens_ && p.splits == 1;
    p.w = l.w.as<const uint4>();
    p.gamma = l.gamma.as<const float>();
    p.beta = l.beta.as<const float>();
    p.eps = l.eps;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(p.splits));
    enqueue(grid, stream, p, fast, compact, compact_strict);
    if (p.splits > 1) gm::finish_kernel<<<static_cast<unsigned>((tokens + 7) / 8), 256, 0, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  void enqueue(dim3 grid, cudaStream_t stream, const gm::Params& p, bool fast, bool compact,
               bool compact_strict) const {
    if (compact_strict) {
      gm::mlp_compact_strict64<<<grid, gm::Block<4>::kThreads, gm::kCompactStrictSmem, stream>>>(p);
    } else if (compact) {
      gm::mlp_compact96<<<grid, gm::CompactBlock::kThreads, gm::kCompactSmem, stream>>>(p);
    } else if (fast) {
      launch<4, true, gm::Acc::kF16>(grid, stream, p);
    } else if (paired_) {
      launch<4, true>(grid, stream, p);
    } else if (warps_ == 8) {
      launch<8>(grid, stream, p);
    } else {
      launch<4>(grid, stream, p);
    }
  }

  bool prepare_device(bool fast, std::string& error) {
    int device = 0, optin = 0, major = 0, minor = 0;
    if (!sent(cudaGetDevice(&device), error) ||
        !sent(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device), error) ||
        !sent(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), error) ||
        !sent(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), error) ||
        !sent(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), error))
      return false;
    // Only the shape measured on the measurement card (tuned_card) and whose every split can group the slices
    // by two.
    const char* ab = std::getenv("KIRARI_AB_GMFLOW_MLP_PAIRS");  // env: bench
    paired_ = tuned_card(major, minor, sms_) && warps_ == 4 &&
              hidden_ % (2 * kMaxSplits * gm::kHiddenTile) == 0 &&
              (ab == nullptr || std::strcmp(ab, "0") != 0);
    const int smem = paired_ ? gm::Block<4>::kWideSmemBytes
                             : (warps_ == 8 ? gm::Block<8>::kSmemBytes : gm::Block<4>::kSmemBytes);
    if (smem > std::max(optin, kDefaultSmem)) {
      error = "GMFlow MLP: the card lacks the shared memory of this block";
      return false;
    }
    // Fast where its shape exists (the measurement card, slices grouped by two); elsewhere the ordinary
    // shape, without refusal.
    fast_ = fast && paired_;
    const cudaError_t prepared =
        paired_ ? prepare_kernel<4, true>() : (warps_ == 8 ? prepare_kernel<8>() : prepare_kernel<4>());
    if (!sent(prepared, error)) return false;
    if (fast_ && !sent(prepare_kernel<4, true, gm::Acc::kF16>(), error)) return false;
    return true;
  }

  bool compact_shape() const {
    return fast_ && compact_requested_ && hidden_ == gm::kCompactHidden && max_tokens_ == 4 * 72 * 120;
  }

  bool prepare_compact(std::string& error) {
    if (!compact_shape()) return true;
    const char* const compact = std::getenv("KIRARI_AB_GMFLOW_MLP_COMPACT96");  // env: bench
    if (compact != nullptr && std::strcmp(compact, "0") == 0) return true;
    const auto configured = cudaFuncSetAttribute(
        gm::mlp_compact96, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (configured == cudaErrorNotSupported || configured == cudaErrorInvalidValue) {
      static_cast<void>(cudaGetLastError());
      return true;
    }
    compact_fast_ = sent(configured, error);
    return compact_fast_;
  }

  bool prepare_compact_strict(std::string& error) {
    const bool strict_quarter =
        !fast_ && paired_ && sms_ == 60 && hidden_ == gm::kCompactHidden && max_tokens_ == 4 * 72 * 120;
    if ((!compact_shape() && !strict_quarter) || layers_.size() != kLastFastScaleLayer + 1) return true;
    const char* const enabled = std::getenv("KIRARI_AB_GMFLOW_MLP_STRICT64");  // env: bench
    if (enabled != nullptr && std::strcmp(enabled, "0") == 0) return true;
    const auto configured =
        cudaFuncSetAttribute(gm::mlp_compact_strict64, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
    if (configured == cudaErrorNotSupported || configured == cudaErrorInvalidValue) {
      static_cast<void>(cudaGetLastError());
      return true;
    }
    compact_strict_ = sent(configured, error);
    return compact_strict_;
  }

  bool upload_layers(const GmflowMlp& mlp, std::string& error) {
    layers_ = std::vector<Layer>(mlp.layers.size());
    for (std::size_t i = 0; i < mlp.layers.size(); ++i) {
      const GmflowMlpLayer& from = mlp.layers[i];
      const std::vector<uint4> packed = stages(from, hidden_, paired_);
      Layer& l = layers_[i];
      l.eps = from.epsilon;
      if (!sent(l.w.upload(packed.data(), packed.size() * sizeof(uint4)), error) ||
          !sent(l.gamma.upload(from.gamma.data(), from.gamma.size() * sizeof(float)), error) ||
          !sent(l.beta.upload(from.beta.data(), from.beta.size() * sizeof(float)), error))
        return false;
    }
    return true;
  }

  static bool fits(const GmflowMlp& mlp) {
    const auto c = static_cast<std::size_t>(mlp.channels), h = static_cast<std::size_t>(mlp.hidden);
    if (mlp.channels != gm::kChannels || mlp.hidden < gm::kHiddenTile || mlp.hidden % gm::kHiddenTile != 0 ||
        mlp.layers.empty())
      return false;
    return std::ranges::all_of(mlp.layers, [&](const GmflowMlpLayer& l) {
      return l.w1.size() == h * 2 * c && l.w2.size() == c * h && l.gamma.size() == c && l.beta.size() == c;
    });
  }

  static bool sent(cudaError_t result, std::string& error) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("GMFlow MLP: ") + cudaGetErrorString(result);
    return false;
  }

  long tokens_per_block() const { return static_cast<long>(warps_) * gm::kRows; }
  // The blocks that run together on the card.
  long resident() const { return static_cast<long>(sms_) * (warps_ == 8 ? 1 : 2); }

  // The hidden layer split into enough shares to fill the card once (8 at most, at least one slice per
  // share).
  int splits_for(long blocks) const {
    int s = 1;
    while (s < kMaxSplits && 2 * s <= hidden_ / gm::kHiddenTile && blocks * s < resident()) s *= 2;
    return s;
  }

  // The number of shares: s > 1 only if blocks · s / 2 < resident, hence tokens · s < 2 · resident · tokens
  // per block; and s ≤ 8.
  std::int64_t partial_floats() const {
    const std::int64_t most = std::min<std::int64_t>(2 * std::int64_t{resident()} * tokens_per_block(),
                                                     std::int64_t{kMaxSplits} * max_tokens_);
    return most * gm::kChannels;
  }

  int warps_;
  long max_tokens_;
  int hidden_ = 0;
  int sms_ = 1;
  bool paired_ = false;
  bool fast_ = false;
  bool compact_requested_ = false;
  bool compact_fast_ = false;
  bool compact_strict_ = false;
  std::vector<Layer> layers_;
  std::int64_t partial_floats_ = 0;
  DeviceBuffer partial_;
};

}  // namespace

std::unique_ptr<GmflowMlpNet> GmflowMlpNet::create(const onnx::GmflowMlp& mlp, long max_tokens,
                                                   GmflowMlpBlock block, std::string& error, bool fast) {
  if (max_tokens < 1) {
    error = "GMFlow MLP: at least one token";
    return nullptr;
  }
  auto net = std::make_unique<Net>(block, max_tokens);
  if (!net->build(mlp, error, fast)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
