// The fused MLP of native GMFlow (nets/gmflow/net.h): the weights of each layer packed once into a stream of
// stages for the kernel's ring (nets/gmflow/mlp.cuh), and each launch split according to its grid: the hidden
// layer is shared between several blocks (splits) when the token blocks do not fill the card.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/mlp.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"

namespace kirari::gpu::cuda {
namespace {

namespace gm = gmflow_mlp;
using onnx::GmflowMlp;
using onnx::GmflowMlpLayer;

static_assert(gm::kChannels == onnx::kGmflowMlpChannels && gm::kHiddenTile == onnx::kGmflowMlpHiddenTile);

constexpr int kMaxSplits = 8;
constexpr int kHalfLayers = 5;  // of the six, in f16 sums with halves; the last one gives the features

// The kernel reads and writes the tokens by 16 bytes (cp.async, uint4): a buffer offset in a shared workspace
// must stay aligned.
bool aligned16(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}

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

// A layer's stream of stages, in the order the kernel takes them (mlp.cuh): for each pair of slices of 64
// hidden channels, 8 stages of W1 (k steps 2i and 2i + 1 of one slice then of the other, 4 pairs of tiles, 32
// lanes) then 4 stages of W2 (two k steps of a slice, 8 pairs, 32 lanes).
std::vector<uint4> stages(const GmflowMlpLayer& layer, int hidden) {
  const std::vector<__half> w1 = to_half(layer.w1);  // [hidden][256]
  const std::vector<__half> w2 = to_half(layer.w2);  // [128][hidden]
  std::vector<uint4> out;
  const int pairs = hidden / (2 * gm::kHiddenTile);
  out.reserve(static_cast<std::size_t>(pairs) * gm::kPairStages * gm::kStageVec);
  for (int c = 0; c < 2 * pairs; c += 2) {
    for (int ks = 0; ks < gm::kK1; ks += 2)
      for (int part = 0; part < 2; ++part)
        for (int kl = 0; kl < 2; ++kl)
          for (int np = 0; np < gm::kNP1; ++np)
            for (int lane = 0; lane < 32; ++lane)
              out.push_back(
                  fragment(w1, gm::kIn, (c + part) * gm::kHiddenTile + 16 * np, 16 * (ks + kl), lane));
    for (int part = 0; part < 2; ++part)
      for (int j = 0; j < gm::kK2; ++j)
        for (int np = 0; np < gm::kNP2; ++np)
          for (int lane = 0; lane < 32; ++lane)
            out.push_back(fragment(w2, hidden, 16 * np, (c + part) * gm::kHiddenTile + 16 * j, lane));
  }
  return out;
}

// The shared memory beyond 48 KB, and its share of L1 at the highest so that two blocks fit per SM.
template <gm::Acc A>
cudaError_t prepare_kernel() {
  const auto kernel = gm::mlp_kernel<A>;
  if (const cudaError_t e =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, gm::kSmemBytes);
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
  explicit Net(long max_tokens) : max_tokens_(max_tokens) {}

  bool build(const GmflowMlp& mlp, std::string& error, bool halves) {
    if (!fits(mlp)) {
      error = "GMFlow MLP: 128 channels, hidden layer by 1024 and weights at their size expected";
      return false;
    }
    hidden_ = mlp.hidden;
    halves_ = halves;
    if (!prepare_device(error)) return false;
    if (!upload_layers(mlp, error)) return false;
    partial_floats_ = partial_floats();
    return sent(partial_.allocate(static_cast<std::size_t>(partial_floats_) * sizeof(float)), error);
  }

  std::int64_t workspace_bytes() const override { return partial_floats_ * 4; }

  cudaError_t run(cudaStream_t stream, int layer, const void* x, const void* message, void* out,
                  long tokens) const override {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || x == nullptr || message == nullptr ||
        out == nullptr || tokens < 1 || tokens > max_tokens_ || !aligned16(x) || !aligned16(message) ||
        !aligned16(out))
      return cudaErrorInvalidValue;
    const Layer& l = layers_[static_cast<std::size_t>(layer)];
    const bool halves = halves_ && layer < kHalfLayers;
    const long blocks = (tokens + gm::kTokens - 1) / gm::kTokens;
    gm::Params p;
    p.x = static_cast<const __half*>(x);
    p.message = static_cast<const __half*>(message);
    p.out = static_cast<__half*>(out);
    p.tokens = tokens;
    p.hidden = hidden_;
    p.splits = halves ? 1 : splits_for(blocks);
    p.partial = p.splits > 1 ? partial_.as<float>() : nullptr;
    p.w = l.w.as<const uint4>();
    p.gamma = l.gamma.as<const float>();
    p.beta = l.beta.as<const float>();
    p.eps = l.eps;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(p.splits));
    if (halves)
      gm::mlp_kernel<gm::Acc::kF16><<<grid, gm::kThreads, gm::kSmemBytes, stream>>>(p);
    else
      gm::mlp_kernel<gm::Acc::kF32><<<grid, gm::kThreads, gm::kSmemBytes, stream>>>(p);
    if (p.splits > 1) gm::finish_kernel<<<static_cast<unsigned>((tokens + 7) / 8), 256, 0, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  bool prepare_device(std::string& error) {
    int device = 0, sms = 0, optin = 0;
    if (!sent(cudaGetDevice(&device), error) ||
        !sent(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), error) ||
        !sent(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), error))
      return false;
    if (gm::kSmemBytes > optin) {
      error = "GMFlow MLP: the card lacks the shared memory of this block";
      return false;
    }
    resident_ = static_cast<long>(sms) * std::min(optin / gm::kSmemBytes, 2);
    if (!sent(prepare_kernel<gm::Acc::kF32>(), error)) return false;
    return !halves_ || sent(prepare_kernel<gm::Acc::kF16>(), error);
  }

  bool upload_layers(const GmflowMlp& mlp, std::string& error) {
    layers_ = std::vector<Layer>(mlp.layers.size());
    for (std::size_t i = 0; i < mlp.layers.size(); ++i) {
      const GmflowMlpLayer& from = mlp.layers[i];
      const std::vector<uint4> packed = stages(from, hidden_);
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
    // Every split (kMaxSplits) keeps whole pairs of slices.
    if (mlp.channels != gm::kChannels || mlp.hidden < 1 ||
        mlp.hidden % (2 * kMaxSplits * gm::kHiddenTile) != 0 || mlp.layers.empty())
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

  // The hidden layer split into enough shares to fill the card once.
  int splits_for(long blocks) const {
    int s = 1;
    while (s < kMaxSplits && blocks * s < resident_) s *= 2;
    return s;
  }

  // The number of shares: s > 1 only if blocks · s / 2 < resident, hence tokens · s < 2 · resident · tokens
  // per block; and s ≤ 8.
  std::int64_t partial_floats() const {
    const std::int64_t most = std::min<std::int64_t>(2 * std::int64_t{resident_} * gm::kTokens,
                                                     std::int64_t{kMaxSplits} * max_tokens_);
    return most * gm::kChannels;
  }

  long max_tokens_;
  int hidden_ = 0;
  long resident_ = 1;  // the blocks that run together on the card: two per SM, one on Turing
  bool halves_ = false;
  std::vector<Layer> layers_;
  std::int64_t partial_floats_ = 0;
  DeviceBuffer partial_;
};

}  // namespace

std::unique_ptr<GmflowMlpNet> GmflowMlpNet::create(const onnx::GmflowMlp& mlp, long max_tokens,
                                                   std::string& error, bool halves) {
  if (max_tokens < 1) {
    error = "GMFlow MLP: at least one token";
    return nullptr;
  }
  auto net = std::make_unique<Net>(max_tokens);
  if (!net->build(mlp, error, halves)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
