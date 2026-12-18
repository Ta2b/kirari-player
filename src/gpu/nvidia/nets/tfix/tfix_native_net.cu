// Sections: Buffers and sizes; Choosing and launching the convolutions; Kernels specific to TemporalFix;
// Layers and pieces; The network.
//
// Native TemporalFix (tfix_native_net.h): the layers of each piece planned once (input channel slice, output
// channel tile, split K, grid), their weights packed in the order of the mma's B fragments
// (conv_native::pack), then one launch per layer. The six supports of a block go in one batch
// (Params::batch). The activations between two layers alternate between two buffers of the work zone; a
// ResConv's input therefore stays readable for its residual addition. The partial sums of a split-K layer go
// into a third buffer, after the two.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/rife/plan.h"
#include "gpu/nvidia/nets/tfix/tfix_fused.cuh"
#include "gpu/nvidia/nets/tfix/tfix_glue_conv.h"
#include "gpu/nvidia/nets/tfix/tfix_head.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

// --- Buffers and sizes ---

// The head's input at stride 24 (fused head): its 25 channels without the time or the padding.
constexpr int kHeadCompactLd = 24;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// The ways to launch a layer: 3 × 3 at stride 1, at stride 2, or at stride 2 from the three planes of an
// image (the encoder's first layer).
enum class Kind : std::uint8_t { kSame, kHalf, kImage };

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p);

// --- Choosing and launching the convolutions ---

template <int Kc, int CT, int S, int Rows, cn::In I, cn::Acc A>
void launch_one(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p) {
  cn::conv_kernel<Kc, CT, 3, S, Rows, I, cn::Out::kNhwc, A, false, true>
      <<<grid, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

// The 64-column tile only exists with f16 sums: in f32 or mixed, its 128 registers of f32 accumulators spill.
template <int Kc, int S, int Rows, cn::In I, cn::Acc A>
Launch by_tile(int ct) {
  if (ct == 16) return launch_one<Kc, 16, S, Rows, I, A>;
  if (ct == 32) return launch_one<Kc, 32, S, Rows, I, A>;
  if constexpr (A == cn::Acc::kF16) {
    if (ct == 64) return launch_one<Kc, 64, S, Rows, I, A>;
  }
  return nullptr;
}

template <cn::Acc A>
Launch pick(Kind kind, int kc, int ct) {
  using cn::In;
  switch (kind) {
    case Kind::kSame:
      if (kc == 16) return by_tile<16, 1, 2, In::kNhwc, A>(ct);
      if (kc == 32) return by_tile<32, 1, 2, In::kNhwc, A>(ct);
      if (kc == 64) return by_tile<64, 1, 2, In::kNhwc, A>(ct);
      return nullptr;
    case Kind::kHalf:
      if (kc == 16) return by_tile<16, 2, 1, In::kNhwc, A>(ct);
      if (kc == 32) return by_tile<32, 2, 1, In::kNhwc, A>(ct);
      return nullptr;
    case Kind::kImage:
      return kc == 16 ? by_tile<16, 2, 1, In::kImage, A>(ct) : nullptr;
  }
  return nullptr;
}

// Rows per warp: 1 at stride 2 (input tile of 8 × 32 outputs under 48 KB), 2 at stride 1.
int rows_of(Kind kind) {
  return kind == Kind::kSame ? 2 : 1;
}
int stride_of(Kind kind) {
  return kind == Kind::kSame ? 1 : 2;
}

// The end of a split-K layer (conv_native::reduce_kernel), one image of the batch per blockIdx.y; width:
// channels of the z grid of one image.
void launch_reduce(int width, int batch, cudaStream_t stream, const cn::BatchParams& p) {
  const long count = static_cast<long>(p.oh) * p.ow * (width / 8);
  const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(batch));
  cn::reduce_kernel<cn::Out::kNhwc, true><<<grid, 256, 0, stream>>>(p, width);
}

// The encoder's features: its last convolution (per pixel at stride 8, 4 channels, ih × iw) enlarged to h ×
// w, the graph's half-pixel linear Resize, in four planes.
// --- Kernels specific to TemporalFix ---

__global__ void traits_kernel(const __half* in, int ih, int iw, __half* out, int h, int w) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= w || y >= h) return;
  const tfix::Axis ax = tfix::resize_axis(x, iw, w);
  const tfix::Axis ay = tfix::resize_axis(y, ih, h);
  const tfix::View v{const_cast<__half*>(in), 1,
                     8};  // NOLINT(cppcoreguidelines-pro-type-const-cast) read only
  const long long plane = static_cast<long long>(h) * w;
  for (int c = 0; c < kernels::kTfixTraits; ++c)
    out[c * plane + static_cast<long long>(y) * w + x] = __float2half_rn(tfix::resized(v, c, iw, ax, ay));
}

// The head's last layer (one channel, without activation or residual), f32 sums on the CUDA cores; the
// 16-channel Tensor Core tile would do sixteen times the useful work there. Four threads per point, each
// eight channels read in 16 bytes: a lane group's reads are contiguous (one thread per point scattered them
// at a stride of 64 bytes). The four sums meet by lane exchanges; the first thread writes the point (the
// channel then seven zeros). w: [9][32], in at stride 32, out at stride 8.
constexpr int kSingleCin = 32;
constexpr int kSingleLanes = kSingleCin / 8;
constexpr int kSingleRow = 128;  // threads per block row: 32 points
constexpr int kSingleRows = 2;
static_assert(kernels::tfix_out_ld(1, true) == 8, "single_kernel writes 8 channels per point");

__global__ void __launch_bounds__(kSingleRow* kSingleRows)
    single_kernel(const __half* in, __half* out, const float* w, float bias, int h, int width) {
  __shared__ float taps[9 * kSingleCin];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  for (int i = tid; i < 9 * kSingleCin; i += static_cast<int>(blockDim.x * blockDim.y)) taps[i] = w[i];
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x) % kSingleLanes;
  const int x = static_cast<int>(blockIdx.x) * (kSingleRow / kSingleLanes) +
                static_cast<int>(threadIdx.x) / kSingleLanes;
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  const bool inside = x < width && y < h;
  const long plane = static_cast<long>(h) * width;
  const __half* image = in + static_cast<long>(blockIdx.z) * plane * kSingleCin + lane * 8;
  float sum = 0.F;
  if (inside) {
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int sy = y + tap / 3 - 1;
      const int sx = x + tap % 3 - 1;
      if (sy < 0 || sy >= h || sx < 0 || sx >= width) continue;
      const uint4 v =
          *reinterpret_cast<const uint4*>(image + (static_cast<long>(sy) * width + sx) * kSingleCin);
      const auto* pairs = reinterpret_cast<const __half2*>(&v);
      const float* t = taps + tap * kSingleCin + lane * 8;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(pairs[k]);
        sum += f.x * t[2 * k] + f.y * t[2 * k + 1];
      }
    }
  }
  // The whole warp exchanges, outside included (zero sums): the four threads of a point are neighbours.
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
  if (!inside || lane != 0) return;
  const __half2 first = __halves2half2(__float2half_rn(sum + bias), __float2half_rn(0.F));
  const __half2 zero = __float2half2_rn(0.F);
  uint4 point;
  auto* pairs = reinterpret_cast<__half2*>(&point);
  pairs[0] = first;
  pairs[1] = zero;
  pairs[2] = zero;
  pairs[3] = zero;
  *reinterpret_cast<uint4*>(out + static_cast<long>(blockIdx.z) * plane * 8 +
                            (static_cast<long>(y) * width + x) * 8) = point;
}

// --- Layers and pieces ---

struct Layer {
  Kind kind = Kind::kSame;
  Launch launch = nullptr;
  int kc = 16, ct = 16, tiles = 1, ksplit = 1;
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, cin = 0;
  bool residual = false;
  bool activation = false;
  bool single = false;  // single_kernel: f32 weights [9][cin] in w, bias in single_bias
  float single_bias = 0.F;
  DeviceBuffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  // The first layer of blocks 1 and 2, glue included (tfix_glue_conv.h); null: the glue writes X.
  TfixGlueConvLaunch glue = nullptr;
};

// The layers of a piece and its work zone: two buffers of peak bytes, then the partial sums.
struct Piece {
  std::vector<Layer> layers;
  int batch = 1;
  std::int64_t peak = 0;
  std::int64_t partial = 0;
  std::int64_t bytes() const { return 2 * peak + partial; }
};

// The weights and bias of a layer, the residual's factor folded in: w[o] · s, b[o] · s; zeros in the channel
// padding.
struct Folded {
  const RifeNativeConv& conv;
  float factor(int o) const { return conv.scale.empty() ? 1.F : conv.scale[static_cast<std::size_t>(o)]; }
  float weight(int o, int tap, int c) const {
    if (o >= conv.cout || c >= conv.cin) return 0.F;
    return conv.weights[(static_cast<std::size_t>(o) * 9 + tap) * conv.cin + c] * factor(o);
  }
  float bias(int o) const {
    return o >= conv.cout ? 0.F : conv.bias[static_cast<std::size_t>(o)] * factor(o);
  }
};

// A weight upload: false, with the error, if it failed.
bool uploaded(cudaError_t result, std::string& error) {
  if (result == cudaSuccess) return true;
  static_cast<void>(cudaGetLastError());
  error = std::string("native TemporalFix weights: ") + cudaGetErrorString(result);
  return false;
}

// The head's last layer (one channel, without activation or residual, 32 input channels at stride 32) goes to
// single_kernel.
bool takes_single(const RifeNativeConv& conv, const Layer& layer) {
  return conv.cout == 1 && layer.kind == Kind::kSame && conv.scale.empty() && conv.slope.empty() &&
         layer.cin == kSingleCin && layer.in_ld == kSingleCin;
}

// The head's last layer through single_kernel: its f32 weights [9][cin] and its bias.
bool build_single(const Folded& folded, Layer& layer, std::string& error) {
  layer.single = true;
  layer.out_ld = kernels::tfix_out_ld(1, true);
  layer.single_bias = folded.bias(0);
  const int cin = layer.cin;
  std::vector<float> taps(static_cast<std::size_t>(9) * cin);
  for (int tap = 0; tap < 9; ++tap)
    for (int c = 0; c < cin; ++c) taps[static_cast<std::size_t>(tap) * cin + c] = folded.weight(0, tap, c);
  return uploaded(layer.w.upload(taps.data(), taps.size() * sizeof(float)), error);
}

// --- The network ---

class Net final : public TfixNativeNet {
 public:
  Net(ConvSums sums, bool compact_head) : sums_(sums), compact_head_(compact_head) {
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess)
      static_cast<void>(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device));
    sms_ = std::max(sms_, 1);
  }

  // The layers of a piece: input ih × iw at stride in_ld (0: the image in planes), batch of batch images,
  // expected output out_h × out_w with out_channels channels.
  bool plan(const RifeNativePiece& piece, int ih, int iw, int in_ld, int batch, int out_h, int out_w,
            int out_channels, std::string& error) {
    Piece planned;
    planned.batch = batch;
    if (piece.empty()) {
      error = "empty piece";
      return false;
    }
    planned.layers = std::vector<Layer>(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
      const RifeNativeConv& conv = piece[i];
      Layer& layer = planned.layers[i];
      const bool last = i + 1 == piece.size();
      const bool image = in_ld == 0 && i == 0;
      if (conv.transposed || (conv.stride != 1 && conv.stride != 2)) {
        error = "layer " + std::to_string(i) + ": neither 3 × 3 of stride 1 nor of stride 2";
        return false;
      }
      layer.cin = pad16(conv.cin);
      layer.in_ld = image ? 0 : in_ld;
      if (image ? conv.cin != 3 || conv.stride != 2 : layer.cin != in_ld) {
        error = "layer " + std::to_string(i) + ": " + std::to_string(conv.cin) +
                " channels for a stride of " + std::to_string(in_ld);
        return false;
      }
      layer.kind = image ? Kind::kImage : conv.stride == 2 ? Kind::kHalf : Kind::kSame;
      layer.ih = ih;
      layer.iw = iw;
      layer.oh = conv.stride == 2 ? (ih - 1) / 2 + 1 : ih;
      layer.ow = conv.stride == 2 ? (iw - 1) / 2 + 1 : iw;
      if (!build(conv, layer, last, batch, planned.partial, error)) return false;
      ih = layer.oh;
      iw = layer.ow;
      in_ld = layer.out_ld;
      const std::int64_t bytes = std::int64_t{batch} * layer.oh * layer.ow * layer.out_ld * 2;
      if (!last) planned.peak = std::max(planned.peak, align256(bytes));
      if (last && (layer.oh != out_h || layer.ow != out_w || conv.cout != out_channels)) {
        error = "output size or channels";
        return false;
      }
    }
    pieces_.push_back(std::move(planned));
    return true;
  }
  // The place of an absent piece (a window's encoder): run refuses it.
  void skip() { pieces_.emplace_back(); }

  // The encoder: its zone, then the output of its last layer (h × w at stride 8) before its enlargement.
  std::int64_t encoder_bytes() const {
    if (pieces_.empty() || pieces_[0].layers.empty()) return 0;
    const Layer& last = pieces_[0].layers.back();
    return pieces_[0].bytes() + align256(std::int64_t{last.oh} * last.ow * last.out_ld * 2);
  }
  std::int64_t encoder_workspace_bytes() const override { return encoder_bytes(); }
  std::int64_t workspace_bytes() const override {
    std::int64_t most = encoder_bytes();
    for (std::size_t i = 1; i < pieces_.size(); ++i) {
      if (!uses_fused_head(i)) most = std::max(most, pieces_[i].bytes());
    }
    return most;
  }
  ConvSums sums() const override { return sums_; }
  // Stride 24 only exists for the fused head with f16 sums (tfix_head.cu); the layer-by-layer head reads the
  // convolutions' stride 32.
  int head_in_ld() const override {
    const bool fused = uses_fused_head(static_cast<std::size_t>(kernels::kTfixLevels) + 1);
    return compact_head_ && fused && sums_ == ConvSums::kF16 ? kHeadCompactLd
                                                             : kernels::tfix_in_ld(kernels::kTfixConf, true);
  }

  cudaError_t encode(cudaStream_t stream, const void* image, void* traits, void* workspace) const override {
    if (pieces_.empty() || pieces_[0].layers.empty()) return cudaErrorInvalidValue;
    const Layer& last = pieces_[0].layers.back();
    auto* low = reinterpret_cast<__half*>(static_cast<std::uint8_t*>(workspace) + pieces_[0].bytes());
    if (cudaError_t e = run(stream, 0, image, low, workspace); e != cudaSuccess) return e;
    const int h = pieces_[0].layers.front().ih;
    const int w = pieces_[0].layers.front().iw;
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned>((w + 15) / 16), static_cast<unsigned>((h + 15) / 16));
    traits_kernel<<<grid, block, 0, stream>>>(low, last.oh, last.ow, static_cast<__half*>(traits), h, w);
    return cudaGetLastError();
  }
  cudaError_t window(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const override {
    if (k < 0 || k > kernels::kTfixLevels) return cudaErrorInvalidValue;
    const auto index = static_cast<std::size_t>(k) + 1;
    if (uses_fused_head(index)) {
      const Layer& first = pieces_[index].layers.front();
      return head_->run(stream, x, y, first.ih, first.iw, pieces_[index].batch, head_in_ld());
    }
    return run(stream, index, x, y, workspace);
  }
  bool glues(int k) const override {
    const auto index = static_cast<std::size_t>(k) + 1;
    return k >= 1 && k < kernels::kTfixLevels && index < pieces_.size() && !pieces_[index].layers.empty() &&
           pieces_[index].layers.front().glue != nullptr;
  }
  cudaError_t window_glued(cudaStream_t stream, int k, const TfixShape& shape, void* y,
                           void* workspace) const override {
    if (!glues(k)) return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(k) + 1, nullptr, y, workspace, &shape, k);
  }
  // The fused head (tfix_head.h), if the head has its shape; otherwise, it goes layer by layer.
  void fuse_head(std::unique_ptr<TfixHead> head) { head_ = std::move(head); }
  // The glue of blocks 1 and 2 fused into their first layer, if it has the shape: 3 × 3 at stride 2 over 32
  // channels in one slice, without split K or residual.
  void fuse_glue() {
    for (int k = 1; k < kernels::kTfixLevels; ++k) {
      const auto index = static_cast<std::size_t>(k) + 1;
      if (index >= pieces_.size() || pieces_[index].layers.empty()) continue;
      Layer& first = pieces_[index].layers.front();
      if (first.kind == Kind::kHalf && first.cin == 32 && first.kc == 32 && first.ksplit == 1 &&
          !first.residual && !first.single)
        first.glue = pick_tfix_glue_conv(sums_, first.ct);
    }
  }

 private:
  // The fused head writes directly into the output, without the fallback plan's buffers.
  bool uses_fused_head(std::size_t index) const {
    return index == static_cast<std::size_t>(kernels::kTfixLevels) + 1 && head_ != nullptr &&
           index < pieces_.size() && !pieces_[index].layers.empty();
  }

  // Input channel slice, output channel tile, packed weights, launch, split K.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, int batch, std::int64_t& partial,
             std::string& error) {
    const auto sent = [&](cudaError_t result) { return uploaded(result, error); };
    const Folded folded{conv};
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    const int cin = layer.cin;
    if (last && takes_single(conv, layer)) return build_single(folded, layer, error);
    const int cout = pad16(conv.cout);
    const bool half = layer.kind != Kind::kSame;
    layer.kc = layer.kind == Kind::kImage ? 16 : (cin % 64 == 0 && !half) ? 64 : cin % 32 == 0 ? 32 : 16;
    layer.ct = choose_tile(layer, cout, batch);
    layer.tiles = cout / layer.ct;
    // The piece's output at the stride the glue reads, that of an inner layer at stride 16.
    layer.out_ld = last ? kernels::tfix_out_ld(conv.cout, true) : cout;
    if (layer.residual && layer.out_ld != layer.in_ld) {
      error = "residual between two different strides";
      return false;
    }
    cn::Dense dense;
    dense.cout = cout;
    dense.cin = cin;
    dense.w.resize(static_cast<std::size_t>(cout) * 9 * cin);
    for (int n = 0; n < cout; ++n)
      for (int tap = 0; tap < 9; ++tap)
        for (int c = 0; c < cin; ++c)
          dense.w[(static_cast<std::size_t>(n) * 9 + tap) * cin + c] =
              __float2half_rn(folded.weight(n, tap, c));
    const std::vector<std::uint32_t> packed = cn::packed_weights(dense, layer.ct);
    std::vector<float> biases;
    for (int o = 0; o < cout; ++o) biases.push_back(folded.bias(o));
    if (layer.activation) {
      std::vector<float> slope(static_cast<std::size_t>(cout), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      if (!sent(layer.slope.upload(slope.data(), slope.size() * sizeof(float)))) return false;
    }
    if (!sent(layer.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t))) ||
        !sent(layer.bias.upload(biases.data(), biases.size() * sizeof(float))))
      return false;
    layer.launch = sums_ == ConvSums::kF16     ? pick<cn::Acc::kF16>(layer.kind, layer.kc, layer.ct)
                   : sums_ == ConvSums::kMixed ? pick<cn::Acc::kMixed>(layer.kind, layer.kc, layer.ct)
                                               : pick<cn::Acc::kF32>(layer.kind, layer.kc, layer.ct);
    if (layer.launch == nullptr) {
      error = "no kernel for this layer";
      return false;
    }
    const int rows = rows_of(layer.kind);
    const int th = cn::kWarps * rows;
    layer.grid = dim3(static_cast<unsigned>((layer.ow + cn::kTW - 1) / cn::kTW),
                      static_cast<unsigned>((layer.oh + th - 1) / th), static_cast<unsigned>(layer.tiles));
    layer.smem = cn::smem_bytes(layer.kc, layer.ct, 3, stride_of(layer.kind), rows);
    layer.ksplit = split_for(layer, batch);
    layer.grid.z *= static_cast<unsigned>(layer.ksplit * batch);
    if (layer.ksplit > 1) {
      partial = std::max(partial, align256(std::int64_t{batch} * layer.ksplit * layer.oh * layer.ow *
                                           layer.tiles * layer.ct * 4));
    }
    return true;
  }

  // The K shares of a layer whose grid (batch included) makes fewer than two waves (block 0, at 1/32 of the
  // image): enough for two waves, at most one per tap and slice. Not for a layer read from the image.
  int split_for(const Layer& layer, int batch) const {
    if (layer.kind == Kind::kImage) return 1;
    const long blocks = static_cast<long>(layer.grid.x) * layer.grid.y * layer.grid.z * batch;
    const long want = 2L * sms_;
    if (blocks >= want) return 1;
    const long units = static_cast<long>(layer.cin / layer.kc) * 9;
    return static_cast<int>(std::min((want + blocks - 1) / blocks, units));
  }

  // The widest output tile (64, or 32 in f32) that leaves enough blocks to fill the card (two waves), batch
  // included.
  int choose_tile(const Layer& layer, int cout, int batch) const {
    const int th = cn::kWarps * rows_of(layer.kind);
    const long cells =
        static_cast<long>((layer.ow + cn::kTW - 1) / cn::kTW) * ((layer.oh + th - 1) / th) * batch;
    for (const int ct : {64, 32}) {
      if ((sums_ != ConvSums::kF16 && ct == 64) || cout % ct != 0) continue;
      if (cells * (cout / ct) >= 2L * sms_) return ct;
    }
    return 16;
  }

  // glue: the first layer computes its glue (level level) instead of reading in.
  cudaError_t run(cudaStream_t stream, std::size_t index, const void* in, void* out, void* workspace,
                  const TfixShape* glue = nullptr, int level = 0) const {
    if (index >= pieces_.size() || pieces_[index].layers.empty()) return cudaErrorInvalidValue;
    const Piece& piece = pieces_[index];
    auto* ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + piece.peak)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * piece.peak);
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < piece.layers.size(); ++i) {
      const Layer& layer = piece.layers[i];
      const bool last = i + 1 == piece.layers.size();
      __half* to = last ? static_cast<__half*>(out) : buffers[i % 2];
      if (layer.single) {
        constexpr int kPoints = kSingleRow / kSingleLanes;
        const dim3 block(kSingleRow, kSingleRows);
        const dim3 grid(static_cast<unsigned>((layer.ow + kPoints - 1) / kPoints),
                        static_cast<unsigned>((layer.oh + kSingleRows - 1) / kSingleRows),
                        static_cast<unsigned>(piece.batch));
        single_kernel<<<grid, block, 0, stream>>>(from, to, layer.w.as<float>(), layer.single_bias, layer.oh,
                                                  layer.ow);
        from = to;
        continue;
      }
      cn::BatchParams p;
      p.in = from;
      p.in_ld = layer.in_ld;
      p.in_plane = static_cast<long>(layer.ih) * layer.iw;
      p.ih = layer.ih;
      p.iw = layer.iw;
      p.out = to;
      p.out_ld = layer.out_ld;
      p.out_ch = layer.out_ld;
      p.oh = layer.oh;
      p.ow = layer.ow;
      p.w = layer.w.as<uint4>();
      p.bias = layer.bias.as<float>();
      p.slope = layer.activation ? layer.slope.as<float>() : nullptr;
      p.skip = layer.residual ? from : nullptr;
      p.skip_ld = layer.in_ld;
      p.cin = layer.cin;
      p.tiles = layer.tiles;
      p.ksplit = layer.ksplit;
      p.partial = layer.ksplit > 1 ? partial : nullptr;
      p.batch = piece.batch;
      p.in_batch = static_cast<long>(layer.ih) * layer.iw * layer.in_ld;
      p.out_batch = static_cast<long>(layer.oh) * layer.ow * layer.out_ld;
      p.skip_batch = p.in_batch;
      if (i == 0 && glue != nullptr)
        layer.glue(layer.grid, layer.smem, stream, p, *glue, level);
      else
        layer.launch(layer.grid, layer.smem, stream, p);
      if (layer.ksplit > 1) launch_reduce(layer.tiles * layer.ct, piece.batch, stream, p);
      from = to;
    }
    return cudaGetLastError();
  }

  ConvSums sums_;
  bool compact_head_ = true;
  int sms_ = 1;
  std::vector<Piece> pieces_;
  std::unique_ptr<TfixHead> head_;
};

}  // namespace

std::unique_ptr<TfixNativeNet> TfixNativeNet::create(const std::vector<RifeNativePiece>& pieces, int height,
                                                     int width, ConvSums sums, std::string& error,
                                                     bool compact_head) {
  if (pieces.size() != 2 + kernels::kTfixLevels || !kernels::tfix_size_valid(height, width)) {
    error = "the encoder, three blocks and the head expected, at an even size";
    return nullptr;
  }
  // One role at a time: the encoder alone, or the blocks and the head alone (the other pieces empty).
  std::array<bool, 2 + kernels::kTfixLevels> filled{};
  for (std::size_t i = 0; i < filled.size(); ++i) filled[i] = !pieces[i].empty();
  const std::optional<bool> role = kernels::tfix_native_encoder(filled);
  if (!role) {
    error = "the encoder alone, or the three blocks and the head alone, expected";
    return nullptr;
  }
  const bool encoder = *role;
  auto net = std::make_unique<Net>(sums, compact_head);
  if (!encoder) net->skip();
  if (encoder &&
      !net->plan(pieces[0], height, width, 0, 1, height / 2, width / 2, kernels::kTfixTraits, error)) {
    error = "encoder: " + error;
    return nullptr;
  }
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(b, height, width);
    if (!encoder && !net->plan(pieces[static_cast<std::size_t>(b) + 1], x.height, x.width,
                               kernels::tfix_in_ld(x.channels, true), kernels::kTfixSupports, y.height,
                               y.width, kernels::kTfixY, error)) {
      error = "block " + std::to_string(b) + ": " + error;
      return nullptr;
    }
  }
  const kernels::TfixDims half = kernels::tfix_level(2, height, width);
  if (!encoder &&
      !net->plan(pieces.back(), half.height, half.width, kernels::tfix_in_ld(kernels::kTfixConf, true),
                 kernels::kTfixSupports, half.height, half.width, 1, error)) {
    error = "head: " + error;
    return nullptr;
  }
  if (!encoder) {
    // A head of another shape stays layer by layer: the reason prevents nothing.
    std::string unfused;
    net->fuse_head(TfixHead::create(pieces.back(), sums, unfused));
    net->fuse_glue();
  }
  // The weights go out by cudaMemcpy, which the lanes' non-blocking streams do not wait for.
  if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
    error = std::string("weight upload: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return net;
}

}  // namespace kirari::gpu::cuda
