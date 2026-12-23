// Sections: Buffers and sizes; Choosing and launching the convolutions; Layers and pieces; The network.
//
// The convolutions of TemporalFix (tfix_native_net.h): the layers of each piece planned once (input channel
// slice, output channel tile, split K, grid), their weights packed in the order of the mma's B fragments
// (conv_native::pack), then one launch per layer. The six supports of a block go in one batch
// (Params::batch). The activations between two layers alternate between two buffers of the work zone; a
// ResConv's input therefore stays readable for its residual addition. The partial sums of a split-K layer go
// into a third buffer, after the two.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/tfix/tfix_glue_conv.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "gpu/nvidia/nets/tfix/tfix_plan.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;
using cn::align256;
using tfix_plan::Kind;
using tfix_plan::rows_of;
using tfix_plan::stride_of;
// The plan (tfix_plan.h) counts the grid with the host copies of the tile's geometry.
static_assert(cn::kWarps == conv_tile::kWarps && cn::kTW == conv_tile::kTW);

// --- Buffers and sizes ---

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p);

// --- Choosing and launching the convolutions ---

template <int Kc, int CT, int S, int Rows, cn::In I, cn::Acc A>
void launch_one(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p) {
  cn::conv_kernel<Kc, CT, 3, S, Rows, I, cn::Out::kNhwc, A, true>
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

// The end of a split-K layer: sum of the shares (conv_native::spill), bias, FP16 rounding, then the residual
// and the activation. One thread per pixel and per eight channels of the z grid of an image (width);
// blockIdx.y: the batch's image.
__global__ void reduce_kernel(cn::BatchParams p, int width) {
  cn::select_image(p, static_cast<int>(blockIdx.y), width);
  const long pixels = static_cast<long>(p.oh) * p.ow;
  const int groups = width / 8;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixels * groups) return;
  const long pixel = i / groups;
  const int ch = static_cast<int>(i - pixel * groups) * 8;
  if (ch >= p.out_ch) return;
  float sum[8] = {};
  for (int k = 0; k < p.ksplit; ++k) {
    const auto* from = reinterpret_cast<const float4*>(p.partial + (k * pixels + pixel) * width + ch);
    const float4 lo = from[0], hi = from[1];
    sum[0] += lo.x, sum[1] += lo.y, sum[2] += lo.z, sum[3] += lo.w;
    sum[4] += hi.x, sum[5] += hi.y, sum[6] += hi.z, sum[7] += hi.w;
  }
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half2 h = cn::to_half2(sum[2 * j] + p.bias[ch + 2 * j], sum[2 * j + 1] + p.bias[ch + 2 * j + 1]);
    w[j] = *reinterpret_cast<const std::uint32_t*>(&h);
  }
  *reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + ch) =
      cn::finish8(make_uint4(w[0], w[1], w[2], w[3]), p, pixel, ch);
}

void launch_reduce(int width, int batch, cudaStream_t stream, const cn::BatchParams& p) {
  const long count = static_cast<long>(p.oh) * p.ow * (width / 8);
  const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(batch));
  reduce_kernel<<<grid, 256, 0, stream>>>(p, width);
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

// --- The network ---

class Net final : public TfixNativeNet {
 public:
  Net(ConvSums sums, int sms) : sums_(sums), sms_(sms) {}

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

  // The encoder: its zone, then the output of its last layer.
  std::int64_t workspace_bytes() const override {
    if (!blocks_) {
      const Layer& last = pieces_.front().layers.back();
      return pieces_.front().bytes() + align256(std::int64_t{last.oh} * last.ow * last.out_ld * 2);
    }
    std::int64_t most = 0;
    for (const Piece& piece : pieces_) most = std::max(most, piece.bytes());
    return most;
  }

  cudaError_t encode(cudaStream_t stream, const void* image, void* workspace,
                     const void*& encoded) const override {
    if (blocks_) return cudaErrorInvalidValue;
    void* const to = static_cast<std::byte*>(workspace) + pieces_.front().bytes();
    encoded = to;
    return run(stream, 0, image, to, workspace);
  }

  cudaError_t block(cudaStream_t stream, int b, const TfixShape& shape, void* workspace) const override {
    if (!blocks_ || b < 0 || b >= kernels::kTfixLevels) return cudaErrorInvalidValue;
    if (glues(b)) return run(stream, b, nullptr, shape.y[b], workspace, &shape);
    const cudaError_t error = b == 0 ? launch_tfix_first(shape, stream) : launch_tfix_glue(shape, b, stream);
    return error == cudaSuccess ? run(stream, b, shape.x[b], shape.y[b], workspace) : error;
  }

  TfixGlued glued() const override {
    TfixGlued is{};
    for (int b = 0; blocks_ && b < kernels::kTfixLevels; ++b) is[static_cast<std::size_t>(b)] = glues(b);
    return is;
  }

  // The pieces planned are the three blocks. The glue of blocks 1 and 2 goes into their first layer, if it
  // has the shape: 3 × 3 at stride 2 over 32 channels in one slice, without split K or residual.
  void are_blocks() {
    blocks_ = true;
    for (std::size_t b = 1; b < pieces_.size(); ++b) {
      Layer& first = pieces_[b].layers.front();
      const tfix_plan::Shape shape{
          .kc = first.kc, .ct = first.ct, .tiles = first.tiles, .ksplit = first.ksplit};
      if (tfix_plan::glue_fuses(first.kind, first.cin, shape, first.residual))
        first.glue = pick_tfix_glue_conv(sums_, first.ct);
    }
  }

 private:
  bool glues(int b) const { return pieces_[static_cast<std::size_t>(b)].layers.front().glue != nullptr; }

  // Input channel slice, output channel tile, packed weights, launch, split K.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, int batch, std::int64_t& partial,
             std::string& error) {
    const auto sent = [&](cudaError_t result) { return uploaded(result, error); };
    const Folded folded{conv};
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    const int cin = layer.cin;
    const int cout = pad16(conv.cout);
    const tfix_plan::Shape shape =
        tfix_plan::shape_of(layer.kind, cin, cout, layer.oh, layer.ow, batch, sums_, sms_);
    layer.kc = shape.kc;
    layer.ct = shape.ct;
    layer.tiles = shape.tiles;
    // The piece's output: by eights of channels, as many as the kernels write at once.
    layer.out_ld = last ? (conv.cout + 7) / 8 * 8 : cout;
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
    layer.ksplit = shape.ksplit;
    layer.grid.z *= static_cast<unsigned>(layer.ksplit * batch);
    if (layer.ksplit > 1) {
      partial = std::max(partial, align256(std::int64_t{batch} * layer.ksplit * layer.oh * layer.ow *
                                           layer.tiles * layer.ct * 4));
    }
    return true;
  }

  // glue: the first layer of block `index` computes its input instead of reading in.
  cudaError_t run(cudaStream_t stream, int index, const void* in, void* out, void* workspace,
                  const TfixShape* glue = nullptr) const {
    const Piece& piece = pieces_[static_cast<std::size_t>(index)];
    auto* ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + piece.peak)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * piece.peak);
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < piece.layers.size(); ++i) {
      const Layer& layer = piece.layers[i];
      const bool last = i + 1 == piece.layers.size();
      __half* to = last ? static_cast<__half*>(out) : buffers[i % 2];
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
        layer.glue(layer.grid, layer.smem, stream, p, *glue, index);
      else
        layer.launch(layer.grid, layer.smem, stream, p);
      if (layer.ksplit > 1) launch_reduce(layer.tiles * layer.ct, piece.batch, stream, p);
      from = to;
    }
    return cudaGetLastError();
  }

  ConvSums sums_;
  int sms_;
  bool blocks_ = false;
  std::vector<Piece> pieces_;
};

// A net without pieces, or nothing and why.
std::unique_ptr<Net> empty_net(int height, int width, ConvSums sums, std::string& error) {
  if (!kernels::tfix_size_valid(height, width)) {
    error = "an even size of 16 pixels at least expected";
    return nullptr;
  }
  Card card;
  if (const cudaError_t e = read_card(card); e != cudaSuccess) {
    error = std::string("card: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return std::make_unique<Net>(sums, card.sms);
}

// The weights go out by cudaMemcpy, which the lanes' non-blocking streams do not wait for.
std::unique_ptr<TfixNativeNet> once_loaded(std::unique_ptr<Net> net, std::string& error) {
  if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
    error = std::string("weight upload: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return net;
}

}  // namespace

std::unique_ptr<TfixNativeNet> TfixNativeNet::encoder(const RifeNativePiece& piece, int height, int width,
                                                      ConvSums sums, std::string& error) {
  auto net = empty_net(height, width, sums, error);
  if (!net) return nullptr;
  if (!net->plan(piece, height, width, 0, 1, height / 2, width / 2, kernels::kTfixTraits, error)) {
    error = "encoder: " + error;
    return nullptr;
  }
  return once_loaded(std::move(net), error);
}

std::unique_ptr<TfixNativeNet> TfixNativeNet::blocks(std::span<const RifeNativePiece> pieces, int height,
                                                     int width, ConvSums sums, std::string& error) {
  if (pieces.size() != kernels::kTfixLevels) {
    error = "three blocks expected";
    return nullptr;
  }
  auto net = empty_net(height, width, sums, error);
  if (!net) return nullptr;
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(b, height, width);
    if (!net->plan(pieces[static_cast<std::size_t>(b)], x.height, x.width,
                   kernels::tfix_in_ld(x.channels, true), kernels::kTfixSupports, y.height, y.width,
                   kernels::kTfixY, error)) {
      error = "block " + std::to_string(b) + ": " + error;
      return nullptr;
    }
  }
  net->are_blocks();
  return once_loaded(std::move(net), error);
}

}  // namespace kirari::gpu::cuda
