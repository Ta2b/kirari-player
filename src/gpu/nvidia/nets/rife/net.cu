// The blocks of the RIFE family (nets/rife/net.h): the layers of each piece planned once, their shape
// (nets/rife/plan.h) set at load time (the bench, or the reference shape), then one launch per layer. The
// activations between two layers alternate between two buffers of the work zone; a ResConv's input therefore
// stays readable for its residual addition. The ResConvs of a block are one chain (kernels/conv/residual.h),
// unless its kernels do not take them; it has its own memory: the layers around it read and write there. The
// convolution before it has its own kernel too (kernels/conv/down.h).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;
using rn::Kind;
using rn::Layer;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr int pad8(int c) {
  return (c + 7) / 8 * 8;
}

// Where a piece reads and what it must write: input ih × iw with in_ld channels per pixel (0: the image in
// planes), expected output out_h × out_w (that of the transpose).
struct Entry {
  int ih = 0, iw = 0, in_ld = 0, out_h = 0, out_w = 0;
};

class Net final : public RifeNativeNet {
 public:
  // bench: tunes each layer of the common kernels (null: the reference shape).
  Net(cudaStream_t loading, bool encoder, rn::Bench* bench)
      : loading_(loading), bench_(bench), first_block_(encoder ? 1 : 0) {}

  // The input, kind and output size of layer i of a piece that starts at at.
  static bool layer_shape(const RifeNativeConv& conv, std::size_t i, const Entry& at, Layer& layer,
                          std::string& error) {
    const bool image = i == 0 && at.in_ld == 0;
    layer.cin = pad16(conv.cin);
    layer.in_ld = image ? 0 : at.in_ld;
    if (!image && layer.cin != at.in_ld) {
      error = "layer " + std::to_string(i) + ": " + std::to_string(conv.cin) + " channels for a stride of " +
              std::to_string(at.in_ld);
      return false;
    }
    // The image kernel samples at stride 2: a first layer with another stride would come out wrong.
    if (image && (conv.cin != 3 || conv.stride != 2 || conv.transposed)) {
      error = "first encoder layer: stride-2 convolution over 3 channels expected";
      return false;
    }
    layer.ih = at.ih;
    layer.iw = at.iw;
    if (conv.transposed) {
      layer.kind = Kind::kPhase;
      layer.oh = at.ih;
      layer.ow = at.iw;
    } else {
      layer.kind = image ? Kind::kImage : conv.stride == 2 ? Kind::kHalf : Kind::kSame;
      layer.oh = conv.stride == 2 ? (at.ih - 1) / 2 + 1 : at.ih;
      layer.ow = conv.stride == 2 ? (at.iw - 1) / 2 + 1 : at.iw;
    }
    return true;
  }

  bool plan(const RifeNativePiece& piece, Entry at, std::string& error) {
    std::vector<Layer> layers;
    for (std::size_t i = 0; i < piece.size(); ++i) {
      Layer& layer = layers.emplace_back();
      if (const std::size_t count = chained(piece, i); count > 0) {
        if (!chain(std::span(piece).subspan(i, count), at, layer, error)) return false;
        i += count - 1;
        continue;
      }
      const RifeNativeConv& conv = piece[i];
      const bool last = i + 1 == piece.size();
      if (!layer_shape(conv, i, at, layer, error)) return false;
      if (!(halves(conv, layer) ? own_kernel(conv, layer, error) : build(conv, layer, last, error))) {
        error = "layer " + std::to_string(i) + ": " + error;
        return false;
      }
      if (last && (2 * layer.oh != at.out_h || 2 * layer.ow != at.out_w)) {
        error = "output size of the transposed one";
        return false;
      }
      at.ih = layer.oh;
      at.iw = layer.ow;
      at.in_ld = layer.out_ld;
    }
    join(layers);
    pieces_.push_back(std::move(layers));
    return true;
  }

  std::int64_t workspace_bytes() const override { return 2 * peak_; }

  cudaError_t encode(cudaStream_t stream, const void* image, void* encoded, void* workspace) const override {
    if (first_block_ == 0) return cudaErrorInvalidValue;
    return run(stream, 0, image, encoded, workspace);
  }
  cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const override {
    if (k < 0) return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(k) + static_cast<std::size_t>(first_block_), x, y, workspace);
  }

  // The loading lane belongs to the caller of create, who destroys it on return: forgotten there, an upload
  // after loading is refused instead of going to a destroyed stream.
  void loaded() {
    loaded_ = true;
    bench_ = nullptr;
  }

 private:
  // How many layers of a piece, from i on, make a chain. Neither at its start nor at its end, which read and
  // write what is the caller's.
  std::size_t chained(const RifeNativePiece& piece, std::size_t i) const {
    if (i < 1) return 0;
    const RifeNativeConv& before = piece[i - 1];
    std::size_t end = i;
    while (end < piece.size() && residual::takes(piece[end]) && piece[end].cin == piece[i].cin) ++end;
    const bool ready = !before.transposed && before.scale.empty() && before.cout == piece[i].cin;
    return ready && end < piece.size() ? end - i : 0;
  }

  bool chain(std::span<const RifeNativeConv> convs, const Entry& at, Layer& layer, std::string& error) const {
    cudaError_t result = cudaSuccess;
    layer.chain = residual::Chain::create(convs, at.ih, at.iw, loading_, result);
    return layer.chain != nullptr || refused("residual layers", result, error);
  }

  // Whether the second convolutions' kernels do this layer: they read two whole rows and columns per output.
  static bool halves(const RifeNativeConv& conv, const Layer& layer) {
    return layer.kind == Kind::kHalf && layer.ih == 2 * layer.oh && layer.iw == 2 * layer.ow &&
           Down::takes(conv);
  }

  bool own_kernel(const RifeNativeConv& conv, Layer& layer, std::string& error) const {
    layer.cout = layer.out_ld = layer.out_ch = conv.cout;
    cudaError_t result = cudaSuccess;
    layer.down = Down::create(conv, layer.oh, layer.ow, loading_, result);
    return layer.down != nullptr || refused("second convolution", result, error);
  }

  static bool refused(const char* what, cudaError_t result, std::string& error) {
    static_cast<void>(cudaGetLastError());
    error = std::string(what) + ": " + cudaGetErrorString(result);
    return false;
  }

  // The layers around a chain work in its memory; the outputs of the others share the two buffers.
  void join(std::vector<Layer>& layers) {
    for (std::size_t i = 0; i + 1 < layers.size(); ++i) {
      Layer &layer = layers[i], &next = layers[i + 1];
      if (next.chain)
        layer.out_gap = next.chain->gap();
      else if (layer.chain)
        next.in_gap = layer.chain->gap();
      else
        peak_ = std::max(peak_, rn::align256(layer.out_bytes()));
    }
  }

  // A layer of the common kernels: the output's dimensions, bias and slope uploaded, then its shape.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, std::string& error) {
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    const rn::Dense dense = rn::dense_weights(conv, layer.kind, layer.cin);
    layer.phases = dense.phases;
    layer.cout = dense.cout;
    layer.out_ld = last ? pad8(conv.cout) : layer.cout;
    layer.out_ch = layer.out_ld;
    if (layer.activation) {
      std::vector<float> slope(static_cast<std::size_t>(pad16(conv.cout)), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      if (!send(layer.slope, slope.data(), slope.size() * sizeof(float), error)) return false;
    }
    return send(layer.bias, dense.bias.data(), dense.bias.size() * sizeof(float), error) &&
           tune(dense, layer, error);
  }

  bool send(DeviceBuffer& to, const void* from, std::size_t bytes, std::string& error) const {
    if (loaded_) {
      error = "native RIFE weights: upload after loading";
      return false;
    }
    const cudaError_t result = to.upload(from, bytes, loading_);
    return result == cudaSuccess || refused("native RIFE weights", result, error);
  }

  bool upload_weights(DeviceBuffer& to, const rn::Dense& dense, int ct, std::string& error) const {
    const std::vector<std::uint32_t> packed = rn::packed_weights(dense, ct);
    return send(to, packed.data(), packed.size() * sizeof(std::uint32_t), error);
  }

  // The layer's shape, its weights packed for its tile of outputs: the narrowest tile, the reference, or the
  // other if it returns the same bits faster on the bench. The slice of 16 inputs, common to both, keeps the
  // order of the sums.
  bool tune(const rn::Dense& dense, Layer& layer, std::string& error) const {
    constexpr int kNarrow = 16, kWide = 32;
    const auto take = [&](int tile) {
      return shape(layer, {.kc = 16, .ct = tile, .rows = rn::stride_of(layer.kind) == 2 ? 1 : 2});
    };
    if (!take(kNarrow)) {
      error = "no kernel for its " + std::to_string(dense.cout) + " outputs";
      return false;
    }
    int best = kNarrow;
    if (bench_ != nullptr && take(kWide)) {
      float fastest = std::numeric_limits<float>::infinity();
      for (const int tile : {kNarrow, kWide}) {
        DeviceBuffer weights;
        static_cast<void>(take(tile));
        if (!upload_weights(weights, dense, tile, error)) return false;
        const rn::Bench::Shot shot = rn::bench_shot(layer, weights.as<const void>());
        if (tile == kNarrow && !bench_->reference(shot, error)) return false;
        const std::optional<rn::Bench::Timing> timed = bench_->time(shot, error);
        if (!timed) return false;
        if ((timed->differs && tile != kNarrow) || timed->ms >= fastest) continue;
        fastest = timed->ms;
        best = tile;
      }
    }
    static_cast<void>(take(best));
    return upload_weights(layer.w, dense, best, error);
  }

  cudaError_t run(cudaStream_t stream, std::size_t piece, const void* in, void* out, void* workspace) const {
    if (piece >= pieces_.size() || pieces_[piece].empty()) return cudaErrorInvalidValue;
    const std::vector<Layer>& layers = pieces_[piece];
    auto* const ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + peak_)};
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      const Layer& layer = layers[i];
      if (layer.chain) {
        if (const cudaError_t error = layer.chain->run(stream); error != cudaSuccess) return error;
        from = layer.chain->output();
        continue;
      }
      __half* const to = i + 1 == layers.size() ? static_cast<__half*>(out)
                         : layers[i + 1].chain  ? layers[i + 1].chain->input()
                                                : buffers[i % 2];
      if (layer.down) {
        if (const cudaError_t error = layer.down->run(stream, from, to, layer.out_gap); error != cudaSuccess)
          return error;
      } else {
        rn::enqueue(layer, stream, rn::params(layer, from, to, layer.w.as<const void>()));
      }
      from = to;
    }
    return cudaGetLastError();
  }

  cudaStream_t loading_;  // the loading lane: uploads and bench, until create returns (loaded_)
  rn::Bench* bench_;      // until create returns
  bool loaded_ = false;
  int first_block_ = 1;
  std::int64_t peak_ = 0;
  std::vector<std::vector<Layer>> pieces_;
};

}  // namespace

std::unique_ptr<RifeNativeNet> RifeNativeNet::create_ifnet(const std::array<RifeNativePiece, 4>& pieces,
                                                           int height, int width, cudaStream_t stream,
                                                           std::string& error) {
  // Two stride-2 convolutions per block, then a stride-2 ConvTranspose.
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0) {
    error = "expected IFNet size: multiples of 32";
    return nullptr;
  }
  auto net = std::make_unique<Net>(stream, false, nullptr);
  for (std::size_t k = 0; k < pieces.size(); ++k) {
    const int d = kIfnetScales[k];
    if (pieces[k].empty()) {
      error = "empty IFNet block";
      return nullptr;
    }
    const Entry at{
        .ih = height / d, .iw = width / d, .in_ld = 16, .out_h = height / (2 * d), .out_w = width / (2 * d)};
    if (!net->plan(pieces[k], at, error)) {
      error = "IFNet block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  // The uploads on stream finished before another lane launches the network.
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = cudaGetErrorString(result);
    return nullptr;
  }
  net->loaded();
  return net;
}

std::unique_ptr<RifeNativeNet> RifeNativeNet::create_drba(const std::array<RifeNativePiece, 4>& pieces,
                                                          int enc_height, int enc_width,
                                                          const std::array<std::array<int, 2>, 3>& x_sizes,
                                                          cudaStream_t stream, std::string& error) {
  rn::Bench bench(stream);
  if (!bench.ready()) {
    error = "CUDA events of the tuning";
    return nullptr;
  }
  auto net = std::make_unique<Net>(stream, true, &bench);
  const Entry encoder{.ih = enc_height, .iw = enc_width, .in_ld = 0, .out_h = enc_height, .out_w = enc_width};
  if (!net->plan(pieces[0], encoder, error)) {
    error = "DistilDRBA encoder: " + error;
    return nullptr;
  }
  for (std::size_t k = 0; k < x_sizes.size(); ++k) {
    const RifeNativePiece& piece = pieces[k + 1];
    if (piece.empty()) {
      error = "empty DistilDRBA block";
      return nullptr;
    }
    const Entry at{.ih = x_sizes[k][0],
                   .iw = x_sizes[k][1],
                   .in_ld = pad16(piece.front().cin),
                   .out_h = x_sizes[k][0] / 2,
                   .out_w = x_sizes[k][1] / 2};
    if (!net->plan(piece, at, error)) {
      error = "DistilDRBA block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = cudaGetErrorString(result);
    return nullptr;
  }
  net->loaded();
  return net;
}

}  // namespace kirari::gpu::cuda
