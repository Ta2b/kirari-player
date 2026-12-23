// The native RIFE (nets/rife/net.h): the layers of each piece planned once, their shape (nets/rife/plan.h)
// set at load time (RIFE's compiled shapes, the bench, or the reference shape), then one launch per layer.
// The activations between two layers alternate between two buffers of the work zone; a ResConv's input
// therefore stays readable for its residual addition. A split-K layer stores its partial sums in a third
// buffer, after the two. The ResConvs of a block are one chain (kernels/conv/residual.h), unless its kernels
// do not take them; it has its own memory: the layers around it read and write there.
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
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;
using rn::Config;
using rn::Kind;
using rn::Layer;

// Waves of one tile per multiprocessor that a split-K layer fills (split_for).
constexpr int kSplitWaves = 3;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr int pad8(int c) {
  return (c + 7) / 8 * 8;
}

// Where a piece reads and what it must write: input ih × iw with in_ld channels per pixel (0: the image in
// planes), expected output out_h × out_w (that of the transpose); glue_scales: for the last block at full
// resolution, the scales of the blocks before it, whose glue can be redone on the fly (empty otherwise).
struct Entry {
  int ih = 0, iw = 0, in_ld = 0, out_h = 0, out_w = 0;
  bool encoder = false;
  bool finish = false;  // the last block: its last layer can do the end (finish_layer)
  std::vector<int> glue_scales;
  int glue_reduce = 1;
  bool phase_output = false;  // the encoder whose transpose keeps its channels per pixel (DistilDRBA: 16)
};

class Net final : public RifeNativeNet {
 public:
  // fast: f16 sums for the chains that have them; bench: tunes each layer without a compiled shape (null: the
  // reference shape).
  Net(cudaStream_t loading, bool encoder, bool fast, rn::Bench* bench)
      : loading_(loading), bench_(bench), fast_(fast), first_block_(encoder ? 1 : 0) {
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      static_cast<void>(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device));
    }
    sms_ = std::max(sms_, 1);
  }

  // The input, kind and output size of layer i of a piece that starts at at.
  static bool layer_shape(const RifeNativeConv& conv, std::size_t i, const Entry& at, Layer& layer,
                          std::string& error) {
    const bool image = at.encoder && i == 0 && at.in_ld == 0;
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
      layer.kind = at.encoder && !at.phase_output ? Kind::kPlanes4 : Kind::kPhase;
      layer.oh = at.ih;
      layer.ow = at.iw;
    } else {
      layer.kind = image ? Kind::kImage : conv.stride == 2 ? Kind::kHalf : Kind::kSame;
      layer.oh = conv.stride == 2 ? (at.ih - 1) / 2 + 1 : at.ih;
      layer.ow = conv.stride == 2 ? (at.iw - 1) / 2 + 1 : at.iw;
    }
    return true;
  }

  // The layers of a piece, each in its compiled shape (shapes), tuned on the bench or in the reference shape.
  bool plan(const RifeNativePiece& piece, Entry at, std::span<const RifeLayerShape> shapes,
            std::string& error) {
    const int index = static_cast<int>(pieces_.size());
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
      rn::Dense dense;
      const auto known = std::ranges::find_if(shapes, [&](const RifeLayerShape& s) {
        return s.piece == index && s.layer == static_cast<int>(i);
      });
      if (!build(conv, layer, last, dense, error) ||
          !(known != shapes.end() ? take_shape(*known, dense, layer, error)
                                  : tune(conv, dense, layer, error)) ||
          !ends(layer, dense, at, i == 0, last, error)) {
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
      partial_ = std::max(partial_, layer.partial_bytes());
    }
    join(layers);
    pieces_.push_back(std::move(layers));
    return true;
  }

  std::int64_t workspace_bytes() const override { return 2 * peak_ + partial_; }

  cudaError_t encode(cudaStream_t stream, const void* image, void* encoded, void* workspace,
                     bool hwc4) const override {
    if (first_block_ == 0) return cudaErrorInvalidValue;
    return run(stream, 0, image, encoded, workspace, {.encode_hwc4 = hwc4});
  }
  cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace,
                    const FusedGlueParams* glue, const FusedFinishParams* finish) const override {
    if (k < 0) return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(k) + static_cast<std::size_t>(first_block_), x, y, workspace,
               {.glue = glue, .finish = finish});
  }
  bool can_finish(int k, const FusedFinishParams& finish) const override {
    const auto piece = static_cast<std::size_t>(k) + first_block_;
    return k >= 0 && piece < pieces_.size() && !pieces_[piece].empty() &&
           rn::finish_fits(pieces_[piece].back(), finish);
  }
  bool glues(int k) const override {
    const auto piece = static_cast<std::size_t>(k) + first_block_;
    return k >= 0 && piece < pieces_.size() && !pieces_[piece].empty() && pieces_[piece][0].glue != nullptr;
  }

  // The loading lane belongs to the caller of create, who destroys it on return: forgotten there, an upload
  // after loading is refused instead of going to a destroyed stream.
  void loaded() {
    loaded_ = true;
    bench_ = nullptr;
  }

 private:
  // How many layers of a piece, from i on, make a chain. Neither at its end, whose output is the caller's,
  // nor in second place: its first layer may be the one that redoes the glue, which writes whole rows.
  std::size_t chained(const RifeNativePiece& piece, std::size_t i) const {
    if (i < 2) return 0;
    const RifeNativeConv& before = piece[i - 1];
    std::size_t end = i;
    while (end < piece.size() && residual::takes(piece[end], fast_) && piece[end].cin == piece[i].cin) ++end;
    const bool ready = !before.transposed && before.scale.empty() && before.cout == piece[i].cin;
    return ready && end < piece.size() ? end - i : 0;
  }

  bool chain(std::span<const RifeNativeConv> convs, const Entry& at, Layer& layer, std::string& error) const {
    cudaError_t result = cudaSuccess;
    layer.chain = residual::Chain::create(convs, at.ih, at.iw, loading_, result);
    if (layer.chain) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("residual layers: ") + cudaGetErrorString(result);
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

  // Bias and slope uploaded, weights in FP16; the output's dimensions.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, rn::Dense& dense, std::string& error) {
    if (layer.kind == Kind::kPlanes4 && conv.cout != 4) {
      error = "encoder's transposed one: 4 channels expected";
      return false;
    }
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    dense = rn::dense_weights(conv, layer.kind, layer.cin);
    layer.phases = dense.phases;
    layer.cout = dense.cout;
    if (layer.kind == Kind::kPlanes4) {
      layer.out_ld = 0;
      layer.out_ch = 4;
    } else {
      layer.out_ld = last ? pad8(conv.cout) : layer.cout;
      layer.out_ch = layer.out_ld;
    }
    if (layer.activation) {
      std::vector<float> slope(static_cast<std::size_t>(pad16(conv.cout)), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      if (!send(layer.slope, slope.data(), slope.size() * sizeof(float), error)) return false;
    }
    return send(layer.bias, dense.bias.data(), dense.bias.size() * sizeof(float), error);
  }

  bool send(DeviceBuffer& to, const void* from, std::size_t bytes, std::string& error) const {
    if (loaded_) {
      error = "native RIFE weights: upload after loading";
      return false;
    }
    const cudaError_t result = to.upload(from, bytes, loading_);
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("native RIFE weights: ") + cudaGetErrorString(result);
    return false;
  }

  bool upload_weights(DeviceBuffer& to, const rn::Dense& dense, int ct, std::string& error) const {
    const std::vector<std::uint32_t> packed = rn::packed_weights(dense, ct);
    return send(to, packed.data(), packed.size() * sizeof(std::uint32_t), error);
  }

  // The first layer of a block whose input is computed on the fly (scales: the scales of the blocks before
  // it, empty otherwise; reduce: the block's own, 1 or 2): its kernel, if there is one for these scales and
  // its channels (X of 28 channels, 32 stored; a stride-2 convolution without residual, all in one tile), and
  // its weights packed for it.
  bool glue_layer(Layer& layer, const rn::Dense& dense, const std::vector<int>& scales, int reduce,
                  std::string& error) const {
    if (scales.empty() || layer.kind != Kind::kHalf || layer.cin != 32 || layer.residual) return true;
    layer.glue = rn::pick_glue(scales, reduce, layer.cout);
    if (layer.glue == nullptr) return true;
    layer.glue_scales = scales;
    layer.glue_reduce = reduce;
    return upload_weights(layer.glue_w, dense, layer.cout, error);
  }

  // The kernels of a first or last layer that finish differently: the glue on the fly (glue_layer), the end
  // in the epilogue (finish_layer).
  bool ends(Layer& layer, const rn::Dense& dense, const Entry& at, bool first, bool last,
            std::string& error) const {
    return (!first || glue_layer(layer, dense, at.glue_scales, at.glue_reduce, error)) &&
           (!last || !at.finish || finish_layer(layer, dense, error));
  }

  // The last layer of the last block does the end in its epilogue when it has launch_finish's channels; its
  // weights packed for a tile of 32 (the flow and the mask are in the first).
  bool finish_layer(Layer& layer, const rn::Dense& dense, std::string& error) const {
    if (layer.kind != Kind::kPhase || layer.cin != rn::kFinishChannels || layer.cout % 32 != 0 ||
        layer.out_ld < 20)
      return true;
    layer.finish_tiles = layer.cout / 32;
    return upload_weights(layer.finish_w, dense, 32, error);
  }

  static bool same_shape(const Config& a, const Config& b) {
    return a.kc == b.kc && a.ct == b.ct && a.rows == b.rows && a.ksplit == b.ksplit &&
           a.compact_encoder == b.compact_encoder && a.resident_residual == b.resident_residual;
  }

  // The layer in its compiled shape, its weights packed for its tile.
  bool take_shape(const RifeLayerShape& known, const rn::Dense& dense, Layer& layer,
                  std::string& error) const {
    Config cfg{.kc = known.kc,
               .ct = known.ct,
               .rows = known.rows,
               .compact_encoder = known.compact_encoder,
               .resident_residual = known.resident_residual};
    if (!shape(layer, cfg)) {
      error = "its compiled shape does not fit";
      return false;
    }
    cfg.ksplit = split_for(layer);
    static_cast<void>(shape(layer, cfg));
    return upload_weights(layer.w, dense, cfg.ct, error);
  }

  // The parts of K of a layer in its compiled shape: the coarse blocks (60 × 34 pixels at 1080p) make
  // too few tiles to occupy a large card; K is then split into partial sums that a second kernel adds: as
  // many parts as three waves of one tile per multiprocessor hold, rounded down, since a fourth wave would
  // start for a few tiles (docs/engines.md, "RIFE's layer shapes").
  int split_for(const Layer& layer) const {
    if (layer.kind == Kind::kImage || layer.kind == Kind::kPlanes4 || layer.cfg.compact_encoder ||
        layer.cfg.resident_residual)
      return 1;
    const int blocks = static_cast<int>(layer.grid.x * layer.grid.y * layer.grid.z);
    const int size = rn::kernel_size(layer.kind);
    return std::clamp(kSplitWaves * sms_ / blocks, 1, layer.cin / layer.cfg.kc * size * size);
  }

  // The layer's shape without a compiled one: the fastest on the bench among those that return the output of
  // the reference shape (slice and tile of 16, without split K: the simplest), or that one without a bench;
  // its weights packed for its tile.
  bool tune(const RifeNativeConv& conv, const rn::Dense& dense, Layer& layer, std::string& error) const {
    const Config reference{.kc = 16, .ct = 16, .rows = rn::stride_of(layer.kind) == 2 ? 1 : 2, .ksplit = 1};
    if (bench_ == nullptr) {
      if (!shape(layer, reference)) {
        error = "no reference shape";
        return false;
      }
      return upload_weights(layer.w, dense, reference.ct, error);
    }
    const rn::Extent extent{
        .cin = layer.cin, .cout = layer.cout, .oh = layer.oh, .ow = layer.ow, .phases = layer.phases};
    std::array<DeviceBuffer, 3> packs;  // tiles of 16, 32 and 64
    const auto packed = [&](int ct) -> const void* {
      DeviceBuffer& pack = packs[ct == 16 ? 0 : ct == 32 ? 1 : 2];
      if (pack.as<void>() == nullptr && !upload_weights(pack, dense, ct, error)) return nullptr;
      return pack.as<void>();
    };
    if (!shape(layer, reference)) {
      error = "no reference shape";
      return false;
    }
    const void* w = packed(16);
    if (w == nullptr || !bench_->reference(rn::bench_shot(layer, w), error)) return false;
    // Only the shapes that sum in the reference order: slice of 16 (slice then tap), K not split. The others
    // cannot return the reference bits on every input, even when they happen to on the bench's.
    auto configs = rn::configs(layer.kind, extent, sms_);
    std::erase_if(configs, [](const Config& cfg) { return cfg.kc != 16 || cfg.ksplit != 1; });
    Config best = reference;
    float fastest = std::numeric_limits<float>::infinity();
    for (const Config& cfg : configs) {
      const bool simplest = same_shape(cfg, reference);
      if (!shape(layer, cfg)) continue;
      w = packed(cfg.ct);
      if (w == nullptr) return false;
      const std::optional<rn::Bench::Timing> timed = bench_->time(rn::bench_shot(layer, w), error);
      if (!timed) return false;
      if (timed->differs && !simplest) continue;
      if (timed->ms < fastest) {
        fastest = timed->ms;
        best = cfg;
      }
    }
    if (fastest == std::numeric_limits<float>::infinity() || !shape(layer, best)) {
      error = "no kernel does the layer " + std::to_string(conv.cin) + "→" + std::to_string(conv.cout);
      return false;
    }
    return upload_weights(layer.w, dense, best.ct, error);
  }

  // What block does in place of the first or last layer: the glue (the first layer redoes it, rn::glue_fits),
  // the end (the last does it, rn::finish_fits; Y is not written). Null: nothing.
  struct Ends {
    const FusedGlueParams* glue = nullptr;
    const FusedFinishParams* finish = nullptr;
    bool encode_hwc4 = false;
  };

  // The layers of a piece.
  cudaError_t run(cudaStream_t stream, std::size_t piece, const void* in, void* out, void* workspace,
                  Ends ends) const {
    if (piece >= pieces_.size() || pieces_[piece].empty()) return cudaErrorInvalidValue;
    const std::vector<Layer>& layers = pieces_[piece];
    const FusedGlueParams* const glue = ends.glue;
    if (glue != nullptr && !rn::glue_fits(layers[0], *glue)) return cudaErrorInvalidValue;
    if (ends.finish != nullptr && !rn::finish_fits(layers.back(), *ends.finish)) return cudaErrorInvalidValue;
    auto* ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + peak_)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * peak_);
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      if (const auto& chain = layers[i].chain) {
        if (const cudaError_t error = chain->run(stream); error != cudaSuccess) return error;
        from = chain->output();
        continue;
      }
      __half* to = i + 1 == layers.size() ? static_cast<__half*>(out)
                   : layers[i + 1].chain  ? layers[i + 1].chain->input()
                                          : buffers[i % 2];
      if (i == 0 && glue != nullptr) {
        const Layer& l = layers[0];
        const auto p = rn::params(l, from, to, partial, l.glue_w.as<const void>());
        l.glue(stream, p, *glue);
      } else if (i + 1 == layers.size() && ends.finish != nullptr) {
        const Layer& l = layers[i];
        rn::Params p = rn::params(l, from, to, partial, l.finish_w.as<const void>());
        p.tiles = l.finish_tiles;
        rn::launch_finish(stream, p, with_window(*ends.finish));
      } else {
        const Layer& layer = layers[i];
        auto p = rn::params(layer, from, to, partial, layer.w.as<const void>());
        if (ends.encode_hwc4 && layer.kind == Kind::kPlanes4) p.out_ld = 4;
        rn::enqueue(layer, stream, p);
      }
      from = to;
    }
    return cudaGetLastError();
  }

  cudaStream_t loading_;  // the loading lane: uploads and bench, until create returns (loaded_)
  rn::Bench* bench_;      // until create returns
  bool fast_ = false;
  bool loaded_ = false;
  int first_block_ = 1;
  int sms_ = 1;
  std::int64_t peak_ = 0;
  std::int64_t partial_ = 0;  // partial sums of the largest split-K layer
  std::vector<std::vector<Layer>> pieces_;
};

}  // namespace

std::unique_ptr<RifeNativeNet> RifeNativeNet::create_ifnet(const std::array<RifeNativePiece, 4>& pieces,
                                                           int height, int width, bool fast,
                                                           cudaStream_t stream, std::string& error) {
  // Two stride-2 convolutions per block, then a stride-2 ConvTranspose.
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0) {
    error = "expected IFNet size: multiples of 32";
    return nullptr;
  }
  auto net = std::make_unique<Net>(stream, false, fast, nullptr);
  for (std::size_t k = 0; k < pieces.size(); ++k) {
    const int d = kIfnetScales[k];
    if (pieces[k].empty()) {
      error = "empty IFNet block";
      return nullptr;
    }
    const Entry at{.ih = height / d,
                   .iw = width / d,
                   .in_ld = 16,
                   .out_h = height / (2 * d),
                   .out_w = width / (2 * d),
                   .glue_scales = {}};
    if (!net->plan(pieces[k], at, {}, error)) {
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
                                                          bool fast, cudaStream_t stream,
                                                          std::string& error) {
  rn::Bench bench(stream);
  if (!bench.ready()) {
    error = "CUDA events of the tuning";
    return nullptr;
  }
  auto net = std::make_unique<Net>(stream, true, fast, &bench);
  const Entry encoder{.ih = enc_height,
                      .iw = enc_width,
                      .in_ld = 0,
                      .out_h = enc_height,
                      .out_w = enc_width,
                      .encoder = true,
                      .glue_scales = {},
                      .phase_output = true};
  if (!net->plan(pieces[0], encoder, {}, error)) {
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
                   .out_w = x_sizes[k][1] / 2,
                   .encoder = false,
                   .glue_scales = {}};
    if (!net->plan(piece, at, {}, error)) {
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

std::unique_ptr<RifeNativeNet> RifeNativeNet::create(const std::vector<RifeNativePiece>& pieces,
                                                     const std::vector<int>& reduce, int height, int width,
                                                     bool fast, cudaStream_t stream,
                                                     std::span<const RifeLayerShape> shapes,
                                                     std::string& error) {
  if (pieces.size() != reduce.size() + 1 || pieces.empty()) {
    error = "one encoder and one piece per block expected";
    return nullptr;
  }
  auto net = std::make_unique<Net>(stream, true, fast, nullptr);
  const Entry image{.ih = height,
                    .iw = width,
                    .in_ld = 0,
                    .out_h = height,
                    .out_w = width,
                    .encoder = true,
                    .glue_scales = {}};
  if (!net->plan(pieces[0], image, shapes, error)) {
    error = "encoder: " + error;
    return nullptr;
  }
  for (std::size_t k = 0; k < reduce.size(); ++k) {
    const int d = reduce[k];
    const int channels = k == 0 ? 15 : 28;
    Entry at{.ih = height / d,
             .iw = width / d,
             .in_ld = pad8(channels),
             .out_h = height / (2 * d),
             .out_w = width / (2 * d),
             .encoder = false,
             .glue_scales = {}};
    at.finish = k + 1 == reduce.size();
    // The input computed on the fly: the last block at full resolution, the one before at half.
    const bool last = k + 1 == reduce.size();
    if (k > 0 && ((last && d == 1) || (k + 2 == reduce.size() && d == 2))) {
      at.glue_scales.assign(reduce.begin(), reduce.begin() + static_cast<std::ptrdiff_t>(k));
      at.glue_reduce = d;
    }
    if (!net->plan(pieces[k + 1], at, shapes, error)) {
      error = "block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  // The uploads on stream finished before another lane (playback) launches the network.
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("loading: ") + cudaGetErrorString(result);
    return nullptr;
  }
  net->loaded();
  return net;
}

}  // namespace kirari::gpu::cuda
