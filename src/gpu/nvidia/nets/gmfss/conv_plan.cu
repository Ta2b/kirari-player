// The planning of GMFSS's native networks (nets/gmfss/plan.cuh): the tensors placed by lifetime, then each
// convolution set to its fixed shape (nets/gmfss/conv_shape.cu) and packed for it (cn::Dense, the weights of
// the shape's tile by cn::packed_weights).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/nvidia/nets/gmfss/grid.cuh"
#include "gpu/nvidia/nets/gmfss/plan.cuh"
#include "gpu/nvidia/tuned_device.h"

namespace kirari::gpu::cuda::gmfss_plan {
namespace {

using cn::Kind;

Kind kind_of(const onnx::GmfssGridStep& step, bool image) {
  if (image) return Kind::kImage;
  if (step.shuffle) return Kind::kShuffle;
  if (step.conv.transposed) return Kind::kPhase;
  return step.conv.stride == 2 ? Kind::kHalf : Kind::kSame;
}

// Weight (o, tap, c) of a convolution, zero in the channel padding.
float weight_of(const onnx::GmfssGridConv& conv, int o, int tap, int c) {
  if (o >= conv.cout || c >= conv.cin) return 0.F;
  const int taps = conv.transposed ? 16 : 9;
  return conv.weights[(static_cast<std::size_t>(o) * taps + tap) * conv.cin + c];
}

// The FP16 weights [phase][cout][tap][cin] and the biases [phase][cout] of a convolution, which
// cn::packed_weights packs for each tile. Transpose: taps (ty, tx) at offsets py - 1 + ty, weights (3 - py -
// 2 ty, 3 - px - 2 tx). PixelShuffle: channel c of the phase is channel c · 4 + phase.
cn::Dense dense_of(const onnx::GmfssGridStep& step, const Layer& layer) {
  const onnx::GmfssGridConv& conv = step.conv;
  cn::Dense d;
  d.phases = layer.phases;
  d.cout = layer.cout;
  d.taps = layer.kind == Kind::kPhase ? 4 : 9;
  d.cin = layer.cin;
  const int real_out = step.shuffle ? conv.cout / 4 : conv.cout;
  const auto source = [&](int ph, int o) { return step.shuffle ? o * 4 + ph : o; };
  d.w.reserve(static_cast<std::size_t>(d.phases) * static_cast<std::size_t>(d.cout) *
              static_cast<std::size_t>(d.taps) * static_cast<std::size_t>(d.cin));
  for (int ph = 0; ph < d.phases; ++ph) {
    const int py = ph >> 1, px = ph & 1;
    for (int o = 0; o < d.cout; ++o)
      for (int tap = 0; tap < d.taps; ++tap) {
        const int at =
            layer.kind == Kind::kPhase ? (3 - py - 2 * (tap >> 1)) * 4 + (3 - px - 2 * (tap & 1)) : tap;
        for (int c = 0; c < d.cin; ++c)
          d.w.push_back(__float2half_rn(o < real_out ? weight_of(conv, source(ph, o), at, c) : 0.F));
      }
    for (int o = 0; o < d.cout; ++o)
      d.bias.push_back(o < real_out ? conv.bias[static_cast<std::size_t>(source(ph, o))] : 0.F);
  }
  return d;
}

bool shuffle_ring_source(const Layer& layer) {
  const auto& c = layer.shape.cfg;
  return layer.kind == Kind::kShuffle && layer.cin == 64 && layer.in_ld == 64 && layer.cout == 64 &&
         layer.out_ld == 64 && layer.phases == 4 && layer.in_slope == 1.F && !layer.activation &&
         layer.skip < 0 && c.kc == 64 && c.ct == 64;
}

// Conv_last at its reference shape, the only one of its 3 channels: gmfss_grid_rgb::conv_rgb.
bool supports_rgb(const Layer& layer) {
  const cn::Config& cfg = layer.shape.cfg;
  return layer.rgb && cfg.kc == 16 && cfg.ct == 16 && cfg.rows == 2;
}

}  // namespace

bool phased(cn::Kind kind) {
  return kind == cn::Kind::kPhase || kind == cn::Kind::kShuffle;
}

cn::Params params_of(const Layer& layer, Rows rows, const __half* from, __half* to, const __half* skip) {
  cn::Params p;
  p.in = from;
  p.in_ld = layer.in_ld;
  p.in_plane = static_cast<long>(rows.ih) * layer.iw;
  p.ih = rows.ih;
  p.iw = layer.iw;
  p.out = to;
  p.out_ld = layer.out_ld;
  p.out_ch = layer.out_ld;
  p.oh = rows.oh;
  p.ow = layer.ow;
  p.w = layer.pack.as<const uint4>();
  p.bias = layer.bias.as<const float>();
  p.slope = layer.activation ? layer.slope.as<const float>() : nullptr;
  p.skip = skip;
  p.skip_ld = layer.skip_ld;
  p.cin = layer.cin;
  p.tiles = layer.cout / layer.shape.cfg.ct;
  p.in_slope = layer.in_slope;
  return p;
}

ConvNet::ConvNet(int height, int width) : height_(height), width_(width) {
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess)
    static_cast<void>(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device));
  sms_ = std::max(sms_, 1);
}

Tuner ConvNet::select_plan(const onnx::GmfssGrid& grid, const Io& io, const Tuner& tuner) {
  const char* tail = std::getenv("KIRARI_AB_GMFSS_GRID_TAIL");  // env: bench
  Tuner plan = tuner;
  // GridNet Union 1080p on the measurement card (tuned_device). A bit marks a layer where CT64/R1 beat CT32
  // with the same FP32 sums. The others stay at CT32.
  // reserved paths: gmfss_grid_masks, gmfss_feature_width, KIRARI_AB_GMFSS_GRID_TAIL
  const bool tuned = tuned_device();
  const bool rgb_tuned = io.rgb >= 0 && tuned;
  if (rgb_tuned && io.features_c8 && grid.steps.size() == 45 && height_ == 576 && width_ == 960)
    plan.fixed_large_mask = 0xbfffc17d3bcULL;
  if (io.image >= 0 && grid.steps.size() == 6 && height_ == 576 && width_ == 960 && tuned) {
    // FeatureNet Union FP32: CT32 for the image, CT64 for the next five layers.
    plan.fixed_large_mask = 0b111110;
  }
  try_tail_ = rgb_tuned && width_ <= 960 && height_ >= gmfss_grid_tail::kRingRows &&
              plan.fixed_large_mask != 0 && (tail == nullptr || std::string_view(tail) != "0");
  return plan;
}

bool ConvNet::plan(const onnx::GmfssGrid& grid, const Io& io, const Tuner& tuner, std::string& error) {
  if (grid.steps.empty()) {
    error = "empty network";
    return false;
  }
  tail_on_ = false;
  const Tuner plan = select_plan(grid, io, tuner);
  place(grid, io);
  layers_ = std::vector<Layer>(grid.steps.size());
  for (std::size_t i = 0; i < grid.steps.size(); ++i) {
    Layer& layer = layers_[i];
    if (!layout(grid.steps[i], io, layer, error) || !build(grid.steps[i], plan, layer, error)) {
      error = "convolution " + std::to_string(i) + ": " + error;
      return false;
    }
    // The other layers still read their output in NHWC format.
    layer.rgb = layer.rgb && i + 1 == grid.steps.size();
  }
  return true;
}

bool ConvNet::fp32_tail_shape(const Layer& first, const Layer& last) const {
  // try_tail_ already filters the measurement card (tuned_device). The FP32 producer is qualified on 60 SMs,
  // the 576×960 Union GridNet and the same shapes as the fixed CT64 → RGB plan.
  const auto& producer = first.shape.cfg;
  const auto& consumer = last.shape.cfg;
  return sms_ == 60 && height_ == 576 && width_ == 960 && layers_.size() == 45 && first.ih == height_ &&
         first.iw == width_ && first.oh == height_ && first.ow == width_ && producer.ct == 64 &&
         producer.rows == 1 && consumer.kc == 16 && consumer.rows == 2;
}

bool ConvNet::tail_ready() const {
  if (!try_tail_ || layers_.size() < 2) return false;
  const std::size_t i = layers_.size() - 2;
  const Layer& first = layers_[i];
  const Layer& last = layers_[i + 1];
  if (!fp32_tail_shape(first, last)) return false;
  const Placed& scratch = tensor(first.to);
  const auto bytes =
      std::int64_t{gmfss_grid_tail::kRingRows} * last.iw * 64 * static_cast<std::int64_t>(sizeof(__half));
  return shuffle_ring_source(first) && last.from == first.to && last.ih == 2 * first.oh &&
         last.iw == 2 * first.ow && last.cin == 64 && last.in_ld == 64 && last.skip < 0 &&
         last.in_slope == 1.F && supports_rgb(last) && scratch.external < 0 &&
         scratch.first == static_cast<int>(i) && scratch.last == static_cast<int>(i + 1) &&
         scratch.bytes >= bytes;
}

bool ConvNet::run(cudaStream_t stream, void* zone, std::span<const void* const> bound, __half* rgb) const {
  const auto parameters = [&](const Layer& layer, __half* out) {
    const __half* skip = layer.skip >= 0 ? address(layer.skip, zone, bound) : nullptr;
    return params_of(layer, {.ih = layer.ih, .oh = layer.oh}, address(layer.from, zone, bound), out, skip);
  };
  bool written = false;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const Layer& layer = layers_[i];
    const Shape& shape = layer.shape;
    const bool direct = rgb != nullptr && supports_rgb(layer);
    const cn::Params p = parameters(layer, direct ? rgb : address(layer.to, zone, bound));
    if (tail_on_ && separate_tail_output(i, rgb)) {
      const Layer& head = layers_[++i];
      const cn::Params q = parameters(head, rgb);
      gmfss_grid_tail::enqueue(p, q, stream);
      written = true;
    } else if (direct) {
      gmfss_grid_rgb::conv_rgb<<<shape.grid, cn::kThreads, shape.smem, stream>>>(p);
      written = true;
    } else {
      shape.launch(shape.grid, shape.smem, stream, p);
    }
  }
  return written;
}

bool ConvNet::separate_tail_output(std::size_t index, const __half* rgb) const {
  return index + 2 == layers_.size() && rgb != nullptr;
}

__half* ConvNet::address(int id, void* zone, std::span<const void* const> bound) const {
  const Placed& t = tensor(id);
  if (t.external < 0) return at(zone, t);
  return static_cast<__half*>(const_cast<void*>(bound[static_cast<std::size_t>(t.external)]));
}

void ConvNet::lifetimes(const onnx::GmfssGrid& grid, const Io& io) {
  const auto steps = static_cast<int>(grid.steps.size());
  for (std::size_t s = 0; s < grid.steps.size(); ++s) {
    const onnx::GmfssGridStep& step = grid.steps[s];
    const auto now = static_cast<int>(s);
    Placed& to = tensors_[static_cast<std::size_t>(step.to)];
    to.first = std::min(to.first, now);
    for (const int read : {step.from, step.skip}) {
      if (read >= 0) tensors_[static_cast<std::size_t>(read)].last = now;
    }
  }
  for (const int id : io.written) tensors_[static_cast<std::size_t>(id)].first = -1;
  for (const int id : io.kept) tensors_[static_cast<std::size_t>(id)].last = steps;
  // A tensor written but never read back lives at least as long as its write: otherwise it could overlap the
  // input of the convolution that writes it.
  for (Placed& t : tensors_) t.last = std::max(t.last, t.first);
}

// The lifetime and place of each tensor of the zone: the largest first, each as low as possible in the zone
// without overlapping an already placed tensor that lives at the same time.
void ConvNet::place(const onnx::GmfssGrid& grid, const Io& io) {
  tensors_.assign(grid.tensors.size(), Placed{});
  for (std::size_t i = 0; i < grid.tensors.size(); ++i) {
    const onnx::GmfssGridTensor& t = grid.tensors[i];
    Placed& p = tensors_[i];
    const bool full = t.level == onnx::kGmfssFullLevel;
    p.height = full ? 2 * height_ : height_ >> t.level;
    p.width = full ? 2 * width_ : width_ >> t.level;
    p.channels = t.channels;
    p.bytes = cn::align256(std::int64_t{p.height} * p.width * p.channels * 2);
    p.first = static_cast<int>(grid.steps.size());
    p.last = -1;
  }
  for (std::size_t e = 0; e < io.external.size(); ++e)
    tensors_[static_cast<std::size_t>(io.external[e])].external = static_cast<int>(e);
  lifetimes(grid, io);
  pack();
}

void ConvNet::pack() {
  zone_bytes_ = 0;
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    if (tensors_[i].external < 0) order.push_back(i);
  }
  std::ranges::stable_sort(
      order, [&](std::size_t a, std::size_t b) { return tensors_[a].bytes > tensors_[b].bytes; });
  std::vector<std::size_t> placed;
  for (const std::size_t i : order) {
    Placed& p = tensors_[i];
    std::vector<std::pair<std::int64_t, std::int64_t>> taken;
    for (const std::size_t j : placed) {
      const Placed& q = tensors_[j];
      if (q.first <= p.last && p.first <= q.last) taken.emplace_back(q.offset, q.offset + q.bytes);
    }
    std::ranges::sort(taken);
    std::int64_t offset = 0;
    for (const auto& [begin, end] : taken) {
      if (offset + p.bytes <= begin) break;
      offset = std::max(offset, end);
    }
    p.offset = offset;
    zone_bytes_ = std::max(zone_bytes_, offset + p.bytes);
    placed.push_back(i);
  }
}

bool ConvNet::layout(const onnx::GmfssGridStep& step, const Io& io, Layer& layer, std::string& error) const {
  const onnx::GmfssGridConv& conv = step.conv;
  const Placed& from = tensor(step.from);
  const Placed& to = tensor(step.to);
  const bool image = step.from == io.image;
  layer.kind = kind_of(step, image);
  layer.blocked8 = io.features_c8 && step.from > 0 && step.from < onnx::kGmfssGridInputs;
  if (layer.blocked8 && (layer.kind != Kind::kSame || conv.cin < 128 || conv.cin % 8 != 0)) {
    error = "GridNet feature input by groups of eight";
    return false;
  }
  if (image && (conv.stride != 2 || conv.cin > 3 || conv.transposed || step.shuffle)) {
    error = "the frame is only read in 3 × 3 of stride 2";
    return false;
  }
  if (to.external >= 0) {
    error = "a convolution does not write an external tensor";
    return false;
  }
  const bool phases = phased(layer.kind);
  layer.phases = phases ? 4 : 1;
  layer.cout = pad16(step.shuffle ? conv.cout / 4 : conv.cout);
  layer.from = step.from;
  layer.to = step.to;
  layer.skip = step.skip;
  layer.cin = pad16(conv.cin);
  layer.in_ld = from.channels;
  layer.out_ld = to.channels;
  layer.ih = from.height;
  layer.iw = from.width;
  layer.oh = phases ? from.height : to.height;
  layer.ow = phases ? from.width : to.width;
  layer.in_slope = conv.in_slope;
  layer.activation = conv.out_slope != 1.F;
  layer.rgb = step.to == io.rgb && layer.kind == Kind::kSame && conv.cin == 64 && conv.cout == 3 &&
              layer.out_ld == 8 && step.skip < 0 && !layer.activation;
  return validate_layout(layer, error);
}

bool ConvNet::validate_layout(Layer& layer, std::string& error) const {
  const Placed& from = tensor(layer.from);
  const Placed& to = tensor(layer.to);
  const bool phases = phased(layer.kind);
  const int scale = phases ? 2 : 1;
  if (layer.cin != layer.in_ld || to.height != scale * layer.oh || to.width != scale * layer.ow ||
      (cn::stride_of(layer.kind) == 2 && (from.height != 2 * to.height || from.width != 2 * to.width))) {
    error = "input channels or output size";
    return false;
  }
  if (phases && layer.activation) {
    error = "a phased output has no activation";
    return false;
  }
  if (layer.skip >= 0) {
    const Placed& skip = tensor(layer.skip);
    layer.skip_ld = skip.channels;
    if (phases || skip.channels != to.channels || skip.height != to.height) {
      error = "residual";
      return false;
    }
  }
  return true;
}

// The fixed shape, then the bias, the slope and the weights packed for its tile, uploaded.
bool ConvNet::build(const onnx::GmfssGridStep& step, const Tuner& tuner, Layer& layer, std::string& error) {
  const auto sent = [&](cudaError_t result) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("weights: ") + cudaGetErrorString(result);
    return false;
  };
  if (!tune_fixed(tuner.fixed_large_mask, layer, error)) return false;
  const cn::Dense dense = dense_of(step, layer);
  if (layer.activation) {
    const std::vector<float> slope(static_cast<std::size_t>(layer.cout), step.conv.out_slope);
    if (!sent(layer.slope.upload(slope.data(), slope.size() * sizeof(float), tuner.stream))) return false;
  }
  if (!sent(layer.bias.upload(dense.bias.data(), dense.bias.size() * sizeof(float), tuner.stream)))
    return false;
  const std::vector<std::uint32_t> packed = cn::packed_weights(dense, layer.shape.cfg.ct);
  return sent(layer.pack.upload(packed.data(), packed.size() * sizeof(std::uint32_t), tuner.stream));
}

}  // namespace kirari::gpu::cuda::gmfss_plan
