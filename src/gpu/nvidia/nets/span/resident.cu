// The native SPAN with the resident Winograd (docs/cuda-kernels.md), behind SpanFp8Body like
// nets/span/native16.cu: the blocks by nets/span/resident.cuh, in f16, the linear layers around them by
// nets/span/linear.cuh and to_pixel by the direct kernel of nets/span/native.cuh, in f32; or, where that is
// half the rate, the former with their products in f16 by runs added in f32 (Acc::kRuns) and to_pixel by the
// resident Winograd too (nets/span/pixel.cuh), on values around a middle (nets/span/centred.h).
//
// The body goes down the image in bands: each layer finishes one row before the one it reads, and the tensors
// of the blocks are rings of a few more rows than a band (nets/span/band_plan.h). The gate writes a block's
// output over its input, so that three rings hold every block: they fit in L2, and the memory only carries
// the first block's output, which waits for conv_cat, and conv_cat, which waits for to_pixel, both at the
// same place. Tensors of the whole image, 66 MB each at 1080p and 64 channels, would go there and back at
// each layer.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/span/band_plan.h"
#include "gpu/nvidia/nets/span/centred.h"
#include "gpu/nvidia/nets/span/joined.h"
#include "gpu/nvidia/nets/span/linear.cuh"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/pixel.cuh"
#include "gpu/nvidia/nets/span/resident.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace sn = span_native;

using span_bands::Rows;
using span_bands::Tensor;
using span_bands::Wave;

constexpr std::int64_t kAlign = 256;
static_assert(span_bands::kCell == sn::resident::kCellH);

// Sums: of the layers around the blocks.
template <int C, sn::Acc Sums>
class ResidentBody final : public SpanFp8Body {
  static constexpr int kBlocks = SpanFp8Weights::kBlocks, kTensors = 1 + span_bands::kRings;
  static constexpr bool kRuns = Sums == sn::Acc::kRuns;
  static constexpr bool kSharedWeights = C == 48;  // of the direct to_pixel (SpanSharedWeights::Auto)

 public:
  ResidentBody(int height, int width) : fh_(height / 2), fw_(width / 2) {}

  bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) override {
    used_ = weights.blocks;
    const auto sent = [&](cudaError_t result) {
      if (result == cudaSuccess) return true;
      static_cast<void>(cudaGetLastError());
      status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
      error = std::string("resident SPAN weights: ") + cudaGetErrorString(result);
      return false;
    };
    const auto put = [&](Conv& to, const float* bias, int cout, const std::vector<std::uint32_t>& packed) {
      return sent(to.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t))) &&
             sent(to.b.upload(bias, static_cast<std::size_t>(cout) * sizeof(float)));
    };
    // The tensors of conv_cat, as the rings: S, X, T1.
    const std::vector<float> image = sn::image_weights(weights.first, C);
    const sn::Joined joined = sn::join(weights.concat, weights.first, C);
    if (!sent(prepare())) return false;
    configure_band(weights.band);
    const float *first = weights.first.bias, *cat = joined.bias.data(), *pixel = weights.pixel.bias;
    sn::Centred centred;
    std::vector<std::uint32_t> last;
    if constexpr (kRuns) {
      centred = sn::centre(weights, image, joined, C);
      if (!sent(outside_.upload(centred.outside.data(), centred.outside.size() * sizeof(std::uint16_t))))
        return false;
      centred.pixel = sn::pixel::pack_bias(centred.pixel.data());
      first = centred.first.data(), cat = centred.joined.data(), pixel = centred.pixel.data();
      last = sn::pixel::pack<C>(weights.pixel.weights);
    } else {
      last = sn::pack(weights.pixel.weights, sn::kPixel, 9, C);
    }
    if (!put(first_, first, C, sn::linear::pack<C, 0>(nullptr, image.data())) ||
        !put(cat_, cat, C, sn::linear::pack<C, 3>(joined.tensors.data(), joined.image.data())) ||
        !put(pixel_, pixel, sn::kPixel, last))
      return false;
    for (int b = 0; b < used_; ++b) {
      const auto& conv = weights.conv[b];
      const auto& gate = weights.attention[b];
      if (!put(conv_[b][0], conv[0].bias, C, sn::resident::pack<C, false>(conv[0].weights)) ||
          !put(conv_[b][1], conv[1].bias, C, sn::resident::pack<C, false>(conv[1].weights)) ||
          !put(conv_[b][2], conv[2].bias, C, sn::resident::pack<C, true>(conv[2].weights)))
        return false;
      if constexpr (C == 64) {
        std::vector<std::uint32_t> gw;
        std::vector<float> gb_and_scale;
        sn::resident::pack_gate_int8_64(gate.weights, gate.bias, gw, gb_and_scale);
        if (!put(gate_[b], gb_and_scale.data(), static_cast<int>(gb_and_scale.size()), gw)) return false;
      } else {
        if (!put(gate_[b], gate.bias, C, sn::resident::pack_gate<C>(gate.weights))) return false;
      }
    }
    status = SpanFp8Status::Ok;
    return true;
  }

  std::int64_t workspace_bytes() const override {
    std::int64_t total = 0;
    for (int i = 0; i < kTensors; ++i) total += bytes(rows_of(static_cast<Tensor>(i)));
    return total;
  }

  void bind(void* workspace) override {
    auto* at = static_cast<char*>(workspace);
    for (int i = 0; i < kTensors; ++i) {
      t_[i] = at;
      at += bytes(rows_of(static_cast<Tensor>(i)));
    }
    bound_ = workspace != nullptr;
  }

  bool launch_body(cudaStream_t stream, const void* input, std::string& error) override {
    if (!bound_) {
      error = "work area missing";
      return false;
    }
    static_cast<void>(cudaGetLastError());
    for (int i = 0; i < span_bands::waves(band_, fh_, used_); ++i)
      wave(stream, static_cast<const char*>(input), span_bands::wave(i * band_, band_, fh_, used_));
    return !failed(error);
  }

  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error) override {
    if (!bound_) {
      error = "work area missing";
      return false;
    }
    if (output == nullptr && ring.surface.object == 0) {
      error = "neither output nor surface";
      return false;
    }
    std::conditional_t<kRuns, sn::pixel::Params, sn::Params> p;
    p.out = static_cast<__half*>(output);
    p.w = pixel_.w.template as<uint4>();
    p.bias = pixel_.b.template as<float>();
    p.fh = fh_;
    p.fw = fw_;
    p.surface = ring.surface;
    p.surf_w = ring.width;
    p.surf_h = ring.height;
    if constexpr (kRuns) {
      p.in = tensor(Tensor::S);
      p.outside = outside_.template as<char>();
      p.y1 = fh_;
      const unsigned blocks = winograd::share_tiles(p, sms_);
      sn::pixel::convolution<C><<<blocks, sn::pixel::kThreads, sn::pixel::Shape<C>::kShared, stream>>>(p);
    } else {
      p.in[0] = reinterpret_cast<const __half*>(tensor(Tensor::S));
      const dim3 grid(static_cast<unsigned>((fw_ + sn::kTW - 1) / sn::kTW),
                      static_cast<unsigned>((fh_ + sn::kTH - 1) / sn::kTH));
      sn::conv_kernel<C, sn::kPixel, 9, 1, sn::Src::kNhwc, sn::Mode::kPixel, false, Sums, kSharedWeights>
          <<<grid, sn::kThreads, sn::smem_bytes(C, sn::kPixel, 9, kSharedWeights), stream>>>(p);
    }
    return !failed(error);
  }

 private:
  struct Conv {
    DeviceBuffer w, b;
  };

  int rows_of(Tensor i) const {
    return i == Tensor::S ? fh_ : std::min(span_bands::ring_rows(i, band_, used_), fh_);
  }
  char* tensor(Tensor i) const { return t_[static_cast<std::size_t>(i)]; }
  std::int64_t bytes(int rows) const {
    return (std::int64_t{rows} * fw_ * C * 2 + kAlign - 1) / kAlign * kAlign;
  }

  // Once prepare() has counted the SMs.
  void configure_band(int band) {
    int device = 0, l2 = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess)
      static_cast<void>(cudaGetLastError());
    const span_bands::Stage stage{.cache = l2,
                                  .sms = sms_,
                                  .row = bytes(1),
                                  .height = fh_,
                                  .columns = (fw_ + sn::resident::kWidth - 1) / sn::resident::kWidth,
                                  .blocks = used_};
    if (band == SpanFp8Weights::kBandAuto) band = span_bands::ring_band(stage);
    // At least a row for the last wave (span_bands::wave).
    band_ = band <= 0 || band >= fh_ ? (fh_ + 3) / 4 * 4 : (std::max(band, used_ + 2) + 3) / 4 * 4;
    cached_ = span_bands::in_cache(stage, band_);
  }

  // One block takes the shared memory of a whole SM.
  cudaError_t prepare() {
    int device = 0;
    cudaError_t result = cudaGetDevice(&device);
    if (result == cudaSuccess) result = cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device);
    const auto allow = [&](const auto& kernel, int shared) {
      if (result == cudaSuccess) result = allow_shared(kernel, shared);
    };
    allow(sn::resident::kConvolution<C, false>, sn::resident::Shape<C>::kShared);
    allow(sn::resident::kConvolution<C, true>, sn::resident::Shape<C>::kShared);
    allow(sn::linear::convolution<C, 0, Sums>, sn::linear::Shape<C, 0>::kShared);
    allow(sn::linear::convolution<C, 3, Sums>, sn::linear::Shape<C, 3>::kShared);
    if constexpr (kRuns) allow(sn::pixel::convolution<C>, sn::pixel::Shape<C>::kShared);
    return result;
  }

  // The rows of a tensor of block b for a launch that touches none above `from`.
  sn::resident::Ring ring(Tensor i, int b, int from) const {
    const int rows = rows_of(i), shift = span_bands::ring_shift(i, b);
    return {.rows = rows, .origin = (std::max(from, 0) + shift) / rows * rows - shift};
  }

  // Layer 0 is conv_1; the three convolutions of block b follow, 3·b + 1 to 3·b + 3; conv_cat goes with the
  // last one.
  void wave(cudaStream_t stream, const char* image, const Wave& front) const {
    linear<0>(stream, first_, image, {}, Tensor::X, front.rows(0));
    for (int b = 0; b < used_; ++b) {
      block<false>(stream, b, 0, front);
      block<false>(stream, b, 1, front);
      block<true>(stream, b, 2, front);
    }
    linear<3>(stream, cat_, image, {Tensor::S, Tensor::X, Tensor::T1}, Tensor::S, front.rows(3 * used_));
  }

  template <int Rings>
  void linear(cudaStream_t stream, const Conv& conv, const char* image,
              const std::array<Tensor, static_cast<std::size_t>(Rings)>& from, Tensor to, Rows rows) const {
    if (rows.from >= rows.to) return;
    sn::linear::Params p;
    p.image = image;
    for (std::size_t i = 0; i < from.size(); ++i) {
      p.in[i] = tensor(from[i]);
      p.in_ring[i] = ring(from[i], used_ - 1, rows.from);
    }
    p.out = tensor(to);
    p.out_ring = ring(to, 0, rows.from);
    p.w = conv.w.template as<uint4>();
    p.bias = conv.b.template as<float>();
    p.fh = fh_;
    p.fw = fw_;
    p.y0 = rows.from;
    p.y1 = rows.to;
    sn::linear::convolution<C, Rings, Sums>
        <<<static_cast<unsigned>(sms_), sn::linear::Shape<C, Rings>::kThreads,
           sn::linear::Shape<C, Rings>::kShared, stream>>>(p);
  }

  // The convolution i of block b; Gate: the third one, with the end of the block.
  template <bool Gate>
  void block(cudaStream_t stream, int b, int i, const Wave& front) const {
    const Rows rows = front.rows(span_bands::conv_layer(b, i));
    if (rows.from >= rows.to) return;
    const span_bands::Link link = span_bands::link(b, i);
    const int top = rows.from - (rows.from + 3 * b + i + 1) % sn::resident::kCellH, above = top - 1;
    sn::resident::Params p;
    p.in = tensor(link.from);
    p.out = tensor(link.to);
    p.in_ring = ring(link.from, b, above);
    p.out_ring = ring(link.to, b, above);
    if constexpr (Gate) {
      const Tensor x = span_bands::link(b, 0).from;
      p.skip = tensor(x);
      p.skip_ring = ring(x, b, above);
      p.w1 = gate_[b].w.template as<uint4>();
      p.b1 = gate_[b].b.template as<float>();
    }
    p.w = conv_[b][i].w.template as<uint4>();
    p.bias = conv_[b][i].b.template as<float>();
    p.fh = fh_;
    p.fw = fw_;
    p.y0 = rows.from;
    p.y1 = rows.to;
    p.top = top;
    if (cached_) p.dead = dead(span_bands::dropped(front, b, i, used_));
    const unsigned blocks = winograd::share_tiles(p, sms_);
    sn::resident::kConvolution<C, Gate>.of(
        p.dead)<<<blocks, sn::resident::kThreads, sn::resident::Shape<C>::kShared, stream>>>(p);
  }

  Dead dead(const span_bands::Dropped& of) const {
    const int count = of.rows.to - of.rows.from, rows = rows_of(of.tensor);
    if (count <= 0) return {};
    return dead_rows(tensor(of.tensor), std::int64_t{fw_} * C * 2, rows,
                     (of.rows.from + span_bands::ring_shift(of.tensor, of.block)) % rows, count);
  }

  static bool failed(std::string& error) {
    const cudaError_t result = cudaGetLastError();
    if (result == cudaSuccess) return false;
    error = std::string("launch of the resident SPAN: ") + cudaGetErrorString(result);
    return true;
  }

  int fh_, fw_;
  int used_ = kBlocks;
  int sms_ = 0;
  int band_ = 0;         // rows of a wave, whole cells
  bool cached_ = false;  // the L2 holds the tensors: what was read is thrown away
  bool bound_ = false;
  Conv first_, cat_, pixel_;
  DeviceBuffer outside_;  // of conv_cat's output, for Acc::kRuns (centred.h)
  std::array<std::array<Conv, 3>, kBlocks> conv_;
  std::array<Conv, kBlocks> gate_;
  std::array<char*, kTensors> t_{};
};

template <sn::Acc Sums>
std::unique_ptr<SpanFp8Body> body(int height, int width, int channels) {
  if (channels == 48) return std::make_unique<ResidentBody<48, Sums>>(height, width);
  return std::make_unique<ResidentBody<64, Sums>>(height, width);
}

}  // namespace

std::unique_ptr<SpanFp8Body> make_span_resident_body(int height, int width, int channels, bool runs) {
  return runs ? body<sn::Acc::kRuns>(height, width, channels) : body<sn::Acc::kF32>(height, width, channels);
}

int span_resident_shared(int channels) {
  return channels == 48 ? sn::resident::Shape<48>::kShared : sn::resident::Shape<64>::kShared;
}

}  // namespace kirari::gpu::cuda
