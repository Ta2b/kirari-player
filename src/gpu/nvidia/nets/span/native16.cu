// The native FP16 SPAN (docs/engines.md) behind SpanFp8Body: the kernels of nets/span/native.cuh. 3 · blocks
// + 3 launches per frame, like a SPAN launched layer by layer, but:
//   - the unshuffle is fused into the load of conv_1 (one launch fewer);
// - the concatenation no longer exists: conv_cat reads the four tensors where their convolutions wrote them
//     (three writes of 2·C bytes per pixel fewer);
//   - sums in f16 by default, the full Tensor Core rate; in f32 with SpanFp8Weights::sums;
// - the body in bands (SpanFp8Weights::band): each layer reads what the previous one has just written, still
//     in L2, instead of 4 GB per frame in memory.
// The work zone holds six tensors of C FP16 channels (768 B per pixel at 64 channels, as before).
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/span/band_plan.h"
#include "gpu/nvidia/nets/span/native.cuh"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/wino.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace sn = span_native;

using span_bands::Front;
using span_bands::Rows;

// The default bands (SpanFp8Weights::kBandAuto): the most rows, in steps of 32, such that two slices, the
// layer read and the layer written, fit in two thirds of L2; the whole image if it fits there; never fewer
// than 64. On the RTX 4070 Ti bench (48 MB of L2, b8f64), these are the best: 128 rows at 1080p, 192 at 720p,
// the whole image at 540p.
int auto_band(int width, int height, int channels) {
  int device = 0, l2 = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 64;
  }
  const std::int64_t row = std::int64_t{width} * channels * 2;
  const std::int64_t rows = 2 * std::int64_t{l2} / 3 / (2 * row);
  if (rows >= height) return 0;
  return static_cast<int>(std::max<std::int64_t>(rows / 32 * 32, 64));
}

constexpr std::int64_t kAlign = 256;
constexpr std::int64_t align_up(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

// The output's shift (SpanFp8Body::shift_output): one thread per pixel of a row, its three planes.
__global__ void shift_planes(const __half* from, __half* to, int height, int width, int dx, int dy) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y);
  const int sx = x - dx, sy = y - dy;
  if (x >= width || sx < 0 || sx >= width || sy < 0 || sy >= height) return;
  const long plane = static_cast<long>(height) * width;
  const long at = static_cast<long>(y) * width + x, src = static_cast<long>(sy) * width + sx;
#pragma unroll
  for (int c = 0; c < 3; ++c) to[c * plane + at] = from[c * plane + src];
}

template <int C, sn::Acc A>
class NativeBody final : public SpanFp8Body {
  using M = sn::Mode;
  using S = sn::Src;
  // Shared memory under 48 KB, shared weights included: no cudaFuncSetAttribute, two blocks per SM.
  static_assert(sn::smem_bytes(C, C, 9, true) <= 48 * 1024 && sn::smem_bytes(C, C, 9) <= 48 * 1024 &&
                sn::smem_bytes(C, sn::kPixel, 9, true) <= 48 * 1024 &&
                sn::smem_bytes(C, sn::kPixel, 9) <= 48 * 1024);
  static constexpr int kBlocks = SpanFp8Weights::kBlocks;
  static constexpr int kLayers = kSpanBodyLayers;  // conv_1, the blocks, conv_cat
  // S0: conv_1, then (in place) conv_cat, which to_pixel reads.
  enum Tensor : int { kS0, kK1, kX0, kX1, kT1, kT2, kTensors };

 public:
  NativeBody(int height, int width) : fh_(height / 2), fw_(width / 2) {
    grid_ = dim3(static_cast<unsigned>((fw_ + sn::kTW - 1) / sn::kTW),
                 static_cast<unsigned>((fh_ + sn::kTH - 1) / sn::kTH));
  }

  bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) override {
    configure(weights);
    const auto sent = [&](cudaError_t result) {
      if (result == cudaSuccess) return true;
      static_cast<void>(cudaGetLastError());
      status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
      error = std::string("poids du SPAN FP16 natif : ") + cudaGetErrorString(result);
      return false;
    };
    const auto put = [&](Conv& to, const SpanFp8ConvView& view, int cout, int taps, int cin) {
      const std::vector<std::uint32_t> packed = sn::pack(view.weights, cout, taps, cin);
      return sent(to.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t))) &&
             sent(to.b.upload(view.bias, static_cast<std::size_t>(cout) * sizeof(float)));
    };
    const auto put_wino = [&](Conv& to, const SpanFp8ConvView& view) {
      const std::vector<std::uint32_t> packed =
          vertical_ ? sn::vertical::pack<C>(view.weights) : sn::pack_wino(view.weights, C, C);
      return sent(to.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t))) &&
             sent(to.b.upload(view.bias, static_cast<std::size_t>(C) * sizeof(float)));
    };
    if (!put(first_, weights.first, C, 9, sn::kImageCh) || !put(cat_, weights.concat, C, 1, 4 * C) ||
        !put(pixel_, weights.pixel, sn::kPixel, 9, C))
      return false;
    for (int b = 0; b < used_; ++b) {
      for (int i = 0; i < 3; ++i) {
        const bool use_winograd = (wino_ || vertical_) && !(second_direct_ && i == 1);
        if (!(use_winograd ? put_wino(conv_[b][i], weights.conv[b][i])
                           : put(conv_[b][i], weights.conv[b][i], C, 9, C)))
          return false;
      }
      if (!put(attention_[b], weights.attention[b], C, 1, C)) return false;
    }
    status = SpanFp8Status::Ok;
    return true;
  }

  std::int64_t workspace_bytes() const override {
    return tensor_bytes(fh_) + (kTensors - 1) * tensor_bytes(rolling_rows_ ? rolling_rows_ : fh_);
  }

  void bind(void* workspace) override {
    auto* bytes = static_cast<std::uint8_t*>(workspace);
    t_[kS0] = reinterpret_cast<__half*>(bytes);
    const auto full = tensor_bytes(fh_);
    const auto step = tensor_bytes(rolling_rows_ ? rolling_rows_ : fh_);
    for (int i = 1; i < kTensors; ++i) t_[i] = reinterpret_cast<__half*>(bytes + full + (i - 1) * step);
    bound_ = workspace != nullptr;
  }

  bool launch_body(cudaStream_t stream, const void* input, std::string& error) override {
    if (!bound_) {
      error = "zone de travail absente";
      return false;
    }
    static_cast<void>(cudaGetLastError());
    // In a compact zone, the masked blocks stay anchored to the global grid.
    const bool bands = (region_ == nullptr || rolling_rows_ != 0) && band_ > 0;
    const int band = bands ? band_ : fh_;
    std::array<int, kLayers> done{};
    for (int top = 0; top < fh_; top += band)
      wave(stream, static_cast<const __half*>(input),
           Front{.fh = fh_, .end = std::min(fh_, top + band), .done = done.data()});
    return !failed(error);
  }

  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error) override {
    if (!bound_) {
      error = "zone de travail absente";
      return false;
    }
    if (output == nullptr && ring.surface.object == 0) {
      error = "ni sortie ni surface";
      return false;
    }
    sn::Params p = params(pixel_, static_cast<__half*>(output));
    p.in[0] = t_[kS0];  // the output of conv_cat
    p.surface = ring.surface;
    p.surf_w = ring.width;
    p.surf_h = ring.height;
    p.mask = core_;  // the tail only writes the core; the body computed its region
    run<C, sn::kPixel, 9, 1, S::kNhwc, M::kPixel, false>(stream, p, Rows{0, fh_});
    return !failed(error);
  }

  // A kernel tile: kTH × kTW half-resolution pixels, 2 kTH × 2 kTW input pixels. The reach: one
  // half-resolution pixel per 3×3 on the longest path (conv_1, three per block, to_pixel; conv_cat and the
  // gate's 1×1 do not add any), counted over the layers actually launched.
  kernels::SpanTileGrid tile_grid() const override {
    const int reach = radius(9) + used_ * 3 * radius(9) + radius(1) + radius(9);
    // After Winograd's roundings, each pair reads up to two rows of its neighbourhood.
    const int vertical_reach = reach + extra_vertical_halo(0, used_ * 3);
    return kernels::SpanTileGrid{.tile_w = 2 * sn::kTW,
                                 .tile_h = 2 * sn::kTH,
                                 .cols = static_cast<int>(grid_.x),
                                 .rows = static_cast<int>(grid_.y),
                                 .reach_cols = kernels::span_reach_tiles(reach, sn::kTW),
                                 .reach_rows = kernels::span_reach_tiles(vertical_reach, sn::kTH),
                                 .shift_step = 2,
                                 .scale = 2,
                                 .shift_step_y = vertical_ ? 4 : 0};
  }

  void pack_tile_layers(std::span<const std::uint8_t> core, std::uint32_t* body) const override {
    const auto grid = tile_grid();
    const int layers = 2 + 3 * used_;
    int previous_x = -1, previous_y = -1;
    for (int layer = 0; layer < layers; ++layer) {
      // conv_1, the blocks' 3×3, conv_cat. After conv_cat, only to_pixel reads a halo.
      const int ahead = std::max(0, 3 * used_ - layer);
      const int rx = kernels::span_reach_tiles(1 + ahead, sn::kTW);
      const int ry = kernels::span_reach_tiles(1 + ahead + extra_vertical_halo(layer, ahead), sn::kTH);
      auto next = std::span(body + static_cast<std::size_t>(layer) * kernels::kSpanTileMaskWords,
                            kernels::kSpanTileMaskWords);
      if (rx == previous_x && ry == previous_y)
        std::copy_n(next.data() - kernels::kSpanTileMaskWords, kernels::kSpanTileMaskWords, next.data());
      else {
        const auto region = kernels::dilate_span_tiles(core, grid.cols, grid.rows, rx, ry);
        kernels::pack_span_tiles(region, next);
      }
      previous_x = rx;
      previous_y = ry;
    }
  }

  void set_tile_masks(const std::uint32_t* region, const std::uint32_t* core, bool layered) override {
    layered_masks_ = layered && !wino_;
    region_ = region;
    core_ = core;
  }

  bool shift_output(cudaStream_t stream, const void* from, void* to, int dx, int dy,
                    std::string& error) override {
    if (from == nullptr || to == nullptr || from == to) {
      error = "décalage de la sortie : tampons absents ou confondus";
      return false;
    }
    const int oh = 4 * fh_, ow = 4 * fw_;
    constexpr unsigned kLine = 256;
    shift_planes<<<dim3((static_cast<unsigned>(ow) + kLine - 1) / kLine, static_cast<unsigned>(oh)), kLine, 0,
                   stream>>>(static_cast<const __half*>(from), static_cast<__half*>(to), oh, ow, dx, dy);
    if (!failed(error)) return true;
    error = "décalage de la sortie : " + error;
    return false;
  }

 private:
  void configure(const SpanFp8Weights& weights) {
    used_ = weights.blocks;
    shared_ = weights.shared_weights == SpanSharedWeights::Auto
                  ? C == 48
                  : weights.shared_weights == SpanSharedWeights::On;
    wino_ = C == sn::kWinoC && A == sn::Acc::kF16 && weights.winograd == SpanWinograd::On;
    second_direct_ = C == 48 && A == sn::Acc::kF16 && !weights.compact_workspace &&
                     weights.winograd == SpanWinograd::VerticalSecondDirect;
    vertical_ =
        (C == 64 || C == 48) && A == sn::Acc::kF16 && !weights.compact_workspace &&
        (weights.winograd == SpanWinograd::Vertical || weights.winograd == SpanWinograd::VerticalUnrolled ||
         weights.winograd == SpanWinograd::VerticalDirectRelu || second_direct_);
    unrolled_ = weights.winograd == SpanWinograd::VerticalUnrolled;
    if constexpr (A == sn::Acc::kF16) configure_gates(weights.winograd);
    if constexpr (C == 48 && A == sn::Acc::kF16) {
      compact_second_ = false;
      if (second_direct_ && vertical_gate_cat_ && weights.shared_weights == SpanSharedWeights::Auto) {
        int device = 0, multiprocessors = 0;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) == cudaSuccess)
          compact_second_ = multiprocessors == 60;
        else
          static_cast<void>(cudaGetLastError());
      }
    }
    configure_bands(weights);
  }

  void configure_gates(SpanWinograd winograd) {
    if constexpr (C == 64) {
      // The 64-channel gate reuses the epilogue on the path measured at 1080p on Ada.
      const bool tuned = used_ == 8 && fw_ == 960 && fh_ == 540 && span_ada_device();
      gate_cache_ = tuned && !shared_ && !wino_ && !vertical_;
      vertical_gate_cat_ = tuned && vertical_ && unrolled_;
      const char* const l1 = std::getenv("KIRARI_AB_SPAN_L1_INPUT");  // env: bench
      vertical_l1_input_ = vertical_gate_cat_ && (l1 == nullptr || std::string_view(l1) != "0");
    } else if constexpr (C == 48) {
      vertical_gate_cat_ = vertical_ && used_ == 5 && fw_ == 960 && fh_ == 540 && span_ada_device();
      direct_relu_ = vertical_gate_cat_ && winograd == SpanWinograd::VerticalDirectRelu;
    }
    configure_gate_cat_override();
  }

  void configure_gate_cat_override() {
    const char* fuse = std::getenv("KIRARI_AB_SPAN_GATE_CAT");  // env: bench
    if (fuse != nullptr && std::string_view(fuse) == "0") vertical_gate_cat_ = false;
    const bool compatible = C == 48 ? used_ == 5 : used_ == 8 && !shared_;
    gate_cat_ = compatible && !wino_ && !vertical_ && fuse != nullptr && std::string_view(fuse) == "1";
  }

  void configure_bands(const SpanFp8Weights& weights) {
    band_ = weights.band == SpanFp8Weights::kBandAuto ? auto_band(fw_, fh_, C) : weights.band;
    if constexpr (C == 64 && A == sn::Acc::kF16) {
      if (weights.compact_workspace && !shared_ && !wino_ && !vertical_ && !gate_cat_ && band_ > 0 &&
          band_ < fh_) {
        const int depth = static_cast<int>(std::bit_ceil(static_cast<unsigned>(band_ + 3 * used_ + 2)));
        if (depth < fh_) rolling_rows_ = depth;
      }
    }
  }

  struct Conv {
    DeviceBuffer w, b;
  };

  std::int64_t tensor_bytes(int rows) const { return align_up(std::int64_t{rows} * fw_ * C * 2); }

  // The radius of a convolution with taps positions (1 or 9).
  static constexpr int radius(int taps) { return taps == 9 ? 1 : 0; }

  int extra_vertical_halo(int layer, int ahead) const {
    if (!vertical_) return 0;
    // The direct c2 are at layers 2, 5, 8... and add no row to the usual radius.
    const int direct = second_direct_ ? std::max(0, used_ - (layer + 1) / 3) : 0;
    return ahead - direct;
  }

  sn::Params params(const Conv& conv, __half* out, int layer = 0) const {
    sn::Params p;
    p.mask = region_;
    if (region_ != nullptr && layered_masks_)
      p.mask += static_cast<std::size_t>(layer) * kernels::kSpanTileMaskWords;
    p.out = out;
    p.w = conv.w.template as<uint4>();
    p.bias = conv.b.template as<float>();
    p.fh = fh_;
    p.fw = fw_;
    return p;
  }

  // A wave: conv_1 up to row front.end, then each layer as far as the previous one allows. What a layer reads
  // has just been written by the previous one and still fits in L2. The buffers shared between layers (T1,
  // T2, X0 and X1 from one block to the next) stay correct: the layer that rewrites a buffer follows by at
  // least three rows the one that still reads it, which never goes back there (docs/engines.md).
  void wave(cudaStream_t stream, const __half* input, Front front) const {
    sn::Params p = params(first_, t_[kS0]);
    p.in[0] = input;
    run<sn::kImageCh, C, 9, 1, S::kImage, M::kPlain, false>(stream, p, front.next(0));
    const int last = used_ - 1;
    const int rolling = rolling_rows_ - 1;
    __half* const x[2] = {t_[kX0], t_[kX1]};
    sn::Params cat = params(cat_, t_[kS0], 3 * used_ + 1);
    cat.in[0] = t_[kS0];
    cat.in[1] = x[used_ % 2];
    cat.in[2] = t_[kK1];
    cat.in[3] = t_[kT1];
    cat.input_row_mask[1] = cat.input_row_mask[2] = cat.input_row_mask[3] = rolling;
    const bool fused = (gate_cat_ || vertical_gate_cat_) && region_ == nullptr;
    const int quantum = vertical_ ? 2 : 1;  // the Winograd pair must have all its inputs before the launch
    for (int b = 0; b < used_; ++b) {
      const __half* in = b == 0 ? t_[kS0] : b == 1 ? t_[kK1] : x[b % 2];
      __half* out = b == 0 ? t_[kK1] : b == last ? x[used_ % 2] : x[(b + 1) % 2];
      sn::Params c1 = params(conv_[b][0], t_[kT1], 3 * b + 1);
      c1.in[0] = in;
      c1.input_row_mask[0] = b == 0 ? -1 : rolling;
      c1.output_row_mask = rolling;
      block<M::kPlain, true>(stream, c1, front.next(1, quantum));
      sn::Params c2 = params(conv_[b][1], t_[kT2], 3 * b + 2);
      c2.in[0] = t_[kT1];
      c2.input_row_mask[0] = c2.output_row_mask = rolling;
      const Rows second_rows = front.next(1, quantum);
      if (second_direct_)
        run_second_direct(stream, c2, second_rows);
      else
        block<M::kPlain, true>(stream, c2, second_rows);
      sn::Params c3 = params(conv_[b][2], out, 3 * b + 3);
      c3.in[0] = t_[kT2];
      c3.skip = in;
      c3.skip_row_mask = b == 0 ? -1 : rolling;
      c3.input_row_mask[0] = c3.output_row_mask = rolling;
      c3.w1 = attention_[b].w.template as<uint4>();
      c3.b1 = attention_[b].b.template as<float>();
      const Rows rows = front.next(1, quantum);
      if constexpr (A == sn::Acc::kF16) {
        if (fused && b == last) {
          const Rows cat_rows = front.next(0);  // exactly the same front as the gate's
          if (vertical_gate_cat_) {
            if (cat_rows.from < cat_rows.to) {
              c3.y0 = cat.y0 = cat_rows.from;
              c3.y1 = cat.y1 = cat_rows.to;
              const int first = cat_rows.from & ~(sn::vertical::kHeight - 1);
              const auto blocks =
                  static_cast<unsigned>((cat_rows.to - 1 - first) / sn::vertical::kHeight + 1);
              sn::vertical::gate_cat<C>
                  <<<dim3(grid_.x, blocks), sn::vertical::kWorkers<C>, sn::vertical::kShared<C>, stream>>>(
                      c3, cat);
            }
            continue;
          }
          if (cat_rows.from < cat_rows.to) {
            cat.y0 = cat_rows.from;
            cat.y1 = cat_rows.to;
            const dim3 grid(grid_.x,
                            static_cast<unsigned>((cat_rows.to - cat_rows.from + sn::kTH - 1) / sn::kTH));
            if constexpr (C == 48) {
              if (shared_)
                sn::gate_cat_kernel<C, true>
                    <<<grid, sn::kThreads, sn::smem_bytes(C, C, 9, true), stream>>>(c3, cat);
              else
                sn::gate_cat_kernel<C><<<grid, sn::kThreads, sn::smem_bytes(C, C, 9), stream>>>(c3, cat);
            } else {
              sn::gate_cat_kernel<C><<<grid, sn::kThreads, sn::smem_bytes(C, C, 9), stream>>>(c3, cat);
            }
          }
          continue;
        }
      }
      block<M::kGate, false>(stream, c3, rows);
    }
    // The slices of SPAN's concatenation: output of conv_1, of the last block, of the first block, first Relu
    // of the last block (the order of conv_cat's weights). The output is written onto S0, in place: a 1×1
    // only reads its own pixels, and the blocks have finished reading S0 on these rows.
    if (!fused) run<C, C, 1, 4, S::kNhwc, M::kPlain, false>(stream, cat, front.next(0));
  }

  void run_second_direct(cudaStream_t stream, sn::Params p, Rows rows) const {
    if constexpr (C == 48 && A == sn::Acc::kF16) {
      if (compact_second_) {
        if (rows.from >= rows.to) return;
        p.y0 = rows.from;
        p.y1 = rows.to;
        const dim3 grid(grid_.x, static_cast<unsigned>((rows.to - rows.from + sn::kTH - 1) / sn::kTH));
        // Without the padding, three blocks reside per SM instead of two with the shared weights.
        constexpr int bytes = (sn::kTH + 2) * (sn::kTW + 2) * C * 2;
        sn::conv_kernel<C, C, 9, 1, S::kNhwc, M::kPlain, true, A, false, false, false, true, true>
            <<<grid, sn::kThreads, bytes, stream>>>(p);
        return;
      }
    }
    run<C, C, 9, 1, S::kNhwc, M::kPlain, true>(stream, p, rows);
  }

  // The rows rows of a convolution; nothing if they are empty.
  template <int Cin, int Cout, int Taps, int Sources, sn::Src From, sn::Mode Mode, bool Relu>
  void run(cudaStream_t stream, sn::Params p, Rows rows) const {
    if (rows.from >= rows.to) return;
    p.y0 = rows.from;
    p.y1 = rows.to;
    const int first = rolling_rows_ != 0 && p.mask != nullptr ? rows.from & ~(sn::kTH - 1) : rows.from;
    const dim3 grid(grid_.x, static_cast<unsigned>((rows.to - first + sn::kTH - 1) / sn::kTH));
    const auto smem = static_cast<std::size_t>(sn::smem_bytes(Cin, Cout, Taps, shared_));
    if constexpr (Cout == 64 && A == sn::Acc::kF16 && Mode != M::kPixel) {
      if (rolling_rows_ != 0 && (From == S::kNhwc || p.mask != nullptr)) {
        if constexpr (Mode == M::kGate) {
          if (gate_cache_) {
            sn::conv_kernel<Cin, Cout, Taps, Sources, From, Mode, Relu, A, false, true, true>
                <<<grid, sn::kThreads, smem, stream>>>(p);
            return;
          }
        }
        sn::conv_kernel<Cin, Cout, Taps, Sources, From, Mode, Relu, A, false, false, true>
            <<<grid, sn::kThreads, smem, stream>>>(p);
        return;
      }
    }
    if constexpr (Cin == 64 && Cout == 64 && A == sn::Acc::kF16 && Mode == sn::Mode::kGate) {
      if (gate_cache_) {
        sn::conv_kernel<Cin, Cout, Taps, Sources, From, Mode, Relu, A, false, true>
            <<<grid, sn::kThreads, smem, stream>>>(p);
        return;
      }
    }
    if (shared_)
      sn::conv_kernel<Cin, Cout, Taps, Sources, From, Mode, Relu, A, true>
          <<<grid, sn::kThreads, smem, stream>>>(p);
    else
      sn::conv_kernel<Cin, Cout, Taps, Sources, From, Mode, Relu, A><<<grid, sn::kThreads, smem, stream>>>(p);
  }

  // A square 3×3 of a block: direct, Winograd on both axes or Winograd on the rows.
  template <sn::Mode Mode, bool Relu>
  void block(cudaStream_t stream, sn::Params p, Rows rows) const {
    if constexpr (A == sn::Acc::kF16) {
      if (vertical_) {
        if (rows.from >= rows.to) return;
        p.y0 = rows.from;
        p.y1 = rows.to;
        const int first = rows.from & ~(sn::vertical::kHeight - 1);
        const dim3 grid(grid_.x, static_cast<unsigned>((rows.to - 1 - first) / sn::vertical::kHeight + 1));
        if constexpr (C == 64) {
          if (vertical_l1_input_ && region_ == nullptr) {
            sn::vertical::convolution<C, Mode == M::kGate, true, true>
                <<<grid, sn::vertical::kWorkers<C>, sn::vertical::kShared<C>, stream>>>(p);
            return;
          }
          if (unrolled_) {
            sn::vertical::convolution<C, Mode == M::kGate, true>
                <<<grid, sn::vertical::kWorkers<C>, sn::vertical::kShared<C>, stream>>>(p);
            return;
          }
        }
        if constexpr (C == 48 && Relu && Mode == M::kPlain) {
          if (direct_relu_) {
            sn::vertical::convolution<C, false, false, false, true>
                <<<grid, sn::vertical::kWorkers<C>, sn::vertical::kShared<C>, stream>>>(p);
            return;
          }
        }
        sn::vertical::convolution<C, Mode == M::kGate>
            <<<grid, sn::vertical::kWorkers<C>, sn::vertical::kShared<C>, stream>>>(p);
        return;
      }
    }
    if constexpr (C == sn::kWinoC && A == sn::Acc::kF16) {
      if (wino_) {
        if (rows.from >= rows.to) return;
        p.y0 = rows.from;
        p.y1 = rows.to;
        const int first = sn::wino_first_row(rows.from);
        const dim3 grid(grid_.x, static_cast<unsigned>((rows.to - first + sn::kTH - 1) / sn::kTH));
        sn::wino_kernel<Mode, Relu>
            <<<grid, sn::kThreads, static_cast<std::size_t>(sn::wino_smem_bytes()), stream>>>(p);
        return;
      }
    }
    run<C, C, 9, 1, S::kNhwc, Mode, Relu>(stream, p, rows);
  }

  static bool failed(std::string& error) {
    const cudaError_t result = cudaGetLastError();
    if (result == cudaSuccess) return false;
    error = std::string("lancement des noyaux FP16 natifs : ") + cudaGetErrorString(result);
    return true;
  }

  int fh_, fw_;
  dim3 grid_;
  int used_ = kBlocks;
  int rolling_rows_ = 0;  // bench: rows allocated for each of the five temporaries
  int band_ = 0;          // half-resolution rows per band (SpanFp8Weights::band), 0: the whole image
  bool shared_ = false;   // shared weights (SpanFp8Weights::shared_weights)
  bool layered_masks_ = false;
  bool unrolled_ = false;
  bool compact_second_ = false;     // C48 tile and FP16 bound per pair on a 60-SM Ada
  bool second_direct_ = false;      // trade-off checked on Performance Sharp1
  bool vertical_ = false;           // Winograd along the pairs of rows
  bool direct_relu_ = false;        // write the C48 ReLUs to global memory from the fragments
  bool wino_ = false;               // the blocks' 3×3 by Winograd (SpanFp8Weights::winograd)
  bool gate_cache_ = false;         // keep v as float2 between the 1×1 and the gate's product
  bool vertical_gate_cat_ = false;  // last gate and concatenation in the same tile
  bool vertical_l1_input_ = false;  // the neighbouring halos of the dense Ada path can stay in L1
  bool gate_cat_ = false;           // bench of the final gate followed by conv_cat
  bool bound_ = false;
  const std::uint32_t* region_ = nullptr;  // moving tiles: device masks, null outside a call
  const std::uint32_t* core_ = nullptr;
  Conv first_, cat_, pixel_;
  std::array<std::array<Conv, 3>, kBlocks> conv_;
  std::array<Conv, kBlocks> attention_;
  std::array<__half*, kTensors> t_{};
};

template <int C>
std::unique_ptr<SpanFp8Body> native_body(int height, int width, SpanNativeSums sums) {
  if (sums == SpanNativeSums::F32) return std::make_unique<NativeBody<C, sn::Acc::kF32>>(height, width);
  return std::make_unique<NativeBody<C, sn::Acc::kF16>>(height, width);
}

}  // namespace

std::unique_ptr<SpanFp8Body> make_span_fp8_body16(int height, int width, int channels, SpanNativeSums sums) {
  return channels == 48 ? native_body<48>(height, width, sums) : native_body<64>(height, width, sums);
}

}  // namespace kirari::gpu::cuda
