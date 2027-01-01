// GMFlow's transformer through the kernels that keep one block per SM
// (docs/cuda-kernels.md): the projections (nets/gmflow/project.cuh), the attention on whole regions
// (nets/gmflow/window_attention.cuh) and the MLP (nets/gmflow/dense.cuh), at one scale.
//
// The regions go by waves: q, k and v of a wave are computed, read by its attentions and written over by the
// next ones, so that they stay in the L2. A wave goes through both attentions of a block; then the MLP, on
// all the tokens, which are replaced where they are. A card whose L2 would ask for too many waves does them
// all at once.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/nets/gmflow/dense.cuh"
#include "gpu/nvidia/nets/gmflow/laid_out.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "gpu/nvidia/nets/gmflow/project.cuh"
#include "gpu/nvidia/nets/gmflow/window_attention.cuh"

namespace kirari::gpu::cuda {
namespace {

using namespace gmflow;

constexpr int kModel = onnx::kGmflowModel, kHidden = 1024;
constexpr float kLog2e = 1.4426950408889634F;

// --- Weights ---

// The logical channel of the output n of a product that a norm follows (nets/gmflow/block.cuh).
constexpr int channel(int n) {
  const int tile = n / 8, t = n % 8 / 2;
  return 32 * (tile / 4) + 8 * t + 2 * (tile % 4) + n % 2;
}

void put_norm(Words& out, const std::vector<float>& gamma, const std::vector<float>& beta) {
  for (int first = 0; first < kModel; first += 2)
    for (const std::vector<float>* values : {&gamma, &beta})
      for (int i = 0; i < 2; ++i) out.push_back(std::bit_cast<std::uint32_t>((*values)[at(first + i)]));
}

// The queries of a layer whose keys are the tokens themselves: [channel of a key][channel of a token].
std::vector<float> queries(const onnx::GmflowAttentionLayer& a) {
  std::vector<float> turned(at(kModel * kModel));  // the projection of the keys, transposed
  for (int to = 0; to < kModel; ++to)
    for (int from = 0; from < kModel; ++from)
      turned[at(from * kModel + to)] = a.qkv[at((kModel + to) * kModel + from)];
  return product(turned.data(), a.qkv.data(), kModel, kModel, kModel);
}
// The merge follows a sum of values: that of the merged values is the same.
std::vector<float> values(const onnx::GmflowAttentionLayer& a) {
  return product(a.merge.data(), a.qkv.data() + at(2 * kModel * kModel), kModel, kModel, kModel);
}

// What project() reads: each warp has 16 channels of the queries, in their order, and of both values, four
// consecutive ones for a lane, in the order that the norm after the attention needs.
Words projection(const onnx::GmflowAttentionLayer& self, const onnx::GmflowAttentionLayer& cross,
                 const std::array<float, kModel>& centre) {
  const std::array<std::vector<float>, 3> of{queries(self), values(self), values(cross)};
  Words out;
  for (int warp = 0; warp < kWarps; ++warp) {
    for (int tile = 0; tile < 6; ++tile)
      for (int k = 0; k < 8; k += 2)
        for (int lane = 0; lane < 32; ++lane)
          for (int half = 0; half < 4; ++half) {
            const int n = lane / 4, from = 16 * ((k + half / 2) ^ warp) + 8 * (half % 2) + 2 * (lane % 4);
            const int to = tile < 2 ? 16 * warp + 8 * tile + n
                                    : channel(16 * warp + 4 * (n / 2) + 2 * (tile % 2) + n % 2);
            const float* const row = of[at(tile / 2)].data() + at(to * kModel);
            out.push_back(halves(row[from], row[from + 1]));
          }
    for (int lane = 0; lane < 32; ++lane) {
      for (int half = 0; half < 2; ++half) {
        const int from = 16 * warp + 8 * half + 2 * (lane % 4);
        out.push_back(halves(centre[at(from)], centre[at(from + 1)]));
      }
      out.resize(out.size() + 2);
    }
  }
  return out;
}
// What the self-attention multiplies its results by, in the order that its norm has left them.
// On sm_80+ (async), packed directly as m16n8k32 INT8 B-fragments ([8 n16][4 k32][32 lanes] uint4) with a
// uniform per-matrix scale returned in `out_scale` (cancelled in `score` at zero runtime cost).
Words next_queries(const onnx::GmflowAttentionLayer& cross, bool async, float& out_scale) {
  const std::vector<float> of = queries(cross);
  Words out;
  out_scale = 1.F;
  if (!async) {
    for (int n = 0; n < kModel / 16; ++n)
      for (int k = 0; k < kModel / 16; ++k)
        put(out, n, k, [&](int to, int in) { return of[at(to * kModel + channel(in))]; });
    return out;
  }
  float peak = 0.F;
  for (float v : of) peak = std::max(peak, std::abs(v));
  out_scale = peak > 0.F ? (127.F / peak) : 1.F;
  const auto q8 = [&](float v) -> std::uint32_t {
    return static_cast<std::uint8_t>(std::clamp(static_cast<long>(std::lround(v * out_scale)), -127L, 127L));
  };
  const auto pack4 = [&](int to, int k0) -> std::uint32_t {
    const float* const row = of.data() + at(to * kModel);
    return q8(row[channel(k0 + 0)]) | (q8(row[channel(k0 + 1)]) << 8U) |
           (q8(row[channel(k0 + 8)]) << 16U) | (q8(row[channel(k0 + 9)]) << 24U);
  };
  out.reserve(at((kModel / 16) * (kModel / 32) * 32 * 4));
  for (int n16 = 0; n16 < kModel / 16; ++n16)
    for (int k32 = 0; k32 < kModel / 32; ++k32)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane / 4, t = lane % 4;
        const int to0 = n16 * 16 + g, to1 = to0 + 8, k0 = k32 * 32 + 2 * t;
        out.push_back(pack4(to0, k0));
        out.push_back(pack4(to0, k0 + 16));
        out.push_back(pack4(to1, k0));
        out.push_back(pack4(to1, k0 + 16));
      }
  return out;
}

// [4 times 32 channels][4 lanes][gamma, beta of eight channels]
Words half_norm(const onnx::GmflowAttentionLayer& a) {
  Words out;
  for (int first = 0; first < kModel; first += 8)
    for (const std::vector<float>* values : {&a.gamma, &a.beta})
      for (int i = first; i < first + 8; i += 2)
        out.push_back(halves((*values)[at(i)], (*values)[at(i + 1)]));
  return out;
}

// A stage of the MLP: 16 inputs by 64 outputs for a tick of W1, 16 by 128 for two ticks of W2.
void put_stage(Words& out, const Stage& s, const onnx::GmflowMlpLayer& from, bool async) {
  if (s.slice < 0 || s.slice == kHidden / kSlice) {
    out.resize(out.size() + kStageBytes / 4);  // no such slice
  } else if (!s.second) {
    for (int k = 4 * s.index; k < 4 * s.index + 4; ++k)
      for (int n = 0; n < kSlice / 16; ++n)
        put(out, n, k, [&](int to, int in) {
          return from.w1[at((s.slice * kSlice + to) * 2 * kModel + (async ? in : loaded_channel(in)))];
        });
  } else {
    for (int k = 2 * s.index; k < 2 * s.index + 2; ++k)
      for (int n = 0; n < kModel / 16; ++n)
        put(out, n, k,
            [&](int to, int in) { return from.w2[at(channel(to) * kHidden + s.slice * kSlice + in)]; });
  }
}

// Those of the attentions of a block.
struct Attention {
  DeviceBuffer projection, next_queries;
  std::array<DeviceBuffer, 2> norm;  // self, cross
  float next_scale = 1.F;
};
// Packed INT8 stages for sm_80+ DenseInt8Warp: 3 stages per slice (2 for W1, 1 for W2), 8 KB each.
// W1 uses per-output-channel scales (w1_scales[1024]); W2 uses a uniform matrix scale cancelled in epsilon.
void pack_dense_int8(Words& out, std::vector<float>& w1_scales, float& w2_scale,
                     const onnx::GmflowMlpLayer& from) {
  w1_scales.resize(at(kHidden));
  for (int to = 0; to < kHidden; ++to) {
    float peak = 0.F;
    for (int k = 0; k < 2 * kModel; ++k) peak = std::max(peak, std::abs(from.w1[at(to * 2 * kModel + k)]));
    w1_scales[at(to)] = peak > 0.F ? (peak / 127.F) : 1.F;
  }
  float peak2 = 0.F;
  for (float v : from.w2) peak2 = std::max(peak2, std::abs(v));
  w2_scale = peak2 > 0.F ? (peak2 / 127.F) : 1.F;
  const float inv2 = 1.F / w2_scale;
  const auto q8 = [](float v) -> std::uint32_t {
    return static_cast<std::uint8_t>(std::clamp(static_cast<long>(std::lround(v)), -127L, 127L));
  };
  out.clear();
  out.reserve(at((kHidden / kSlice) * kInt8Stages * (kStageBytes / 4)));
  for (int s = 0; s < kHidden / kSlice; ++s) {
    // Stage 0 (x: k=0..127) and Stage 1 (message: k=128..255)
    for (int half = 0; half < 2; ++half)
      for (int k32 = 0; k32 < 4; ++k32)
        for (int n16 = 0; n16 < kSlice / 16; ++n16)
          for (int lane = 0; lane < 32; ++lane) {
            const int g = lane / 4, t = lane % 4;
            const auto pack4 = [&](int to_local, int k0) -> std::uint32_t {
              const int to = s * kSlice + to_local;
              const float inv1 = 1.F / w1_scales[at(to)];
              const float* const row = from.w1.data() + at(to * 2 * kModel);
              // Tokens come from ldmatrix4 on linear INT8 rows: 4 consecutive channels per lane.
              return q8(row[k0 + 0] * inv1) | (q8(row[k0 + 1] * inv1) << 8U) |
                     (q8(row[k0 + 2] * inv1) << 16U) | (q8(row[k0 + 3] * inv1) << 24U);
            };
            const int k0 = half * kModel + k32 * 32 + 4 * t;
            const int to0 = n16 * 16 + g, to1 = to0 + 8;
            out.push_back(pack4(to0, k0));
            out.push_back(pack4(to0, k0 + 16));
            out.push_back(pack4(to1, k0));
            out.push_back(pack4(to1, k0 + 16));
          }
    // Stage 2 (W2: h 64 -> outputs 128)
    for (int k32 = 0; k32 < 2; ++k32)
      for (int n16 = 0; n16 < kModel / 16; ++n16)
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane / 4, t = lane % 4;
          const auto pack4 = [&](int to_phys, int k0) -> std::uint32_t {
            const float* const row = from.w2.data() + at(channel(to_phys) * kHidden + s * kSlice);
            return q8(row[k0 + 0] * inv2) | (q8(row[k0 + 1] * inv2) << 8U) |
                   (q8(row[k0 + 8] * inv2) << 16U) | (q8(row[k0 + 9] * inv2) << 24U);
          };
          const int k0 = k32 * 32 + 2 * t;
          const int to0 = n16 * 16 + g, to1 = to0 + 8;
          out.push_back(pack4(to0, k0));
          out.push_back(pack4(to0, k0 + 16));
          out.push_back(pack4(to1, k0));
          out.push_back(pack4(to1, k0 + 16));
        }
  }
}

struct Dense {
  DeviceBuffer weights, w1_scale, norm;
  float epsilon = 0.F;
};

// --- Launches ---

// Those of a launch, in the book.
struct Tables {
  int blocks = 0;
  std::array<std::size_t, 2> at{};  // of the blocks, of the jobs or the parts
};

struct WaveTables {
  int first = 0, tiles = 0;           // of an image
  std::array<Tables, 2> attention{};  // self, cross
};
struct Grid {
  std::size_t order = 0;
  std::vector<WaveTables> waves;
};

// The tiles that a wave may have, for its q, k and v to stay in the L2 with the tokens that its launches read
// and write, and with what the SMs leave one another: 3.5 times the 256 bytes of a token in five eighths of
// it. Beyond kMostWaves of them, only one: the launches would cost more than the memory.
constexpr int kMostWaves = 16;
std::int64_t wave_tiles(const Cut& cut, int images, const bands::Card& card) {
  const std::int64_t all = std::int64_t{cut.tiles()} * images;
  const std::int64_t most =
      (card.cache * 5 / 8 - card.sms * kLeftBytes) * 2 / (std::int64_t{7} * kTile * kModel * 2);
  return most * kMostWaves < all ? all : most;
}

// The end of a pass of the MLP (the norm) and its start (the tokens), in slices: measured on an L4.
constexpr Costs kDenseCosts{.finish = .5, .cut = .1, .least = 1};

class ResidentTransformer final : public GmflowTransformerNet {
 public:
  ResidentTransformer(int images, int tokens, std::size_t bytes, bool async)
      : GmflowTransformerNet(bytes, bytes), images_(images), tokens_(tokens), async_(async) {}

  bool build(const onnx::GmflowAttention& attention, const onnx::GmflowMlp& mlp, int splits, int height,
             int width, const bands::Card& card, std::string& error) {
    cudaError_t result = shared_memory();
    if (result == cudaSuccess) result = weights(attention, mlp);
    if (result == cudaSuccess) result = tables(card, splits, height, width);
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("GMFlow transformer: ") + cudaGetErrorString(result);
    return false;
  }

 private:
  // Beyond the 48 KB that a launch may ask for by default.
  cudaError_t shared_memory() const {
    const auto allow = [](auto* kernel, std::uint32_t bytes) {
      return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(bytes));
    };
    for (const cudaError_t e :
         {allow(project, kProjectBytes), allow(gmflow::attend<false>, attention_bytes(false, async_)),
          allow(gmflow::attend<true>, attention_bytes(true, async_)), allow(dense, dense_bytes(async_))})
      if (e != cudaSuccess) return e;
    return cudaSuccess;
  }

  cudaError_t weights(const onnx::GmflowAttention& attention, const onnx::GmflowMlp& mlp) {
    epsilon_ = attention.epsilon;
    const auto send = [](DeviceBuffer& to, const Words& words) {
      return to.upload(words.data(), words.size() * 4);
    };
    score_ = attention.scale * kLog2e;
    attention_ = std::vector<Attention>(attention.layers.size() / 2);
    for (std::size_t i = 0; i < attention_.size(); ++i) {
      const onnx::GmflowAttentionLayer &self = attention.layers[2 * i], &cross = attention.layers[2 * i + 1];
      Attention& to = attention_[i];
      for (const cudaError_t e : {send(to.projection, projection(self, cross, attention.centres[i])),
                                  send(to.next_queries, next_queries(cross, async_, to.next_scale)),
                                  send(to.norm[0], half_norm(self)), send(to.norm[1], half_norm(cross))})
        if (e != cudaSuccess) return e;
    }
    dense_ = std::vector<Dense>(mlp.layers.size());
    for (std::size_t i = 0; i < dense_.size(); ++i) {
      const onnx::GmflowMlpLayer& from = mlp.layers[i];
      Words stages, norm;
      float w2_scale = 1.F;
      if (async_) {
        std::vector<float> w1_scales;
        pack_dense_int8(stages, w1_scales, w2_scale, from);
        if (const auto e = dense_[i].w1_scale.upload(w1_scales.data(), w1_scales.size() * sizeof(float));
            e != cudaSuccess)
          return e;
        dense_[i].epsilon = from.epsilon / (w2_scale * w2_scale);
      } else {
        for (int place = 0; place < (kHidden / kSlice + 1) * kStages; ++place)
          put_stage(stages, stored_at(place), from, async_);
        dense_[i].epsilon = from.epsilon;
      }
      put_norm(norm, from.gamma, from.beta);
      if (const auto e = send(dense_[i].weights, stages); e != cudaSuccess) return e;
      if (const auto e = send(dense_[i].norm, norm); e != cudaSuccess) return e;
    }
    return cudaSuccess;
  }

  cudaError_t tables(const bands::Card& card, int splits, int height, int width) {
    Book book;
    int most = 0;
    for (const bool shifted : {false, true}) {
      const Cut c = cut(height, width, splits, shifted);
      Grid& grid = grids_[shifted ? 1 : 0];
      grid.order = book.add(c.order);
      for (const Wave& wave : waves(c, images_, wave_tiles(c, images_, card))) {
        const Region &from = c.regions[at(wave.first)], &to = c.regions[at(wave.last - 1)];
        WaveTables& w = grid.waves.emplace_back(
            WaveTables{.first = from.first, .tiles = to.first + to.tiles() - from.first});
        for (const bool cross : {false, true}) {
          const Launch l = launch(c, wave, images_, cross, card.sms);
          w.attention[cross ? 1 : 0] = {static_cast<int>(l.blocks.size()),
                                        {book.add(l.blocks), book.add(l.jobs)}};
        }
        most = std::max(most, w.tiles);
      }
    }
    const Shares s = share_tokens(images_, tokens_, kHidden / kSlice, kDenseCosts, card.sms);
    parts_ = {static_cast<int>(s.blocks.size()), {book.add(s.blocks), book.add(s.parts)}};
    sms_ = card.sms;

    if (const auto e = book.send(book_); e != cudaSuccess) return e;
    for (std::size_t i = 0; i < projected_.size(); ++i)
      if (const auto e = projected_[i].allocate(at(most * images_) * (i < 2 ? kPackedBytes : kTileBytes));
          e != cudaSuccess)
        return e;
    if (const auto e = left_.allocate(at(card.sms) * kLeftBytes); e != cudaSuccess) return e;
    if (const auto e = ready_.allocate(at(card.sms) * kWarps * sizeof(unsigned)); e != cudaSuccess) return e;
    return cudaMemset(ready_.as<void>(), 0, at(card.sms) * kWarps * sizeof(unsigned));
  }

  template <typename T>
  const T* table(std::size_t from) const {
    return reinterpret_cast<const T*>(book_.as<const std::byte>() + from);
  }
  Handover left() const { return {left_.as<uint4>(), ready_.as<unsigned>()}; }

  // The attentions of a block on a wave: x + the self-attention in out, which x may be, the cross-attention
  // in message.
  void attend(cudaStream_t stream, int block, const Grid& grid, const WaveTables& wave, const uint4* x,
              uint4* out, uint4* message) const {
    const Attention& a = attention_[at(block)];
    const int* const order = table<int>(grid.order) + wave.first * kTile;
    auto *const q = projected_[0].as<uint4>(), *const k = projected_[1].as<uint4>();
    project<<<std::min(sms_, wave.tiles * images_), kThreads, kProjectBytes, stream>>>(
        {.x = x,
         .q = q,
         .k = k,
         .v = {projected_[2].as<uint2>(), projected_[3].as<uint2>()},
         .weights = a.projection.as<const uint4>(),
         .order = order,
         .tiles = wave.tiles,
         .tokens = tokens_,
         .images = images_,
         .score = score_});
    const auto on = [&](int cross) {
      const Tables& t = wave.attention[at(cross)];
      return AttentionParams{.q = q,
                             .k = k,
                             .v = projected_[at(2 + cross)].as<const uint4>(),
                             .x = x,
                             .out = cross != 0 ? message : out,
                             .next = q,
                             .next_weights = a.next_queries.as<const uint4>(),
                             .score = (cross == 0 && async_) ? (score_ * 64.F / a.next_scale) : score_,
                             .order = order,
                             .blocks = table<Block>(t.at[0]),
                             .jobs = table<Job>(t.at[1]),
                             .norm = a.norm[at(cross)].as<const uint4>(),
                             .left = left(),
                             .tiles = wave.tiles,
                             .tokens = tokens_,
                             .epsilon = epsilon_,
                             .zero = 0};
    };
    gmflow::attend<true>
        <<<wave.attention[0].blocks, kThreads, attention_bytes(true, async_), stream>>>(on(0));
    // Its residual comes with the MLP.
    gmflow::attend<false>
        <<<wave.attention[1].blocks, kThreads, attention_bytes(false, async_), stream>>>(on(1));
  }

  // scratch: what the cross-attentions of a block leave.
  cudaError_t launch_blocks(cudaStream_t stream, const void* in, void* out, void* scratch) const override {
    const auto* current = static_cast<const uint4*>(in);
    auto *const x = static_cast<uint4*>(out), *const message = static_cast<uint4*>(scratch);
    for (int block = 0; block < onnx::kGmflowBlocks; ++block) {
      const Grid& grid = grids_[at(block % 2)];
      for (const WaveTables& wave : grid.waves) attend(stream, block, grid, wave, current, x, message);
      const Dense& d = dense_[at(block)];
      dense<<<parts_.blocks, kThreads, dense_bytes(async_), stream>>>({.x = x,
                                                                       .message = message,
                                                                       .blocks = table<Block>(parts_.at[0]),
                                                                       .parts = table<Part>(parts_.at[1]),
                                                                       .weights = d.weights.as<const uint4>(),
                                                                       .w1_scale = d.w1_scale.as<const float>(),
                                                                       .norm = d.norm.as<const uint4>(),
                                                                       .left = left(),
                                                                       .tokens = images_ * tokens_,
                                                                       .epsilon = d.epsilon,
                                                                       .zero = 0});
      current = x;
    }
    return cudaGetLastError();
  }

  int images_, tokens_, sms_ = 0;
  bool async_;                         // kAsync of the card
  float epsilon_ = 0.F, score_ = 0.F;  // log2(e) / √128, by which the products of q and k are multiplied
  std::vector<Attention> attention_;
  std::vector<Dense> dense_;
  std::array<Grid, 2> grids_;
  Tables parts_;
  DeviceBuffer book_, left_, ready_;
  // Of a wave: the queries, those of the cross-attention in the place of the others once these are read; the
  // keys; the values of the self- and of the cross-attention.
  std::array<DeviceBuffer, 4> projected_;
};

}  // namespace

std::unique_ptr<GmflowTransformerNet> make_resident_transformer(const onnx::GmflowAttention& attention,
                                                                const onnx::GmflowMlp& mlp, int scale,
                                                                int height, int width,
                                                                const bands::Card& card, std::string& error) {
  const int splits = attention.splits[at(scale)], images = scale == 0 ? 2 : 4, tokens = height * width;
  bool same = splits > 0 && height % splits == 0 && width % splits == 0 && mlp.hidden == kHidden;
  for (std::size_t i = 0; i < attention.layers.size(); ++i)
    same = same && attention.layers[i].shifted == (i / 2 % 2 == 1);
  if (!same) {
    error = "GMFlow transformer: tokens, windows, shifts or hidden layer";
    return nullptr;
  }
  int device = 0, major = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = "GMFlow transformer: the card does not say its generation";
    return nullptr;
  }
  auto net =
      std::make_unique<ResidentTransformer>(images, tokens, at(images) * at(tokens) * kModel * 2, major >= 8);
  if (!net->build(attention, mlp, splits, height, width, card, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
