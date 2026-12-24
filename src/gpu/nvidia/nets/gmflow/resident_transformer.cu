// GMFlow's transformer through the kernels that keep one block per SM, from the RTX 30 on (docs/engines.md):
// the projections (nets/gmflow/project.cuh), the attention on whole regions
// (nets/gmflow/window_attention.cuh) and the MLP (nets/gmflow/dense.cuh), at one scale.
//
// The regions go by waves: q, k and v of a wave are computed, read by its attention and written over by the
// next ones, so that they stay in the L2. A wave goes through both attentions of a block; then the MLP, on
// all the tokens. A card whose L2 would ask for too many waves does them all at once.
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/nets/gmflow/dense.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "gpu/nvidia/nets/gmflow/project.cuh"
#include "gpu/nvidia/nets/gmflow/window_attention.cuh"

namespace kirari::gpu::cuda {
namespace {

using namespace gmflow;

constexpr int kModel = onnx::kGmflowModel, kHidden = 1024;
constexpr float kLog2e = 1.4426950408889634F;
using Words = std::vector<std::uint32_t>;

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// --- Weights ---

// The logical channel of the output n of a product that a norm follows (nets/gmflow/block.cuh).
constexpr int channel(int n) {
  const int tile = n / 8, t = n % 8 / 2;
  return 32 * (tile / 4) + 8 * t + 2 * (tile % 4) + n % 2;
}

std::uint32_t halves(float low, float high) {
  const auto bits = [](float v) { return std::uint32_t{__half_as_ushort(__float2half_rn(v))}; };
  return bits(low) | bits(high) << 16U;
}

// The four words of each lane for the outputs 16n to 16n + 15 and the inputs 16k to 16k + 15 of a product:
// b0 and b1 of the first n8 tile, then of the second. weight(output, input).
template <typename Weight>
void put(Words& out, int n, int k, const Weight& weight) {
  for (int lane = 0; lane < 32; ++lane)
    for (const int tile : {0, 8})
      for (const int half : {0, 8}) {
        const int to = 16 * n + tile + lane / 4, from = 16 * k + half + 2 * (lane % 4);
        out.push_back(halves(weight(to, from), weight(to, from + 1)));
      }
}

void put_norm(Words& out, const std::vector<float>& gamma, const std::vector<float>& beta) {
  for (int first = 0; first < kModel; first += 2)
    for (const std::vector<float>* values : {&gamma, &beta})
      for (int i = 0; i < 2; ++i) out.push_back(std::bit_cast<std::uint32_t>((*values)[at(first + i)]));
}

// v · mergeᵀ: the merge follows a sum of values, that of the merged values is the same.
std::vector<float> merged(const onnx::GmflowAttentionLayer& a) {
  std::vector<double> sums(at(kModel * kModel), 0.);
  for (int to = 0; to < kModel; ++to)
    for (int i = 0; i < kModel; ++i) {
      const auto by = static_cast<double>(a.merge[at(to * kModel + i)]);
      for (int from = 0; from < kModel; ++from)
        sums[at(to * kModel + from)] +=
            by * static_cast<double>(a.qkv[at(((2 * kModel) + i) * kModel + from)]);
    }
  std::vector<float> out(sums.size());
  std::ranges::transform(sums, out.begin(), [](double v) { return static_cast<float>(v); });
  return out;
}

// Each warp has 16 channels of q, of k and of v, four consecutive ones for a lane. Those of v are in the
// order that the norm after the attention needs.
Words projection(const onnx::GmflowAttentionLayer& a) {
  const std::vector<float> values = merged(a);
  Words out;
  for (int warp = 0; warp < kWarps; ++warp)
    for (int tile = 0; tile < 6; ++tile)
      for (int k = 0; k < 8; k += 2)
        for (int lane = 0; lane < 32; ++lane)
          for (int half = 0; half < 4; ++half) {
            const int n = lane / 4, from = 16 * k + 8 * half + 2 * (lane % 4), part = tile / 2;
            const int to = 16 * warp + 4 * (n / 2) + 2 * (tile % 2) + n % 2;
            const float* const row = part == 2 ? values.data() + at(channel(to) * kModel)
                                               : a.qkv.data() + at((part * kModel + to) * kModel);
            out.push_back(halves(row[from], row[from + 1]));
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
void put_stage(Words& out, const Stage& s, const onnx::GmflowMlpLayer& from) {
  if (s.slice < 0 || s.slice == kHidden / kSlice) {
    out.resize(out.size() + kStageBytes / 4);  // no such slice
  } else if (!s.second) {
    for (int k = 4 * s.index; k < 4 * s.index + 4; ++k)
      for (int n = 0; n < kSlice / 16; ++n)
        put(out, n, k,
            [&](int to, int in) { return from.w1[at((s.slice * kSlice + to) * 2 * kModel + in)]; });
  } else {
    for (int k = 2 * s.index; k < 2 * s.index + 2; ++k)
      for (int n = 0; n < kModel / 16; ++n)
        put(out, n, k,
            [&](int to, int in) { return from.w2[at(channel(to) * kHidden + s.slice * kSlice + in)]; });
  }
}

struct Attention {
  DeviceBuffer projection, norm;
};
struct Dense {
  DeviceBuffer weights, norm;
  float epsilon = 0.F;
};

// --- Launches ---

// The tables of a launch, placed in one buffer.
struct Tables {
  int blocks = 0;
  std::array<std::size_t, 2> at{};  // of the blocks, of the jobs or the parts
};
class Book {
 public:
  template <typename T>
  std::size_t add(const std::vector<T>& values) {
    const std::size_t from = bytes_.size();
    const auto* const data = reinterpret_cast<const std::byte*>(values.data());
    bytes_.insert(bytes_.end(), data, data + values.size() * sizeof(T));
    bytes_.resize((bytes_.size() + 15) / 16 * 16);
    return from;
  }
  cudaError_t send(DeviceBuffer& to) const { return to.upload(bytes_.data(), bytes_.size()); }

 private:
  std::vector<std::byte> bytes_;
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
// and write, and with what the SMs leave one another: 3.5 times the 256 bytes of a token in four fifths of
// it. Beyond kMostWaves of them, only one: the launches would cost more than the memory.
constexpr int kMostWaves = 12;
std::int64_t wave_tiles(const Cut& cut, int images, const bands::Card& card) {
  const std::int64_t all = std::int64_t{cut.tiles()} * images;
  const std::int64_t most =
      (card.cache * 4 / 5 - card.sms * kLeftBytes) * 2 / (std::int64_t{7} * kTile * kModel * 2);
  return most * kMostWaves < all ? all : most;
}

// The end of a pass of the MLP (the norm) and its start (the tokens), in slices: measured on an L4.
constexpr Costs kDenseCosts{.finish = .5, .cut = .1, .least = 1};

class ResidentTransformer final : public GmflowTransformerNet {
 public:
  ResidentTransformer(int images, int tokens, std::size_t bytes)
      : GmflowTransformerNet(bytes), images_(images), tokens_(tokens) {}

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
  static cudaError_t shared_memory() {
    const auto allow = [](auto* kernel, std::uint32_t bytes) {
      return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(bytes));
    };
    for (const cudaError_t e :
         {allow(project<false>, kProjectBytes<false>), allow(project<true>, kProjectBytes<true>),
          allow(gmflow::attend<false>, kAttentionBytes), allow(gmflow::attend<true>, kAttentionBytes),
          allow(dense, kDenseBytes)})
      if (e != cudaSuccess) return e;
    return cudaSuccess;
  }

  cudaError_t weights(const onnx::GmflowAttention& attention, const onnx::GmflowMlp& mlp) {
    epsilon_ = attention.epsilon;
    const auto send = [](DeviceBuffer& to, const Words& words) {
      return to.upload(words.data(), words.size() * 4);
    };
    score_ = attention.scale * kLog2e;
    attention_ = std::vector<Attention>(attention.layers.size());
    for (std::size_t i = 0; i < attention_.size(); ++i) {
      const onnx::GmflowAttentionLayer& from = attention.layers[i];
      if (const auto e = send(attention_[i].projection, projection(from)); e != cudaSuccess) return e;
      if (const auto e = send(attention_[i].norm, half_norm(from)); e != cudaSuccess) return e;
    }
    dense_ = std::vector<Dense>(mlp.layers.size());
    for (std::size_t i = 0; i < dense_.size(); ++i) {
      const onnx::GmflowMlpLayer& from = mlp.layers[i];
      Words stages, norm;
      for (int place = 0; place < (kHidden / kSlice + 1) * kStages; ++place)
        put_stage(stages, stored_at(place), from);
      put_norm(norm, from.gamma, from.beta);
      if (const auto e = send(dense_[i].weights, stages); e != cudaSuccess) return e;
      if (const auto e = send(dense_[i].norm, norm); e != cudaSuccess) return e;
      dense_[i].epsilon = from.epsilon;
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
    const Shares s = share(std::vector<int>(at((images_ * tokens_ + kGroup - 1) / kGroup), kHidden / kSlice),
                           kDenseCosts, card.sms);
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

  // The attention of a layer on a wave: q from queries, k and v from keys.
  void attend(cudaStream_t stream, int layer, const Grid& grid, const WaveTables& wave, const uint4* queries,
              const uint4* keys, uint4* out) const {
    const Attention& a = attention_[at(layer)];
    const bool cross = layer % 2 == 1;
    const int* const order = table<int>(grid.order) + wave.first * kTile;
    const ProjectParams to{.queries = queries,
                           .keys = keys,
                           .q = projected_[0].as<uint4>(),
                           .k = projected_[1].as<uint4>(),
                           .v = projected_[2].as<uint2>(),
                           .weights = a.projection.as<const uint4>(),
                           .order = order,
                           .tiles = wave.tiles,
                           .tokens = tokens_,
                           .images = images_,
                           .score = score_};
    const int blocks = std::min(sms_, wave.tiles * images_);
    if (cross)
      project<true><<<blocks, kThreads, kProjectBytes<true>, stream>>>(to);
    else
      project<false><<<blocks, kThreads, kProjectBytes<false>, stream>>>(to);
    const Tables& t = wave.attention[cross ? 1 : 0];
    const AttentionParams on{.q = projected_[0].as<const uint4>(),
                             .k = projected_[1].as<const uint4>(),
                             .v = projected_[2].as<const uint4>(),
                             .x = queries,
                             .out = out,
                             .order = order,
                             .blocks = table<Block>(t.at[0]),
                             .jobs = table<Job>(t.at[1]),
                             .norm = a.norm.as<const uint4>(),
                             .left = left(),
                             .tiles = wave.tiles,
                             .tokens = tokens_,
                             .epsilon = epsilon_,
                             .zero = 0};
    if (cross)  // its residual comes with the MLP
      gmflow::attend<false><<<t.blocks, kThreads, kAttentionBytes, stream>>>(on);
    else
      gmflow::attend<true><<<t.blocks, kThreads, kAttentionBytes, stream>>>(on);
  }

  cudaError_t launch_blocks(cudaStream_t stream, const void* in, void* out, void* self,
                            void* message) const override {
    const auto* current = static_cast<const uint4*>(in);
    auto *const x = static_cast<uint4*>(self), *const m = static_cast<uint4*>(message);
    for (int block = 0; block < onnx::kGmflowBlocks; ++block) {
      const Grid& grid = grids_[at(block % 2)];
      for (const WaveTables& wave : grid.waves) {
        attend(stream, 2 * block, grid, wave, current, current, x);
        attend(stream, 2 * block + 1, grid, wave, x, current, m);
      }
      const Dense& d = dense_[at(block)];
      dense<<<parts_.blocks, kThreads, kDenseBytes, stream>>>({.x = x,
                                                               .message = m,
                                                               .out = static_cast<uint4*>(out),
                                                               .blocks = table<Block>(parts_.at[0]),
                                                               .parts = table<Part>(parts_.at[1]),
                                                               .weights = d.weights.as<const uint4>(),
                                                               .norm = d.norm.as<const uint4>(),
                                                               .left = left(),
                                                               .tokens = images_ * tokens_,
                                                               .epsilon = d.epsilon});
      current = static_cast<const uint4*>(out);
    }
    return cudaGetLastError();
  }

  int images_, tokens_, sms_ = 0;
  float epsilon_ = 0.F, score_ = 0.F;  // log2(e) / √128, by which the products of q and k are multiplied
  std::vector<Attention> attention_;
  std::vector<Dense> dense_;
  std::array<Grid, 2> grids_;
  Tables parts_;
  DeviceBuffer book_, left_, ready_;
  std::array<DeviceBuffer, 3> projected_;  // q, k and v of a wave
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
  auto net = std::make_unique<ResidentTransformer>(images, tokens, at(images) * at(tokens) * kModel * 2);
  if (!net->build(attention, mlp, splits, height, width, card, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
