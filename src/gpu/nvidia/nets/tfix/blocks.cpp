#include "gpu/nvidia/nets/tfix/blocks.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <string_view>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/tfix/bands.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {
namespace {

constexpr int kSupports = kernels::kTfixSupports;
constexpr auto kAsideBytes = static_cast<std::int64_t>(kReadAround);

std::int64_t bytes_of(int supports, int height, int width, int channels) {
  const auto halves = std::int64_t{supports} * height * width * channels;
  return static_cast<std::int64_t>(2U * kernels::tfix_align(static_cast<std::size_t>(halves)));
}

}  // namespace

std::expected<Blocks, Refusal> Blocks::create(std::span<const RifeNativePiece> pieces, int height, int width,
                                              const Card& card, cudaStream_t stream) {
  constexpr std::size_t kAround = 3;  // the first two layers and the last one
  const auto broken = [](const RifeNativeConv& a, const RifeNativeConv& b) { return a.cout != b.cin; };
  if (pieces.size() != kernels::kTfixLevels || std::ranges::any_of(pieces, [&](const RifeNativePiece& p) {
        return p.size() <= kAround || std::ranges::adjacent_find(p, broken) != p.end();
      }))
    return refuse(RefusalCode::FormatUnsupported, "CUDA TemporalFix: three blocks expected");
  Blocks all;
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const RifeNativePiece& piece = pieces[static_cast<std::size_t>(b)];
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width),
                            y = kernels::tfix_block_y(b, height, width);
    const int half_height = (x.height + 1) / 2, half_width = (x.width + 1) / 2;
    const std::span<const RifeNativeConv> middle = std::span(piece).subspan(2, piece.size() - kAround);
    const bool separable = Separable::takes(middle.front());
    const auto first_bytes = [&](int supports) {
      return bytes_of(supports, half_height, half_width, piece[0].cout);
    };
    const auto layer_bytes = [&](int supports) {
      return separable ? bytes_of(supports, y.height, y.width, piece[1].cout) : 0;
    };
    Block& block = all.blocks_.emplace_back();
    block.supports = separable ? supports_at_once(std::int64_t{y.height} * y.width,
                                                  first_bytes(1) + 2 * layer_bytes(1), card.sms, card.cache)
                               : kSupports;
    block.first_bytes = first_bytes(block.supports);
    block.layer_bytes = layer_bytes(block.supports);
    block.throws = still_held(block.first_bytes + 2 * block.layer_bytes, card.cache);
    cudaError_t error = cudaSuccess;
    const auto refused = [&](std::string_view part) {
      return not_made(error, std::format("TemporalFix, block {}, {}", b, part));
    };
    block.first = Assembly::create(b, piece[0], stream, error);
    if (!block.first) return refused("first convolution");
    block.second = Down::create(piece[1], half_height, half_width, block.supports, stream, error);
    if (!block.second) return refused("second convolution");
    if (separable) {
      for (const RifeNativeConv& layer : middle) {
        block.separable.push_back(Separable::create(layer, y.height, y.width, block.supports, stream, error));
        if (!block.separable.back()) return refused("separable layer");
      }
    } else {
      block.dense = residual::Chain::create(middle, y.height, y.width, block.supports, stream, error);
      if (!block.dense) return refused("residual layers");
    }
    const auto order =
        std::span(BlockFlow::kOrder)
            .first(b + 1 < kernels::kTfixLevels ? BlockFlow::kOrder.size() : BlockFlow::kOrder.size() / 2);
    block.last = Plain::create(piece.back(), order, y.height, y.width, block.supports, stream, error);
    if (!block.last) return refused("last convolution");
    // A launch may read a little before and after its input.
    all.workspace_ = std::max(all.workspace_, 2 * block.layer_bytes + block.first_bytes + 2 * kAsideBytes);
  }
  return all;
}

// The separable layers read and write two places in turn. They are at the beginning of the workspace: what is
// left there at the end of the window's last block is written over by what comes next, and not sent back to
// the memory. For the rest, a launch throws away what the ones before leave.
cudaError_t Blocks::Block::run(cudaStream_t stream, const Places& places, const BlockFlow& own,
                               void* workspace) const {
  std::byte *in = static_cast<std::byte*>(workspace) + kAsideBytes, *out = in + layer_bytes;
  std::byte* const reduced = out + layer_bytes;  // by the first convolution
  const auto over = [this](const std::byte* place, std::int64_t bytes) {
    return throws ? dead_bytes(place, bytes) : Dead{};
  };
  if (dense != nullptr) {
    cudaError_t error = first->run(stream, places, 0, kSupports, reduced, {});
    if (error == cudaSuccess) error = second->run(stream, reduced, dense->input(), dense->gaps(), {});
    if (error == cudaSuccess) error = dense->run(stream, over(reduced, first_bytes));
    return error == cudaSuccess ? last->run(stream, dense->output(), dense->gaps(), own.table, {}) : error;
  }
  cudaError_t error = cudaSuccess;
  Dead dead;
  for (int k = 0; k < kSupports && error == cudaSuccess; k += supports) {
    error = first->run(stream, places, k, supports, reduced, dead);
    if (error == cudaSuccess) error = second->run(stream, reduced, in, {}, {});
    dead = over(reduced, first_bytes);
    for (const std::unique_ptr<Separable>& layer : separable) {
      if (error == cudaSuccess) error = layer->run(stream, in, out, dead);
      dead = {};
      std::swap(in, out);
    }
    if (error == cudaSuccess)
      error = last->run(stream, in, {}, own.table + k * own.next_table(), over(out, layer_bytes));
    dead = over(in, layer_bytes);
  }
  return error;
}

std::expected<void, Refusal> Blocks::run(cudaStream_t stream, int block, const Places& places,
                                         void* workspace) const {
  const auto at = static_cast<std::size_t>(block);
  return cuda_check(blocks_[at].run(stream, places, places.flows[at], workspace), "CUDA TemporalFix: block");
}

}  // namespace kirari::gpu::cuda::tfix
