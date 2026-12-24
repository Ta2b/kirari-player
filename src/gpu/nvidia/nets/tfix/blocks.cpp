#include "gpu/nvidia/nets/tfix/blocks.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <string_view>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {
namespace {

constexpr int kSupports = kernels::kTfixSupports;

std::int64_t bytes_of(int height, int width, int channels) {
  const auto halves = std::int64_t{kSupports} * height * width * channels;
  return static_cast<std::int64_t>(2U * kernels::tfix_align(static_cast<std::size_t>(halves)));
}

}  // namespace

std::expected<Blocks, Refusal> Blocks::create(std::span<const RifeNativePiece> pieces, int height, int width,
                                              cudaStream_t stream) {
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
    Block& block = all.blocks_.emplace_back();
    cudaError_t error = cudaSuccess;
    const auto refused = [&](std::string_view part) {
      return not_made(error, std::format("TemporalFix, block {}, {}", b, part));
    };
    block.first = Assembly::create(b, piece[0], stream, error);
    if (!block.first) return refused("first convolution");
    block.second = Down::create(piece[1], half_height, half_width, kSupports, stream, error);
    if (!block.second) return refused("second convolution");
    block.first_bytes = bytes_of(half_height, half_width, piece[0].cout);
    const std::span<const RifeNativeConv> middle = std::span(piece).subspan(2, piece.size() - kAround);
    if (Separable::takes(middle.front())) {
      block.layer_bytes = bytes_of(y.height, y.width, piece[1].cout);
      for (const RifeNativeConv& layer : middle) {
        block.separable.push_back(Separable::create(layer, y.height, y.width, kSupports, stream, error));
        if (!block.separable.back()) return refused("separable layer");
      }
    } else {
      block.dense = residual::Chain::create(middle, y.height, y.width, kSupports, stream, error);
      if (!block.dense) return refused("residual layers");
    }
    const auto order =
        std::span(BlockFlow::kOrder)
            .first(b + 1 < kernels::kTfixLevels ? BlockFlow::kOrder.size() : BlockFlow::kOrder.size() / 2);
    block.last = Plain::create(piece.back(), order, y.height, y.width, kSupports, stream, error);
    if (!block.last) return refused("last convolution");
    // Two places that the separable layers write in turn. The one after may read a little further.
    all.workspace_ = std::max(
        all.workspace_, block.first_bytes + 2 * block.layer_bytes + static_cast<std::int64_t>(kReadAround));
  }
  return all;
}

cudaError_t Blocks::Block::run(cudaStream_t stream, const Places& places, void* table,
                               void* workspace) const {
  std::byte *const area = static_cast<std::byte*>(workspace), *here = area + first_bytes,
                   *other = here + layer_bytes;
  cudaError_t error = first->run(stream, places, 0, kSupports, area);
  if (dense != nullptr) {
    if (error == cudaSuccess) error = second->run(stream, area, dense->input(), dense->gaps());
    if (error == cudaSuccess) error = dense->run(stream);
    return error == cudaSuccess ? last->run(stream, dense->output(), dense->gaps(), table) : error;
  }
  if (error == cudaSuccess) error = second->run(stream, area, here, {});
  for (const std::unique_ptr<Separable>& layer : separable) {
    if (error == cudaSuccess) error = layer->run(stream, here, other);
    std::swap(here, other);
  }
  return error == cudaSuccess ? last->run(stream, here, {}, table) : error;
}

std::expected<void, Refusal> Blocks::run(cudaStream_t stream, int block, const Places& places,
                                         void* workspace) const {
  const auto at = static_cast<std::size_t>(block);
  return cuda_check(blocks_[at].run(stream, places, places.flows[at].table, workspace),
                    "CUDA TemporalFix: block");
}

}  // namespace kirari::gpu::cuda::tfix
