// The tokens of GMFlow's scales cut by tiles of 32 (kernels/spec/gmflow_windows.h), as the transformers on
// matrix units read them (transformer_matrix.h, transformer_columns.h): the tables of each scale, gathered
// with their other constants.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/compute/buffer.h"
#include "onnx/gmflow_attention.h"

namespace kirari::gpu::vk::gmflow {

// Tokens of a pass of the dense network: a scale's zones hold whole passes.
inline constexpr std::uint32_t kPassRows = 128;

// The blocks whose windows are shifted.
using Shifted = std::array<bool, onnx::kGmflowBlocks>;

// The tokens of a scale cut by plain or by shifted windows.
struct TiledWindows {
  std::uint32_t tiles = 0;         // of an image
  BufferView order;                // by place: the token of the image, negative in the padding
  BufferView padding;              // the places of the padding, all images
  std::uint32_t padded = 0;        // how many
  std::array<BufferView, 2> jobs;  // of the self-attention, of the cross-attention
  std::uint32_t count = 0;         // of jobs, for each
  // By row: where the token goes for the block that comes next, plain or shifted, or in the image.
  std::array<BufferView, 3> moves;
};

struct TiledScale {
  std::uint32_t images = 0;
  std::size_t rows = 0;  // of a zone of tokens: whole passes, whatever the windows
  BufferView entry;      // the place of each token of an image in the first block
  std::uint32_t stride = 0;
  std::array<TiledWindows, 2> windows;

  const TiledWindows& of(const Shifted& shifted, std::size_t block) const {
    return windows[shifted[block] ? 1 : 0];
  }
  // Where the tokens of a block go: the windows of the next one, or the image after the last one.
  const BufferView& moves(const Shifted& shifted, std::size_t block) const;
};
using TiledScales = std::array<TiledScale, std::tuple_size_v<GmflowScales>>;

// queries: tiles of a job of an attention, whose keys are counted by tiles or by tokens. to must stay where
// it is until all.place.
void add_tables(Gathered& all, TiledScales& to, const GmflowScales& sizes, const Shifted& shifted,
                int queries, KeysBy keys);

}  // namespace kirari::gpu::vk::gmflow
