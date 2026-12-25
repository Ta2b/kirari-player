// The first Conv of a block of a fused engine in one launch with its input, on cooperative matrices
// (shaders/fused_entry_rows.glsl): what the glue of RIFE (nets/rife/glue.h) and the entries of TemporalFix
// (nets/tfix/entry.h) share.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"

namespace kirari::gpu::vk {

inline constexpr std::uint32_t kEntrySubgroup = 32;

// How the kernel is cut on a device.
struct EntryCut {
  std::uint32_t columns = 2;     // the strips of the output: 16 · columns wide, but for one
  std::uint32_t shares = 1;      // subgroups that share the channels of sixteen columns
  std::uint32_t groups = 32;     // that share the image: each makes one row more than its own
  bool weights_columns = false;  // the tiles of the weights stored in columns
  net::MatrixForm form = net::MatrixForm::Whole;
  std::uint32_t lanes() const { return columns * shares * kEntrySubgroup; }
};
// For a Conv from in_channels to out_channels, each rounded up to tiles of sixteen.
EntryCut entry_cut(const net::Target& target, int in_channels, int out_channels);
// The shared memory of a group.
std::uint32_t entry_shared_bytes(const EntryCut& cut, int in_channels);

// The weights in tiles of 16 × 16 halves, [input][output] or in columns, for each tap, tile of inputs, then
// tile of outputs, zeros up to whole tiles. places: where the kernel puts each channel of the input. Then
// sixteen rows of the biases, and the slope. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> entry_weights(const net::ConvHead& head,
                                                    std::span<const std::size_t> places, bool columns);

}  // namespace kirari::gpu::vk
