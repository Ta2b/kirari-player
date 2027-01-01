// What the matrix kernels of GMFlow's transformer read (kernels/glsl/gmflow_*_matrix.comp and
// gmflow_*_columns.comp), packed on the host: the weights by tiles of 16 × 16 float16, for the first ones
// each in the order of the lanes (device/matrix_lanes.h), and the tables of a cut of the tokens
// (kernels/spec/gmflow_windows.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "kernels/spec/gmflow_windows.h"
#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"
#include "onnx/gmflow_propagation_plan.h"

namespace kirari::gpu::vk::gmflow {

// The hidden layer that the dense network's kernel is written for.
inline constexpr int kTiledHidden = 1024;

// The two matrices of an attention (Folded), [8 outputs][8 inputs] tiles each.
Halves attention_tiles(const onnx::GmflowAttentionLayer& layer, float scale);
// For eight channels after eight: 64 times gamma, then beta.
Halves attention_norm(const onnx::GmflowAttentionLayer& layer);

// The dense network's two matrices in the order of their products: the hidden layer goes by slices of 32
// units, and W2 takes a slice while W1 makes the next one. Its hidden layer has kTiledHidden units.
Halves mlp_tiles(const onnx::GmflowMlpLayer& layer);

// The queries of the propagation at an eighth: their matrix, [8 outputs][8 inputs] tiles, then their bias.
Halves global_tiles(const onnx::GmflowPropagation& projections);

// The same for gmflow_*_columns.comp, by blocks of 16 × 16 float16, sixteen outputs one after the other, each
// with its sixteen inputs: those of an attention, then gamma and beta; the dense network's by slices of
// sixteen units, 16 blocks of W1 then 8 of W2, then gamma and beta; those of the propagation, then their
// bias.
Halves attention_blocks(const onnx::GmflowAttentionLayer& layer, float scale);
Halves mlp_blocks(const onnx::GmflowMlpLayer& layer);
Halves mlp_byte_blocks(const onnx::GmflowMlpLayer& layer);
Halves global_blocks(const onnx::GmflowPropagation& projections);

// The groups' work in an attention, the longest regions first: the first tile of queries, how many (queries
// at most), the first tile of keys, how many tiles or tokens. In a cross-attention the keys are those of the
// other half of the images.
enum class KeysBy : std::uint8_t { Tiles, Tokens };
std::vector<std::uint32_t> attention_tile_jobs(const kernels::gmflow::Cut& cut, int images, int queries,
                                               bool cross, KeysBy keys = KeysBy::Tiles);

// For each token of an image, its place in a cut.
std::vector<std::uint32_t> places_of(const kernels::gmflow::Cut& cut);

// For each row of the images cut by `from`, `rows` in all: where its token goes, `to` having `stride` places
// by image; kNowhere in the padding and past the last image.
inline constexpr std::uint32_t kNowhere = ~std::uint32_t{0};
std::vector<std::uint32_t> moves(const kernels::gmflow::Cut& from, std::span<const std::uint32_t> to,
                                 std::size_t stride, int images, std::size_t rows);

}  // namespace kirari::gpu::vk::gmflow
