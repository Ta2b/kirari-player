// The weight package of the integer SPAN: what the player draws from the ONNX (span_variants.cpp) and what
// the native kernels of the CUDA backend load (docs/cuda-kernels.md). Only the fp16 flag is still computed:
// an FP8 package (without it) is read, then the backend refuses it. A ".span8" file, little-endian:
//
//   40-byte header: "AJPSPAN8", version (u32 = 2; 1 is still read), blocks (u32, 2 to 8; 8 in
//   version 1), stored channels (u32 = 64), real channels of the model (u32: 48 or 64; 0 in version 1,
//   read as 64), payload size (u64), CRC-32 of the payload (u32), flags (u32: bit 0 = f16 accumulator
//   outside the blocks; bit 1 = blocks in FP16 without quantization, the native FP16 SPAN; bit 2 = its
//   sums in f32, Quality level, with bit 1 only; 0 in version 1, the other bits refused); payload: the
//   1 + 3·blocks E4M3 activation scales (f32, see below), then conv_1, the blocks, conv_cat and
//   to_pixel. A 48-channel model (b5f48) is stored as 64 channels filled with zeros: Relu(0) = 0 and
//   (t + x)·tanh(0) = 0, the added channels stay zero from end to end. Weights in FP16 (lossless for an
//   FP16 model, rounded for an FP32 one), stored [output][row][column][input]; biases in f32: the package
//   only carries values that the original model contains, up to that rounding.
//
// Scales: [0] output of conv_1; for block b (0 to 7): [1+3b] output of the first Relu, [2+3b] of the second,
// [3+3b] output of the block. They only served FP8; the FP16 package sets them to 1.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::gpu::span_fp8 {

inline constexpr std::size_t kHeaderBytes = 40;
inline constexpr std::uint32_t kVersion = 2;
inline constexpr int kBlocks = 8;  // at most; the b8f64 has 8, the b5f48 5
// At least: the first and last blocks each write their slice of the concatenation, and the kernels
// (nvidia/nets/span/native16.cu) refuse a single block.
inline constexpr int kMinBlocks = 2;
inline constexpr int kChannels = 64;
inline constexpr int kUnshuffled = 12;        // channels after the 2×2 unshuffle of the 3 planes
inline constexpr int kUnshuffledPadded = 16;  // conv_1 reads 16 channels, the last 4 zero
inline constexpr int kConcatChannels = 4 * kChannels;
inline constexpr int kPixelChannels = 48;            // 3 planes × 4 × 4, before DepthToSpace
inline constexpr int kScaleCount = 1 + 3 * kBlocks;  // at most: 1 + 3·blocks are used
inline constexpr std::size_t kMaxPackageBytes = std::size_t{64} << 20U;  // the real one weighs about 2 MB

// A convolution: FP16 weights (IEEE 754 half-precision bit pattern) and f32 biases.
struct Conv {
  std::vector<std::uint16_t> weights;
  std::vector<float> bias;
};

struct Block {
  std::array<Conv, 3> conv;  // c1, c2, c3 (3×3, 64 → 64)
  Conv attention;            // 1×1, 64 → 64
};

struct Package {
  std::array<float, kScaleCount> scales{};  // 1 + 3·blocks.size() are used, the others at 1
  Conv first;                               // conv_1: 3×3, 16 → 64 (4 zero channels)
  std::vector<Block> blocks{static_cast<std::size_t>(kBlocks)};  // kMinBlocks to kBlocks
  int real_channels = kChannels;                                 // 48 (b5f48, stored in 64 with zeros) or 64
  Conv concat;                                                   // conv_cat: 1×1, 256 → 64
  Conv pixel;                                                    // to_pixel: 3×3, 64 → 48
  // FP8 flag (conv_cat and to_pixel in f16), still read and written to keep the format.
  bool acc16 = false;
  // The blocks in FP16, without quantization (SpanFp8Weights::fp16): the native FP16 SPAN, drawn from the
  // ONNX without calibration or gate; the scales are then 1 and unused.
  bool fp16 = false;
  // With fp16 only: the native SPAN sums in f32 (SpanFp8Weights::sums), the Quality level; in f16 without it,
  // like TensorRT FP16 (docs/cuda-kernels.md).
  bool acc32 = false;
};

inline constexpr std::uint32_t kFlagAcc16 = 1U;
inline constexpr std::uint32_t kFlagFp16 = 2U;
inline constexpr std::uint32_t kFlagAcc32 = 4U;

// The unshuffle takes 2×2 blocks: even height and width, no other multiple. Ceilings: kMaxSide per side, and
// kMaxPixels in all.
inline constexpr int kMaxSide = 16384;
inline constexpr long long kMaxPixels = 7680LL * 4320LL;  // 8K UHD
// Why a size is not taken; empty if it is.
std::string size_refusal(int height, int width);

// CRC-32 (IEEE 802.3) of a sequence of bytes; the same polynomial as zlib.crc32 of the Python tool.
std::uint32_t crc32(std::span<const std::byte> bytes);

// Reads and checks a whole package: magic, version, sizes, CRC, finite values, strictly positive scales.
// Refusal FormatUnsupported (version, structure) or FileUnreadable (truncated, wrong CRC).
std::expected<Package, Refusal> parse(std::span<const std::byte> bytes);

// Bytes of a valid package (for the tests and the checking tool); the inverse of parse.
std::vector<std::byte> serialize(const Package& package);

// Scales used for this number of blocks.
constexpr std::size_t scale_count(std::size_t blocks) {
  return 1 + 3 * blocks;
}

}  // namespace kirari::gpu::span_fp8
