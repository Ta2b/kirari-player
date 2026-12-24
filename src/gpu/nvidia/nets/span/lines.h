// The tensors of SPAN on an RTX 20 (nets/span/turing.cu): by lines of 128 bytes that are fragments of an mma.
// A line holds eight pixels, four apart, and eight channels: the lane l of a warp that loads one has the
// channels 2 (l % 4) and 2 (l % 4) + 1 of the pixel l / 4, which is how mma.m16n8k8 takes an operand and
// returns a sum. The products need no other arrangement, and a warp always reads and writes whole lines: the
// memory pipe of these cards takes two cycles for each line that a load touches (docs/cuda-kernels.md, "SPAN
// on an RTX 20").
//
// Thirty-two pixels of a row make a block: for each eight channels, the line of the pixels 0, 4, 8…, then
// that of 1, 5, 9…, and so on. An image has zeros around it, which a 3×3 reads instead of testing where it
// is: a row above, three below, and a block on the right, which is also on the left of the next row. C++20:
// read by nvcc too.
#pragma once

#include <cstdint>

namespace kirari::gpu::cuda::span_lines {

inline constexpr int kLine = 128;             // bytes
inline constexpr int kSpan = 32, kCells = 8;  // pixels of a block, and its cells of four
inline constexpr int kAbove = 4, kBelow = 3;  // rows around the image; the first one keeps addresses positive

constexpr int block_bytes(int channels) {
  return channels / 8 * 4 * kLine;
}

// An image of height × width pixels.
struct Layout {
  int height = 0, width = 0, channels = 0;

  constexpr int blocks() const { return (width + kSpan - 1) / kSpan; }  // of a row, without the zeros
  constexpr unsigned row() const {                                      // bytes, with them
    return static_cast<unsigned>((blocks() + 1) * block_bytes(channels));
  }
  constexpr int rows() const { return kAbove + height + kBelow; }
  constexpr std::int64_t bytes() const { return std::int64_t{rows()} * row(); }
  // The byte of a value, from the start of the tensor.
  constexpr std::int64_t at(int y, int x, int channel) const {
    const int line = channel / 8 * 4 + x % 4;
    return std::int64_t{y + kAbove} * row() + x / kSpan * block_bytes(channels) + line * kLine +
           x % kSpan / 4 * 16 + channel % 8 * 2;
  }
};

}  // namespace kirari::gpu::cuda::span_lines
