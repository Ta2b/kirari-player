// The band schedule of the native FP16 SPAN (nets/span/native16.cu), without CUDA: the front of a wave of
// layers. tests/unit/gpu/span_band_plan_test.cpp replays the waves on the host and checks that each row read
// comes from the expected layer.
//
// The buffers shared from one block to the next: T1 (c1 → c2), T2 (c2 → c3), and the input x of blocks 2 and
// after, alternating between X0 and X1 (written by c3 of the previous block, read by c1 and the gate of c3).
// Each row goes there from one block to the next: written by block b, read by its readers, then rewritten by
// block b + 1 three layers further on. S0, K1, the last block's T1 and its output stay: conv_cat and to_pixel
// read them.
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::gpu::cuda::span_bands {

// Half-resolution rows [from, to) of a layer.
struct Rows {
  int from = 0, to = 0;
};

// The front of a wave of layers (the bands): end, the end of the rows the previous layer has done; next(r)
// returns the rows the next one, of radius r, can do now, without waiting, and moves forward. A layer
// finishes r rows before the one it reads (its halo), except at the bottom of the frame, where everything is
// there. done: the end reached by each layer at the previous wave, from where it resumes.
struct Front {
  int fh = 0;
  int end = 0;
  int* done = nullptr;
  int layer = 0;
  Rows next(int radius, int quantum = 1) {
    const int available = std::max(0, end - radius);
    const int to = std::max(done[layer], end >= fh ? fh : available / quantum * quantum);
    const Rows rows{done[layer], to};
    done[layer++] = to;
    end = to;
    return rows;
  }
};

// The layer of convolution i (0: c1, 1: c2, 2: c3) of block b; conv_1 is layer 0.
constexpr int conv_layer(int block, int i) {
  return 1 + 3 * block + i;
}

// --- Rings (nets/span/resident.cu) ---

// The tensors of the resident Winograd. S, of the whole image: the first block, then conv_cat over it, which
// to_pixel reads. Rings: X, conv_1, then the output of each block over its input; T1 and T2, the two ReLUs of
// a block.
enum class Tensor : std::uint8_t { S, X, T1, T2 };
inline constexpr int kRings = 3;

// The input and the output of the convolution i of a block. The third one also reads the block's input.
struct Link {
  Tensor from, to;
};
constexpr Link link(int block, int i) {
  if (i == 0) return {block == 1 ? Tensor::S : Tensor::X, Tensor::T1};
  if (i == 1) return {Tensor::T1, Tensor::T2};
  return {Tensor::T2, block == 0 ? Tensor::S : Tensor::X};
}

// A wave: conv_1 on the rows [top, end), then each layer one row less far than the one it reads; to the
// bottom of the image, all of them, in the last wave. conv_cat goes with the last convolution.
struct Wave {
  int top = 0, end = 0, height = 0;
  bool last = false;
  constexpr Rows rows(int layer) const {
    const auto inside = [&](int y) { return std::clamp(y, 0, height); };
    return {inside(top - layer), last ? height : inside(end - layer)};
  }
};

// The rows of a ring: the wave, and what the layers still read of the wave before it. Row y of a tensor is at
// place y + shift of its ring, modulo its rows: from one block to the next, T1 and T2 move by two rows, not
// by the three of the layers, and the two rows each block keeps of them for the next wave stay side by side.
// X cannot: a block's output takes the place of its input.
constexpr int ring_rows(Tensor tensor, int band, int blocks) {
  return band + (tensor == Tensor::X ? 3 : 2) * std::max(blocks, 3);
}
constexpr int ring_shift(Tensor tensor, int block) {
  return tensor == Tensor::T1 || tensor == Tensor::T2 ? block : 0;
}

// The wave that starts at row top, a multiple of band; band is at least height for a single one. The last
// wave is shorter than the others: its layers go down to the bottom, and T1 and T2 must hold all the rows of
// the deepest block.
constexpr Wave wave(int top, int band, int height, int blocks) {
  return {.top = top,
          .end = top + band,
          .height = height,
          .last = band >= height || height - top + blocks + 1 <= band};
}
constexpr int waves(int band, int height, int blocks) {
  return band >= height ? 1 : (height + blocks + band) / band;
}

// What the launch of a convolution may throw away (kernels/discard.h): the rows of a tensor of a block that
// the launch before was the last to read. For the third convolution, the block's first ReLU, except the last
// one's, which waits for conv_cat; for the first one, the second ReLU of the block before.
struct Dropped {
  Tensor tensor = Tensor::S;
  int block = 0;
  Rows rows;
};
// The next wave reads the row above its first one again. Its first cells, on the grid of the wave, see up to
// kCell − 1 rows more: whatever these hold cancels out of the products, as long as they are finite numbers.
inline constexpr int kCell = 4;
constexpr Dropped dropped(const Wave& wave, int block, int i, int blocks) {
  const auto read = [&](Tensor tensor, int of, int reader) -> Dropped {
    const Rows by = wave.rows(conv_layer(of, reader));
    return {tensor, of, {std::max(by.from - 1, 0), by.to >= wave.height ? wave.height : by.to - kCell}};
  };
  if (i == 2 && block + 1 < blocks) return read(Tensor::T1, block, 1);
  if (i == 0 && block > 0) return read(Tensor::T2, block - 1, 2);
  return {};
}

// The card and the image a wave is cut for: bytes of a row of a ring, tiles of a row of tiles.
struct Stage {
  std::int64_t cache = 0;  // L2, bytes
  int sms = 1;
  std::int64_t row = 0;
  int height = 0, columns = 1, blocks = 1;
};

// Whether the L2 holds the tensors of such waves. S counts for a wave: written, then read by the second block
// and by conv_cat.
constexpr bool in_cache(const Stage& on, int band) {
  std::int64_t rows = std::min(band, on.height);
  for (const Tensor i : {Tensor::X, Tensor::T1, Tensor::T2})
    rows += std::min(ring_rows(i, band, on.blocks), on.height);
  return rows * on.row <= on.cache;
}

// The rows of a wave by default, a multiple of the four of a tile: among the waves that the L2 holds, those
// that take the least time. A launch takes as long as the SM that has the most tiles, plus the time of
// kLaunchTiles tiles to bring the weights; it must work longer than it prepares. For the same time, the
// shortest, which leaves more of the L2. 0, a single wave, if the image fits, or if no wave does (the L2 of
// the RTX 30 holds a few rows): the memory then carries every layer either way.
inline constexpr double kLaunchTiles = 2.6;
constexpr int ring_band(const Stage& on) {
  const auto tiles = [&](Rows rows) {
    return static_cast<double>((on.columns * ((rows.to - rows.from + 3) / 4) + on.sms - 1) / on.sms);
  };
  if (in_cache(on, on.height)) return 0;
  int best = 0;
  double least = 0.;
  for (int band = std::max(8, (on.blocks + 5) / 4 * 4); band < on.height && in_cache(on, band); band += 4) {
    if (tiles({.from = 0, .to = band}) < kLaunchTiles) continue;
    double total = 0.;
    for (int i = 0; i < waves(band, on.height, on.blocks); ++i)
      total += kLaunchTiles + tiles(wave(i * band, band, on.height, on.blocks).rows(3 * on.blocks / 2));
    if (best == 0 || total < least) best = band, least = total;
  }
  return best;
}

}  // namespace kirari::gpu::cuda::span_bands
