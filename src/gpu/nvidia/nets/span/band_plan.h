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

}  // namespace kirari::gpu::cuda::span_bands
