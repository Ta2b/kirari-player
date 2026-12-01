"""Surcouche d'essai : corps identique à la production hors durée de vie de A."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
start = src.index("template <int C, bool Gate, bool Flat, bool Cat, bool L1Input = false, bool DirectRelu = false>\n__device__")
end = src.index("\ntemplate <int C>\n__global__", start)
body = src[start:end]
head = body.index("    std::uint32_t a[2][4][4];")
tail = body.index("      const auto* weights =", head)
body = body[:head] + '''    // Deux rangées vivantes seulement. Même 8 LDSM et mêmes V0,V1,V2,V3.
    static_assert(!Prepared);
    std::uint32_t a[2][2][4];
    const auto load = [&](int slot, int row) {
#pragma unroll
      for (int f = 0; f < 2; ++f)
        ldmatrix4(a[f][slot], base + static_cast<std::uint32_t>(
            ((row * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2));
    };
#pragma unroll
    for (int point = 0; point < kPoints; ++point) {
      if (point == 0) { load(0, 0); load(1, 2); }
      else if (point == 1) load(0, 1);
      else if (point == 3) load(1, 3);
      constexpr int kStart[4]{0, 0, 1, 0}, kEnd[4]{1, 1, 0, 1};
      std::uint32_t v[2][4];
#pragma unroll
      for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int n = 0; n < 4; ++n)
          v[f][n] = transform_word(a[f][kStart[point]][n], a[f][kEnd[point]][n], point == 1);
''' + body[tail:]
body = body.replace("convolution_tile", "convolution_rows_tile").replace("void __launch_bounds__(kWorkers<C>, 3) convolution(", "void __launch_bounds__(kWorkers<C>, 3) convolution_rows(")
assert body.count("convolution_rows_tile") == 2 and body.count("convolution_rows(") == 1
Path(sys.argv[2]).write_text('''#pragma once
#include "gpu/cuda/backend/span_native_wino_vertical.cuh"
namespace kirari::gpu::cuda::span_native::vertical {
''' + body + '\n}\n')
