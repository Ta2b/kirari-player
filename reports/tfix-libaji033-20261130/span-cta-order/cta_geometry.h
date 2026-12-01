#pragma once

#include <algorithm>

namespace span_cta {

inline constexpr int kWidth = 32, kHeight = 4;

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned reverse_axis(unsigned index, unsigned count) {
  return count - 1 - index;
}

struct Rows {
  int begin, end;
};

struct Grid {
  int x, y;
};

constexpr int aligned_first(int row) { return row & ~(kHeight - 1); }

constexpr Grid grid(int width, Rows rows) {
  return {(width + kWidth - 1) / kWidth,
          rows.begin < rows.end ? (rows.end - 1 - aligned_first(rows.begin)) / kHeight + 1 : 0};
}

// Sous-séquence C1 → C2 de NativeBody::wave (6a7fe, bloc b=0). Rayon 1, quantum 2.
template <class F> void for_each_wave(int height, int band, F&& callback) {
  const auto advance = [height](int from, int end) {
    return std::max(from, end >= height ? height : std::max(0, end - 1) / 2 * 2);
  };
  int a = 0, b = 0;
  for (int top = 0; top < height; top += band) {
    const int next_a = advance(a, std::min(top + band, height));
    const int next_b = advance(b, next_a);
    callback(Rows{a, next_a}, Rows{b, next_b});
    a = next_a;
    b = next_b;
  }
}

}  // namespace span_cta
