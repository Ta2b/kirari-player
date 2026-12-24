// What a launch may throw away (kernels/discard.cuh): results that nobody reads again. The L2 keeps what the
// launches write, but past about half of its size it sends the oldest back to the memory to have room for
// the next, whether they still serve or not (docs/engines.md, "What the L2 keeps"). Thrown away, they leave
// without this transfer. C++20: read by nvcc too.
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::gpu::cuda {

// Whole lines of the L2, in two runs: the rows of a ring may go past its end. What they hold is then
// undefined until something is written there.
struct Dead {
  static constexpr int kLine = 128;  // bytes

  struct Run {
    const char* at = nullptr;
    int lines = 0;
  };
  Run runs[2];
};

// The lines that are all in these bytes.
inline Dead::Run lines_in(const char* from, std::int64_t bytes) {
  const auto off = static_cast<int>(reinterpret_cast<std::uintptr_t>(from) % Dead::kLine);
  const int skipped = (Dead::kLine - off) % Dead::kLine;
  const std::int64_t left = bytes - skipped;
  if (left < Dead::kLine) return {};
  return {from + skipped, static_cast<int>(left / Dead::kLine)};
}

inline Dead dead_bytes(const void* from, std::int64_t bytes) {
  return {{lines_in(static_cast<const char*>(from), bytes), {}}};
}

// `count` rows, of `row` bytes, of a ring that has `rows`, from the place `first` on.
inline Dead dead_rows(const char* ring, std::int64_t row, int rows, int first, int count) {
  const int before = std::min(count, rows - first);
  return {{lines_in(ring + first * row, before * row), lines_in(ring, (count - before) * row)}};
}

}  // namespace kirari::gpu::cuda
