// What a launch may throw away (kernels/discard.cuh): results that nobody reads again. The L2 keeps what the
// launches write, but past about half of its size it sends the oldest back to the memory to have room for
// the next, whether they still serve or not (docs/cuda-kernels.md, "What the L2 keeps"). Thrown away, they
// leave without this transfer. With the rules on what it still holds. C++20: read by nvcc too.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>

namespace kirari::gpu::cuda {

// Whole lines of the L2, in two runs. What they hold is then undefined until something is written there.
struct Dead {
  static constexpr int kLine = 128;  // bytes

  // Those that some rows hold, each from its first whole one: what lies between the rows stays.
  struct Run {
    const char* at = nullptr;
    int lines = 0;  // of a row
    int rows = 0, pitch = 0;
    int shift = 0;  // a warp takes 32 lines at a time: 2^shift times for a row, the last ones for nothing
  };
  Run runs[2];

  bool any() const { return runs[0].rows > 0 || runs[1].rows > 0; }
};

// Whether the L2 still has what launches wrote, `written` bytes since, for the one that would throw it away.
// The few megabytes of an RTX 30 have sent most of it to the memory by then.
constexpr bool still_held(std::int64_t written, std::int64_t cache) {
  return written <= cache;
}

// Whether launches that all read the same `read` bytes gain from going over them back and forth, each from
// where the one before ended: not where the L2 holds nearly all of them, nor where its few megabytes keep
// nothing from a launch to the next (docs/cuda-kernels.md, "RIFE's assembly").
constexpr bool gains_back_and_forth(std::int64_t read, std::int64_t cache) {
  constexpr std::int64_t kFew = 16 << 20;
  return cache >= kFew && 5 * read > 4 * cache;
}

// The lines that are all in one of `rows` rows of `bytes`, `pitch` bytes from one to the next.
inline Dead::Run lines_in(const char* from, std::int64_t bytes, int rows = 1, int pitch = 0) {
  constexpr std::int64_t kLine = Dead::kLine;
  // Rows that do not all start at the same place of a line: as many for each as the worst has.
  const std::int64_t before =
      pitch % kLine == 0
          ? (kLine - static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(from) % kLine)) % kLine
          : kLine - 1;
  const std::int64_t lines = (bytes - before) / kLine;
  if (lines <= 0) return {};
  const auto turns = static_cast<std::uint64_t>(lines + 31) / 32;
  return {.at = from,
          .lines = static_cast<int>(lines),
          .rows = rows,
          .pitch = pitch,
          .shift = std::bit_width(turns - 1)};
}

inline Dead dead_bytes(const void* from, std::int64_t bytes) {
  return {{lines_in(static_cast<const char*>(from), bytes), {}}};
}

// `count` rows, of `row` bytes, of a ring that has `rows`, from the place `first` on: they may go past its
// end.
inline Dead dead_rows(const char* ring, std::int64_t row, int rows, int first, int count) {
  const int before = std::min(count, rows - first);
  return {{lines_in(ring + first * row, before * row), lines_in(ring, (count - before) * row)}};
}

}  // namespace kirari::gpu::cuda
