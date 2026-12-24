// The lines a launch may throw away (gpu/nvidia/kernels/discard.h): the whole ones of the rows asked for, in
// one run or two, and never a line that a row beside them shares.
#include "gpu/nvidia/kernels/discard.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

namespace kirari::gpu::cuda {
namespace {

constexpr std::int64_t kLine = Dead::kLine;

// The bytes of a ring that the runs cover; -1 in front if one is outside it or covered twice.
std::set<std::int64_t> covered(const Dead& dead, const char* ring, std::int64_t size) {
  std::set<std::int64_t> bytes;
  for (const Dead::Run& run : dead.runs)
    for (std::int64_t i = 0; i < run.lines * kLine; ++i) {
      const std::int64_t at = run.at - ring + i;
      if (at < 0 || at >= size || !bytes.insert(at).second) bytes.insert(-1);
    }
  return bytes;
}

}  // namespace

TEST_CASE("Discard: every whole line of the rows, and nothing else", "[gpu][discard]") {
  const std::int64_t row = GENERATE(128, 256, 96, 480, 4992, 100);
  const int offset = GENERATE(0, 32, 127);
  constexpr int kRows = 11;
  alignas(256) static char memory[256 + kRows * 4992 + 256];
  const char* const ring = memory + offset;
  for (int first = 0; first < kRows; ++first)
    for (int count = 0; count + (first > 0 ? 1 : 0) <= kRows; ++count) {
      const std::set<std::int64_t> bytes =
          covered(dead_rows(ring, row, kRows, first, count), ring, kRows * row);
      // A line goes if all its bytes belong to these rows, on one side of the ring's end.
      std::set<std::int64_t> expected;
      const auto wanted = [&](std::int64_t at) {
        return at >= 0 && at < kRows * row && (at / row - first + kRows) % kRows < count;
      };
      for (std::int64_t line = -offset; line < kRows * row; line += kLine) {
        bool whole = true;
        for (std::int64_t i = 0; i < kLine; ++i) whole = whole && wanted(line + i);
        for (std::int64_t i = 0; whole && i < kLine; ++i) expected.insert(line + i);
      }
      INFO("rows of " << row << " bytes at " << offset << ", " << count << " from " << first);
      CHECK((bytes == expected));  // the sets are too long to print
    }
}

TEST_CASE("Discard: nothing by default", "[gpu][discard]") {
  for (const Dead::Run& run : Dead{}.runs) CHECK(run.lines == 0);
}

}  // namespace kirari::gpu::cuda
