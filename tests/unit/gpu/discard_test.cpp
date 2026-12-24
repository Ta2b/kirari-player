// The lines a launch may throw away (gpu/nvidia/kernels/discard.h): the whole ones of the rows asked for, in
// one run or two, and never a line that what lies beside them shares.
#include "gpu/nvidia/kernels/discard.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

namespace kirari::gpu::cuda {
namespace {

constexpr std::int64_t kLine = Dead::kLine;

// The bytes of a place that the runs cover, as the warps of a launch go through them (kernels/discard.cuh);
// -1 in front if one is outside it or covered twice.
std::set<std::int64_t> covered(const Dead& dead, const char* place, std::int64_t size) {
  std::set<std::int64_t> bytes;
  for (const Dead::Run& run : dead.runs)
    for (int turn = 0; turn < run.rows << run.shift; ++turn)
      for (int lane = 0; lane < 32; ++lane) {
        const int row = turn >> run.shift, line = turn % (1 << run.shift) * 32 + lane;
        if (line >= run.lines) continue;
        const auto from = reinterpret_cast<std::uintptr_t>(run.at + std::int64_t{row} * run.pitch);
        const std::uintptr_t first = (from + kLine - 1) / kLine * kLine;
        for (std::int64_t i = 0; i < kLine; ++i) {
          const std::int64_t at =
              static_cast<std::int64_t>(first - reinterpret_cast<std::uintptr_t>(place)) + line * kLine + i;
          if (at < 0 || at >= size || !bytes.insert(at).second) bytes.insert(-1);
        }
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

// The pixels of an image without the zeros around it: all the whole lines of a row, or all but one if the
// rows do not start at the same place of a line.
TEST_CASE("Discard: the rows of an image, and nothing between them", "[gpu][discard]") {
  const int pixel = GENERATE(64, 128, 192, 256, 384), width = GENERATE(1, 2, 7, 30, 61);
  constexpr int kRows = 5;
  const int row = width * pixel, pitch = row + 2 * pixel;
  alignas(256) static char memory[(kRows + 1) * 64 * 384];
  const char* const image = memory + pixel;
  const std::set<std::int64_t> bytes =
      covered({{lines_in(image, row, kRows, pitch), {}}}, memory, sizeof(memory));
  INFO(width << " pixels of " << pixel << " bytes");
  CHECK(!bytes.contains(-1));
  std::array<std::int64_t, kRows> lines{};
  bool inside = true;
  for (const std::int64_t at : bytes) {
    const std::int64_t y = (at - pixel) / pitch, x = (at - pixel) % pitch;
    inside = inside && at >= pixel && y < kRows && x < row;
    if (inside && at % kLine == 0) ++lines[static_cast<std::size_t>(y)];
  }
  CHECK(inside);
  for (int y = 0; y < kRows; ++y) {
    const std::int64_t from = pixel + std::int64_t{y} * pitch, first = (from + kLine - 1) / kLine;
    const std::int64_t whole = std::max<std::int64_t>((from + row) / kLine - first, 0);
    CHECK(lines[static_cast<std::size_t>(y)] <= whole);
    CHECK(lines[static_cast<std::size_t>(y)] >= whole - (pitch % kLine == 0 ? 0 : 1));
  }
}

// The images of a pair of RIFE, twelve bytes per pixel, at the sizes timed on an L4.
TEST_CASE("L2: back and forth over what it does not hold", "[gpu][discard]") {
  constexpr std::int64_t kMega = 1 << 20;
  const auto gains = [](std::int64_t width, std::int64_t height, std::int64_t megabytes) {
    return gains_back_and_forth(2 * 12 * width * height, megabytes * kMega);
  };
  CHECK(gains(2560, 1440, 48));
  CHECK(gains(1920, 1088, 48));
  CHECK(gains(1760, 992, 48));
  CHECK_FALSE(gains(1920, 816, 48));
  CHECK_FALSE(gains(1600, 896, 48));
  CHECK_FALSE(gains(1280, 736, 48));
  CHECK_FALSE(gains(1920, 1088, 6));  // an RTX 30
}

TEST_CASE("Discard: nothing by default", "[gpu][discard]") {
  for (const Dead::Run& run : Dead{}.runs) CHECK(run.rows == 0);
}

}  // namespace kirari::gpu::cuda
