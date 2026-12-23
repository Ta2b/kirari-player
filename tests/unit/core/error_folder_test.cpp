#include "core/error_folder.h"

#include <chrono>
#include <format>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using kirari::ErrorFolder;
using Clock = std::chrono::steady_clock;

namespace {
void add(std::vector<std::string>& to, const std::vector<std::string>& lines) {
  to.insert(to.end(), lines.begin(), lines.end());
}
}  // namespace

// A damaged stream changes a number at each image; that is not a new line each time.
TEST_CASE("ErrorFolder: lines that differ only by their numbers are a single line", "[core][log]") {
  ErrorFolder folder;
  const auto start = Clock::now();
  CHECK(folder.push("Invalid NAL unit size (123 > 45)", start).size() == 1);
  for (int i = 0; i < 100; ++i)
    CHECK(folder
              .push(std::format("Invalid NAL unit size ({} > {})", 100 + i, 40 + i),
                    start + std::chrono::milliseconds(i))
              .empty());
  const auto next = folder.push("Error splitting the input into NAL units.", start + std::chrono::seconds(2));
  REQUIRE(next.size() == 2);
  CHECK(next[0].find("100 more times") != std::string::npos);
}

TEST_CASE("ErrorFolder: at most five new lines per second, the rest is counted", "[core][log]") {
  ErrorFolder folder;
  const auto start = Clock::now();
  int written = 0;
  for (int i = 0; i < 40; ++i)
    written += static_cast<int>(folder
                                    .push(std::format("error {}", static_cast<char>('a' + i % 26)) +
                                              std::string(static_cast<std::size_t>(i), 'x'),
                                          start + std::chrono::milliseconds(10 * i))
                                    .size());
  CHECK(written == ErrorFolder::kMaxLinesPerSecond);
  const auto after = folder.push("other", start + std::chrono::seconds(3));
  REQUIRE(after.size() == 2);
  CHECK(after[0].find("omitted") != std::string::npos);
}

// Playback ends on a fault that comes back at each image: no different line will bring its count.
TEST_CASE("ErrorFolder: the last counts come out when nothing follows", "[core][log]") {
  ErrorFolder folder("app: ");
  const auto start = Clock::now();
  CHECK(folder.take_counts().empty());
  CHECK(folder.push("frame 1: refused", start).size() == 1);
  CHECK(folder.take_counts().empty());  // said once, nothing to count
  for (int i = 2; i <= 240; ++i)
    CHECK(
        folder.push(std::format("frame {}: refused", i), start + std::chrono::milliseconds(40 * i)).empty());
  const auto counts = folder.take_counts();
  REQUIRE(counts.size() == 1);
  CHECK(counts[0].starts_with("app: frame #: refused"));
  CHECK(counts[0].contains("239 more times"));
  CHECK(folder.take_counts().empty());
  // The lines silenced by the ceiling too.
  for (int i = 0; i < 8; ++i)
    std::ignore =
        folder.push(std::string(static_cast<std::size_t>(i) + 1, 'x'), start + std::chrono::seconds(20));
  const auto omitted = folder.take_counts();
  REQUIRE(omitted.size() == 1);
  CHECK(omitted[0].contains("3 error lines omitted"));
}

// A code point or an address: its letters are digits too.
TEST_CASE("ErrorFolder: a hexadecimal number is a number", "[core][log]") {
  ErrorFolder folder;
  const auto start = Clock::now();
  CHECK(folder.push("no font has glyph 0x12000", start).size() == 1);
  CHECK(folder.push("no font has glyph 0xE0A1", start).empty());
  CHECK(folder.push("no font has glyph 0XfAcE", start).empty());
  const auto counts = folder.take_counts();
  REQUIRE(counts.size() == 1);
  CHECK(counts[0] == "no font has glyph # (2 more times)");
  CHECK(folder.push("no font has glyph 0xE0A1 for box", start).size() == 1);
}

// A damaged episode gives several faults per image, one after the other: none is like the line before it.
TEST_CASE("ErrorFolder: faults that take turns are each written once", "[core][log]") {
  ErrorFolder folder("ffmpeg: ");
  const auto start = Clock::now();
  std::vector<std::string> out;
  for (int i = 0; i < 240; ++i) {
    const auto now = start + std::chrono::milliseconds(41 * i);
    for (const std::string& line :
         {std::format("[h264] Reference {} >= 2", i), std::format("[h264] error while decoding MB {} 19", i)})
      add(out, folder.push(line, now));
  }
  REQUIRE(out.size() == 2);
  const auto counts = folder.take_counts();
  REQUIRE(counts.size() == 2);
  CHECK(counts[0] == "ffmpeg: [h#] Reference # >= # (239 more times)");
  CHECK(counts[1] == "ffmpeg: [h#] error while decoding MB # # (239 more times)");
}

// Nobody asks FFmpeg's faults for their counts at the end: a fault that never stops says so on the way.
TEST_CASE("ErrorFolder: a fault that goes on is counted every half minute", "[core][log]") {
  ErrorFolder folder;
  const auto start = Clock::now();
  std::vector<std::string> out;
  for (int second = 0; second <= 90; ++second)
    add(out, folder.push("frame 1: refused", start + std::chrono::seconds(second)));
  REQUIRE(out.size() == 4);
  CHECK(out[1].contains("30 more times"));
  CHECK(out[3].contains("30 more times"));
}

// A fault silenced by the ceiling is not forgotten for good: it is written once there is room.
TEST_CASE("ErrorFolder: a line silenced by the ceiling comes out later", "[core][log]") {
  ErrorFolder folder;
  const auto start = Clock::now();
  for (int i = 0; i < 6; ++i)
    std::ignore = folder.push(std::string(static_cast<std::size_t>(i) + 1, 'x'), start);
  const auto later = folder.push("xxxxxx", start + std::chrono::seconds(2));
  REQUIRE(later.size() == 2);
  CHECK(later[0].contains("1 error lines omitted"));
  CHECK(later[1] == "xxxxxx");
}
