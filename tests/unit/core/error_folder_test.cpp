#include "core/error_folder.h"

#include <chrono>
#include <format>
#include <string>
#include <tuple>

#include <catch2/catch_test_macros.hpp>

using kirari::ErrorFolder;
using Clock = std::chrono::steady_clock;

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
