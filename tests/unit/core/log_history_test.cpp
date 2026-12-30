// The log's last lines in memory (log_history.h), read as the console reads them.
#include "core/log_history.h"

#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/logger.h>

#include "core/log_redact.h"

using kirari::LogHistory;
using kirari::LogLine;

TEST_CASE("Log history: a reader gets each line once, and the kept ones when it falls behind",
          "[log][history]") {
  LogHistory history;
  std::uint64_t at = 0;
  CHECK(history.read_from(at).empty());
  history.add({.text = "0"});
  history.add({.text = "1"});
  CHECK(history.read_from(at).size() == 2);
  CHECK(history.read_from(at).empty());

  for (std::size_t i = 2; i < LogHistory::kKept + 10; ++i) history.add({.text = std::to_string(i)});
  CHECK(history.received() == LogHistory::kKept + 10);
  const std::vector<LogLine> late = history.read_from(at);
  REQUIRE(late.size() == LogHistory::kKept);
  CHECK(late.front().text == "10");
  CHECK(late.back().text == std::to_string(LogHistory::kKept + 9));
  CHECK(at == history.received());
}

TEST_CASE("Log history: the sink keeps the channel and the level, and no folder behind the cleaning sink",
          "[log][history]") {
  LogHistory history;
  spdlog::logger media("media", kirari::redacting_sink(kirari::log_history_sink(history)));
  media.warn("unreadable: /srv/Anime Archive/Frieren - 05.mkv");
  std::uint64_t at = 0;
  const std::vector<LogLine> lines = history.read_from(at);
  REQUIRE(lines.size() == 1);
  CHECK(lines[0].module == "media");
  CHECK(lines[0].level == spdlog::level::warn);
  CHECK(lines[0].text == "unreadable: …/Frieren - 05.mkv");
  CHECK(lines[0].time.size() == 8);
}
