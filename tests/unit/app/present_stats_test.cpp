#include "app/play/session/present_stats.h"

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/links.h"

namespace kirari::app::play {

TEST_CASE("The --stats option: the header names each written column, in order", "[app][stats]") {
  const PresentRecord record{.seq = 7, .host_us = 1000, .why = "i", .display_gpu_us = 42, .input_us = 9};
  const std::string header = stats_header();
  const std::string line = stats_line(record);
  const auto tabs = [](const std::string& text) { return std::count(text.begin(), text.end(), '\t'); };
  CHECK(tabs(header) == kStatsColumns - 1);
  CHECK(tabs(line) == kStatsColumns - 1);
  CHECK(header.starts_with("seq\thost_us\t"));
  CHECK(header.ends_with(
      "display_gpu_us\tpresent_id\tfeedback_id\ttarget_us\tvisible_us\tvsync_k\tlevel\tinput_us\n"));
  CHECK(line.starts_with("7\t1000\t"));
  CHECK(line.ends_with("\t42\t0\t0\t0\t0\t-1\topen\t9\n"));
}

TEST_CASE("B32-04: --stats is written on the writer thread, all lines, in order", "[app][stats]") {
  const auto stream = std::make_shared<std::ostringstream>();
  std::ostringstream& out = *stream;
  {
    LatestWriter writer;
    {
      StatsSink sink(stream, writer);
      for (std::int64_t seq = 1; seq <= 2000; ++seq)
        sink.add(PresentRecord{.seq = seq, .host_us = seq}, seq * 1000);  // two seconds: four packets
      writer.flush();
      // The last packet still waits for the half second: the sink has not posted it.
      CHECK(std::count(out.view().begin(), out.view().end(), '\n') < 2000);
    }  // the sink posts the rest as it leaves
    writer.flush();
  }
  const std::string text = out.str();
  CHECK(std::count(text.begin(), text.end(), '\n') == 2000);
  std::istringstream lines(text);
  std::string line;
  std::int64_t expected = 1;
  bool ordered = true;
  while (std::getline(lines, line)) ordered = ordered && line.starts_with(std::to_string(expected++) + "\t");
  CHECK(ordered);
}

TEST_CASE("Slow presentations: the first 10 in the log, then one in 100", "[app][stats]") {
  CHECK_FALSE(slow_present_logged(0));
  CHECK(slow_present_logged(1));
  CHECK(slow_present_logged(10));
  CHECK_FALSE(slow_present_logged(11));
  CHECK_FALSE(slow_present_logged(99));
  CHECK(slow_present_logged(100));
  CHECK(slow_present_logged(300));
}

}  // namespace kirari::app::play
