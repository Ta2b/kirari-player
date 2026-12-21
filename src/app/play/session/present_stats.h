// --stats: one line per presentation. The header and the line come from the same column table, so that they
// never disagree.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>

#include "app/play/player/latest_writer.h"
#include "app/play/session/session.h"

namespace kirari::app::play {

inline constexpr int kStatsColumns = 21;

// The column names, separated by tabs, ending with a line break.
std::string stats_header();
// A presentation's line, in the same order, ending with a line break.
std::string stats_line(const PresentRecord& record);

// The --stats lines written by the writing thread (LatestWriter), in batches of half a second at most, in
// order; the presentation thread only appends a line to a text. out and writer live longer than the sink; out
// is only written by writer.
class StatsSink {
 public:
  // out is shared with the posted writes: a writer abandoned past its flush limit still writes to a live
  // stream after the chain is gone.
  StatsSink(std::shared_ptr<std::ostream> out, LatestWriter& writer)
      : out_(std::move(out)), writer_(writer) {}
  ~StatsSink() { flush(); }
  StatsSink(const StatsSink&) = delete;
  StatsSink& operator=(const StatsSink&) = delete;

  void add(const PresentRecord& record, std::int64_t now_us);
  // The rest, posted at once.
  void flush();

 private:
  static constexpr std::int64_t kEveryUs = 500'000;
  static constexpr std::size_t kMaxBytes = 64U << 10U;
  std::shared_ptr<std::ostream> out_;
  LatestWriter& writer_;
  std::string pending_;
  std::uint64_t chunks_ = 0;
  std::int64_t posted_at_us_ = 0;
};

}  // namespace kirari::app::play
