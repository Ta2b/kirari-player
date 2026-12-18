// Cumulative histogram of durations, for the measurements of a whole playback (bench, final summary): Window
// (frame_stats.h) only keeps its last 240 values, which makes a 10 s bench at 48 fps be judged on its last 5
// seconds. Fixed buckets, without allocation, in the manner of HdrHistogram: 0.1 ms up to 100 ms, then 1 ms
// up to 2 s; beyond, the last bucket. A percentile returns the middle of its bucket, bounded by the extremes
// seen.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace kirari::app::play {

class Tally {
 public:
  void add(std::int64_t us);
  std::int64_t count() const { return count_; }
  std::int64_t percentile(int percent) const;  // 0 to 100
  std::int64_t median() const { return percentile(50); }
  double mean() const;
  double stddev() const;

 private:
  static constexpr std::int64_t kFineUs = 100;         // fine step
  static constexpr std::int64_t kFineEndUs = 100'000;  // end of the fine step
  static constexpr std::int64_t kCoarseUs = 1'000;     // coarse step
  static constexpr std::int64_t kEndUs = 2'000'000;
  static constexpr std::size_t kFine = kFineEndUs / kFineUs;
  static constexpr std::size_t kBuckets = kFine + (kEndUs - kFineEndUs) / kCoarseUs + 1;
  static std::size_t bucket(std::int64_t us);
  static std::int64_t middle(std::size_t index);

  std::array<std::int64_t, kBuckets> counts_{};
  std::int64_t count_ = 0;
  std::int64_t min_ = 0;
  std::int64_t max_ = 0;
  double sum_ = 0.0;
  double squares_ = 0.0;
};

}  // namespace kirari::app::play
