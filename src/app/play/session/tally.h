// Histogramme cumulé de durées, pour les mesures d'une lecture entière (banc, bilan de fin) : Window
// (frame_stats.h) ne garde que ses 240 dernières valeurs, ce qui fait juger un banc de 10 s à 48 i/s sur ses
// 5 dernières secondes. Seaux fixes, sans allocation, à la manière de HdrHistogram : 0,1 ms jusqu'à 100 ms,
// puis 1 ms jusqu'à 2 s ; au-delà, le dernier seau. Un centile rend le milieu de son seau, borné par les
// extrêmes vus.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace kirari::app::play {

class Tally {
 public:
  void add(std::int64_t us);
  std::int64_t count() const { return count_; }
  std::int64_t percentile(int percent) const;  // 0 à 100
  std::int64_t median() const { return percentile(50); }
  double mean() const;
  double stddev() const;

 private:
  static constexpr std::int64_t kFineUs = 100;         // pas fin
  static constexpr std::int64_t kFineEndUs = 100'000;  // fin du pas fin
  static constexpr std::int64_t kCoarseUs = 1'000;     // pas large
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
