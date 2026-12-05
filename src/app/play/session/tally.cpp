// Histogramme cumulé de durées ; le contrat est dans tally.h.
#include "app/play/session/tally.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

std::size_t Tally::bucket(std::int64_t us) {
  if (us < kFineEndUs) return static_cast<std::size_t>(std::max<std::int64_t>(us, 0) / kFineUs);
  if (us >= kEndUs) return kBuckets - 1;
  return kFine + static_cast<std::size_t>((us - kFineEndUs) / kCoarseUs);
}

std::int64_t Tally::middle(std::size_t index) {
  if (index < kFine) return static_cast<std::int64_t>(index) * kFineUs + kFineUs / 2;
  return kFineEndUs + static_cast<std::int64_t>(index - kFine) * kCoarseUs + kCoarseUs / 2;
}

void Tally::add(std::int64_t us) {
  ++counts_[bucket(us)];
  min_ = count_ == 0 ? us : std::min(min_, us);
  max_ = count_ == 0 ? us : std::max(max_, us);
  ++count_;
  const auto value = static_cast<double>(us);
  sum_ += value;
  squares_ += value * value;
}

std::int64_t Tally::percentile(int percent) const {
  if (count_ == 0) return 0;
  // Même rang que Window::percentile : la valeur de rang (n − 1)·p/100 dans l'ordre croissant.
  const std::int64_t rank = (count_ - 1) * std::clamp(percent, 0, 100) / 100;
  if (rank == 0) return min_;
  if (rank == count_ - 1) return max_;
  std::int64_t seen = 0;
  for (std::size_t i = 0; i < kBuckets; ++i) {
    seen += counts_[i];
    if (seen > rank)
      return i == kBuckets - 1 ? max_ : std::clamp(middle(i), min_, max_);  // au-delà : le pire
  }
  return max_;
}

double Tally::mean() const {
  return count_ == 0 ? 0.0 : sum_ / static_cast<double>(count_);
}

double Tally::stddev() const {
  if (count_ < 2) return 0.0;
  const auto n = static_cast<double>(count_);
  const double mean = sum_ / n;
  return std::sqrt(std::max(0.0, (squares_ - n * mean * mean) / (n - 1.0)));
}

}  // namespace kirari::app::play
