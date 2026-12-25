// Taken from the-database/mpv@5afefa76 video/filter/vf_animejanai.c:1705-1756 and 1795-1855 (rife_acc,
// rife_num, rife_den accumulator), :402-421 (flush) and :592-611 (factor reduction). Same instants;
// timestamps are computed in integers instead of doubles. Behavior pinned by
// tests/unit/core/cadence_test.cpp.
#include "core/cadence.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <string>
#include <utility>

namespace kirari::core {
namespace {

// left + (right - left)·acc/num, rounded to nearest, without overflow: the difference goes unsigned (right >
// left), then is divided before being multiplied.
std::int64_t between(std::int64_t left, std::int64_t right, std::int64_t acc, std::int64_t num) {
  const std::uint64_t delta = static_cast<std::uint64_t>(right) - static_cast<std::uint64_t>(left);
  const auto a = static_cast<std::uint64_t>(acc);
  const auto n = static_cast<std::uint64_t>(num);
  const std::uint64_t offset = (delta / n) * a + ((delta % n) * a + n / 2) / n;
  return static_cast<std::int64_t>(static_cast<std::uint64_t>(left) + offset);
}

}  // namespace

Ratio reduced(Ratio ratio) {
  const std::int64_t sign = ratio.den < 0 ? -1 : 1;
  const std::int64_t g = std::gcd(ratio.num, ratio.den);
  if (g == 0) return ratio;
  return {sign * ratio.num / g, sign * ratio.den / g};
}

std::expected<CadenceAccumulator, Refusal> CadenceAccumulator::create(Ratio factor) {
  const std::string where = std::format("factor {}/{}", factor.num, factor.den);
  if (!limits::kRatioTerm.contains(factor.num) || !limits::kRatioTerm.contains(factor.den)) {
    return refuse(RefusalCode::FieldOutOfRange, where + ": term outside [1, 100000]");
  }
  if (factor.num <= factor.den || factor.num > std::int64_t{kMaxInstantsPerPair} * factor.den) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("{}: outside 1 < num/den <= {}", where, kMaxInstantsPerPair));
  }
  const Ratio r = reduced(factor);
  return CadenceAccumulator(r.num, r.den);
}

std::expected<void, Refusal> CadenceAccumulator::retarget(Ratio factor) {
  auto made = create(factor);
  if (!made) return std::unexpected(std::move(made.error()));
  // Same factor (up to scale): nothing to do.
  if (made->num_ * den_ == made->den_ * num_) return {};
  // The grid counts in 1 / num of a period: at a reduced factor (5/1), the step would be a fifth of a period
  // and the phase rounded coarsely. The terms are scaled (same factor, finer grid) without leaving
  // kRatioTerm: an exact fraction (11011/3200 at 165 Hz) is already fine.
  constexpr std::int64_t kScale = 64;
  const std::int64_t scale = std::clamp<std::int64_t>(limits::kRatioTerm.hi / made->num_, 1, kScale);
  const std::int64_t new_num = made->num_ * scale;
  const std::int64_t new_den = made->den_ * scale;
  // Positions in source periods from the start of the next pair: the last emitted point is at (acc - den) /
  // num (<= 0), the next one a step of the new factor further, rounded to 1 / new_num.
  const double last = (static_cast<double>(acc_) - static_cast<double>(den_)) / static_cast<double>(num_);
  std::int64_t next = std::llround((last + static_cast<double>(new_den) / static_cast<double>(new_num)) *
                                   static_cast<double>(new_num));
  // Already due before the pair: right after its start (the gap stays between the old and the new step, never
  // a hole).
  if (next <= 0) next = 1;
  num_ = new_num;
  den_ = new_den;
  acc_ = std::min(next, new_den);
  return {};
}

CadenceStep CadenceAccumulator::origin(const SourceStamp& source, GridEvent event) {
  // The source is the grid origin: the next point falls at den/num in the next pair.
  acc_ = den_;
  left_ = source;
  started_ = true;
  CadenceStep step(event, {}, source.id);
  step.add({.t = {num_, num_}, .pts_us = source.pts_us});
  return step;
}

CadenceStep CadenceAccumulator::push(const SourceStamp& source) {
  if (source.epoch < epoch_) return CadenceStep(GridEvent::Stale, {}, source.id);
  if (source.epoch > epoch_) {
    // A frame from a newer epoch counts as a Flush, whatever the arrival order.
    epoch_ = source.epoch;
    left_.reset();
  }
  if (!left_) return origin(source, started_ ? GridEvent::NewEpoch : GridEvent::Start);
  if (!source.pts_us || !left_->pts_us) return origin(source, GridEvent::InvalidPts);
  const std::int64_t left_pts = *left_->pts_us;
  const std::int64_t right_pts = *source.pts_us;
  if (right_pts <= left_pts) return origin(source, GridEvent::PtsNotIncreasing);

  // The grid points due in the pair: acc, acc + den… while <= num. acc == num is the right source itself.
  CadenceStep step(GridEvent::Pair, left_->id, source.id);
  for (; acc_ <= num_; acc_ += den_) {
    step.add({.t = {acc_, num_}, .pts_us = between(left_pts, right_pts, acc_, num_)});
  }
  acc_ -= num_;  // realigns in the next pair
  left_ = source;
  return step;
}

void CadenceAccumulator::resync() {
  acc_ = den_;
}

std::expected<void, Refusal> CadenceAccumulator::flush(std::uint32_t epoch) {
  if (epoch < epoch_) {
    return refuse(RefusalCode::SequenceOrder, std::format("epoch {} older than {}", epoch, epoch_));
  }
  epoch_ = epoch;
  left_.reset();
  acc_ = den_;
  return {};
}

}  // namespace kirari::core
