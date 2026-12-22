// Fast mode (free_rate.h, docs/interpolation.md): service time, back-pressure, displayed rate.
#include "core/free_rate.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace kirari::core {
namespace {

// An estimate that follows a new measurement: quickly when it rises, slowly when it falls; at startup,
// halfway in both directions. The first measurement sets it: up to the caller.
void follow_cost(double& estimate, double sample, bool starting) {
  if (starting) {
    estimate += FreeRate::kStartFollow * (sample - estimate);  // startup: quickly, in both directions
  } else if (sample > estimate) {
    estimate += FreeRate::kRise * (sample - estimate);  // a heavy scene: at once
  } else {
    estimate += FreeRate::kFall * (sample - estimate);  // a light scene: slowly
  }
}

}  // namespace

FreeRate::Bucket& FreeRate::bucket(std::int64_t now_us) {
  const std::int64_t index = now_us / kBucketUs;
  Bucket& b = buckets_[static_cast<std::size_t>(index % static_cast<std::int64_t>(buckets_.size()))];
  if (b.index != index) b = Bucket{.index = index};
  return b;
}

int FreeRate::produced_in(std::int64_t now_us, std::int64_t span_us) const {
  int produced = 0;
  const std::int64_t last = now_us / kBucketUs;
  const std::int64_t first = last - (span_us + kBucketUs - 1) / kBucketUs + 1;
  for (const Bucket& b : buckets_) {
    if (b.index >= first && b.index <= last) produced += b.produced;
  }
  return produced;
}

void FreeRate::cost(int images, std::int64_t busy_us, std::int64_t now_us, bool heavy) {
  const bool starting = now_us < started_until_us_;
  const std::int64_t last_pair = std::exchange(last_pair_us_, now_us);
  const bool cold = last_pair > 0 && now_us - last_pair > kColdUs;  // 0: no pair yet
  if (cold) cold_pair_us_ = now_us;
  if (images < 1 || busy_us <= 0 || (!starting && now_us < settled_until_us_)) return;
  // At startup, a warming pass (captured CUDA graph, shaders) counts no more than half a pair.
  const std::int64_t cap = starting ? kStartCapUs : kMaxSampleUs;
  const double sample = static_cast<double>(std::min(busy_us, cap * images)) / images;
  double& service = heavy ? heavy_us_ : service_us_;
  if (service <= 0.0) {
    service = sample;
  } else {
    // A measurement at most kRiseCap times the estimate: an isolated hitch (a delayed pass) no longer makes
    // it jump, a heavy scene doubles it at every pair. After the GPU has been idle, at most the estimate.
    const double rise = cold ? 1.0 : kRiseCap;
    follow_cost(service, starting ? sample : std::min(sample, rise * service), starting);
  }
}

void FreeRate::starved(std::int64_t now_us, bool heavy) {
  last_pair_us_ = now_us;
  if (now_us < settled_until_us_) return;
  // The time that set the spacing of this pair (step_us): that is what starved it.
  double& service = heavy && heavy_us_ > service_us_ ? heavy_us_ : service_us_;
  service *= 1.0 - kStarvedDecay;
}

void FreeRate::produced(int images, std::int64_t now_us) {
  bucket(now_us).produced += images;
}

void FreeRate::missed(std::int64_t now_us, std::int64_t lost) {
  if (lost <= 0 || now_us < settled_until_us_) return;
  lost_total_ += static_cast<std::uint32_t>(lost);
  if (cold_pair_us_ >= 0 && now_us - cold_pair_us_ < kColdLossUs) return;
  const std::int64_t counted = std::min<std::int64_t>(lost, 5);
  pressure_ =
      std::min(kPressureMax, pressure(now_us) * std::pow(kPressureStep, static_cast<double>(counted)));
  last_loss_us_ = now_us;
}

void FreeRate::settle(std::int64_t now_us) {
  settled_until_us_ = std::max(settled_until_us_, now_us + kSettleUs);
}

void FreeRate::reset(std::int64_t now_us) {
  const std::int64_t gap = min_gap_us_;
  *this = FreeRate{};
  min_gap_us_ = gap;
  settled_until_us_ = now_us + kStartUs;  // startup always loses a few frames
  started_until_us_ = now_us + kStartUs;
  last_pair_us_ = now_us;
}

double FreeRate::pressure(std::int64_t now_us) const {
  if (pressure_ <= 1.0) return 1.0;
  const std::int64_t calm = now_us - last_loss_us_ - kCalmUs;
  if (calm <= 0) return pressure_;
  return 1.0 + (pressure_ - 1.0) * std::exp(-static_cast<double>(calm) / static_cast<double>(kReleaseUs));
}

std::int64_t FreeRate::need_us(std::int64_t now_us, bool heavy) const {
  double service = service_us_;
  // Strong motion announced: its own time, never less than a calm pair; guessed if missing.
  if (heavy) service = heavy_us_ > 0.0 ? std::max(heavy_us_, service_us_) : service_us_ * kHeavyGuess;
  if (service <= 0.0) service = heavy_us_;  // only measured heavy pairs
  if (service <= 0.0) return 0;
  return static_cast<std::int64_t>(std::llround(service * kMargin * pressure(now_us)));
}

std::int64_t FreeRate::step_us(std::int64_t now_us, bool heavy) const {
  const std::int64_t need = need_us(now_us, heavy);
  return need > 0 ? std::max(need, min_gap_us_) : 0;
}

FreeInfo FreeRate::info(std::int64_t now_us) const {
  FreeInfo out;
  // Finished slices only: the current slice, barely started, would make the rate and the load under-count by
  // 0 to 12.5 % in a sawtooth every 250 ms.
  const int produced = produced_in(now_us - kBucketUs, kInfoWindowUs);
  out.fps = static_cast<double>(produced) * 1e6 / static_cast<double>(kInfoWindowUs);
  out.service_us = static_cast<std::int64_t>(std::llround(service_us_));
  out.heavy_service_us = static_cast<std::int64_t>(std::llround(heavy_us_));
  out.step_us = step_us(now_us);
  out.pressure = pressure(now_us);
  out.lost = lost_total_;
  if (service_us_ > 0.0 && out.fps > 0.0)
    out.load_pct = static_cast<int>(std::lround(service_us_ * out.fps / 10'000.0));
  return out;
}

}  // namespace kirari::core
