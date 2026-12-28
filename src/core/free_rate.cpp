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

bool FreeRate::measures(std::int64_t busy_us, std::int64_t now_us, double& rise) {
  const std::int64_t last_pair = std::exchange(last_pair_us_, now_us);
  const bool cold = last_pair > 0 && now_us - last_pair > kColdUs;  // 0: no pair yet
  if (cold) cold_pair_us_ = now_us;
  // A measurement at most kRiseCap times the estimate: an isolated hitch (a delayed pass) no longer makes
  // it jump, a heavy scene doubles it at every pair. After the GPU has been idle, at most the estimate.
  rise = cold ? 1.0 : kRiseCap;
  return busy_us > 0 && (now_us < started_until_us_ || now_us >= settled_until_us_);
}

void FreeRate::cost(int images, std::int64_t busy_us, std::int64_t now_us, bool heavy) {
  const bool starting = now_us < started_until_us_;
  double rise = 1.0;
  if (!measures(busy_us, now_us, rise) || images < 1) return;
  pair_us_ = 0.0;
  // At startup, a warming pass (captured CUDA graph, shaders) counts no more than half a pair.
  const std::int64_t cap = starting ? kStartCapUs : kMaxSampleUs;
  const double sample = static_cast<double>(std::min(busy_us, cap * images)) / images;
  double& service = heavy ? heavy_us_ : service_us_;
  if (service <= 0.0) {
    service = sample;
  } else {
    follow_cost(service, starting ? sample : std::min(sample, rise * service), starting);
  }
}

void FreeRate::pair_cost(int images, int created, std::int64_t busy_us, std::int64_t first_us,
                         std::int64_t now_us) {
  const bool starting = now_us < started_until_us_;
  double rise = 1.0;
  if (!measures(busy_us, now_us, rise) || created < 1) return;
  pair_measured_ = true;
  created_share_ +=
      kShareFollow * (static_cast<double>(created) / std::max(images, created) - created_share_);
  // At startup, a warming pass counts no more than half a pair for an image, and a whole one for the step.
  const auto cap = static_cast<double>(starting ? kStartCapUs : kMaxSampleUs);
  const auto step_cap = static_cast<double>(starting ? 2 * kStartCapUs : kMaxSampleUs);
  const auto first = static_cast<double>(std::clamp<std::int64_t>(first_us, 0, busy_us));
  // Rises at once only beyond the scatter of the measurements, which would otherwise carry the estimate to
  // their greatest: what a pair costs GMFSS does not depend on its motion.
  const auto follow = [&](double& estimate, double sample) {
    if (!starting && sample > estimate && sample < kScatter * estimate) {
      estimate += kFall * (sample - estimate);
      return;
    }
    follow_cost(estimate, starting ? sample : std::min(sample, rise * estimate), starting);
  };
  if (pair_us_ <= 0.0) {
    // Never measured: a pair of one image is taken as two equal halves, which the next ones tell apart.
    service_us_ =
        std::min(created > 1 ? (static_cast<double>(busy_us) - first) / (created - 1) : first / 2, cap);
    pair_us_ = std::clamp(first - service_us_, 1.0, step_cap);
    return;
  }
  // The images after the first say what one costs; alone, the first one shares its time as the estimates do.
  // The step is what they leave of the whole pair, and not of the first image: a step that overlaps the
  // images of the pair before inflates them, and the sum alone says how much time is left.
  if (created > 1) {
    follow(service_us_, std::min((static_cast<double>(busy_us) - first) / (created - 1), cap));
    follow(pair_us_, std::clamp(static_cast<double>(busy_us) - created * service_us_, 1.0, step_cap));
  } else {
    const double share = service_us_ / (service_us_ + pair_us_);
    follow(service_us_, std::min(first * share, cap));
    follow(pair_us_, std::clamp(first * (1.0 - share), 1.0, step_cap));
  }
}

void FreeRate::starved(std::int64_t now_us, bool heavy) {
  last_pair_us_ = now_us;
  if (now_us < settled_until_us_) return;
  // One pair in a few has its images: they go on measuring.
  if (pair_us_ > 0.0 && std::exchange(pair_measured_, false)) return;
  // The time that set the spacing of this pair (step_us): that is what starved it.
  double& service = heavy && heavy_us_ > service_us_ ? heavy_us_ : service_us_;
  service *= 1.0 - kStarvedDecay;
  pair_us_ *= 1.0 - kStarvedDecay;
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

double FreeRate::paired_need(double margin) const {
  const double pair = pair_us_ * margin, image = service_us_ * margin;
  const auto gap = static_cast<double>(source_gap_us_);
  // At most one image per pair: beyond the gap, the card cannot keep up and the pairs take turns.
  const double lone = pair + image;
  return created_share_ * (gap > pair ? std::min(gap * image / (gap - pair), lone) : lone);
}

double FreeRate::created_per_pair(std::int64_t now_us) const {
  if (pair_us_ <= 0.0 || service_us_ <= 0.0 || source_gap_us_ <= 0) return 0.0;
  const double time = static_cast<double>(source_gap_us_) / (kMargin * pressure(now_us));
  const double more = (time - pair_us_) / service_us_;
  // Under one image per pair, some pairs keep their source alone and cost nothing.
  return more >= 1.0 ? more : time / (pair_us_ + service_us_);
}

std::int64_t FreeRate::need_us(std::int64_t now_us, bool heavy) const {
  if (pair_us_ > 0.0) return static_cast<std::int64_t>(std::llround(paired_need(kMargin * pressure(now_us))));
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
  // With a step of the pair's own, what an image costs with its share of that step.
  const double service = pair_us_ > 0.0 ? paired_need(kMargin) / kMargin : service_us_;
  out.service_us = static_cast<std::int64_t>(std::llround(service));
  out.step_us = step_us(now_us);
  out.pressure = pressure(now_us);
  out.lost = lost_total_;
  if (service > 0.0 && out.fps > 0.0)
    out.load_pct = static_cast<int>(std::lround(service * out.fps / 10'000.0));
  return out;
}

}  // namespace kirari::core
