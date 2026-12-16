// Mode Rapide (free_rate.h, docs/interpolation.md) : temps de service, contre-pression, cadence affichée.
#include "core/free_rate.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace kirari::core {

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
  const bool cold = last_pair > 0 && now_us - last_pair > kColdUs;  // 0 : aucune paire encore
  if (cold) cold_pair_us_ = now_us;
  if (images < 1 || busy_us <= 0 || (!starting && now_us < settled_until_us_)) return;
  // Au démarrage, une passe qui chauffe (graphe CUDA capturé, shaders) ne compte pas plus qu'une demi-paire.
  const std::int64_t cap = starting ? kStartCapUs : kMaxSampleUs;
  const double sample = static_cast<double>(std::min(busy_us, cap * images)) / images;
  double& service = heavy ? heavy_us_ : service_us_;
  if (service <= 0.0) {
    service = sample;
  } else {
    // Une mesure au plus kRiseCap fois l'estimation : un à-coup isolé (une passe retenue) ne la fait plus
    // bondir, une scène lourde la double à chaque paire. Après un repos du GPU, au plus l'estimation.
    const double rise = cold ? 1.0 : kRiseCap;
    follow_cost(service, starting ? sample : std::min(sample, rise * service), starting);
  }
}

void FreeRate::cost_split(const PairSplit& pair, std::int64_t now_us, bool heavy) {
  const bool starting = now_us < started_until_us_;
  if (!starting && now_us < settled_until_us_) return;
  const bool cold = cold_pair_us_ == now_us;  // cost() vient de voir le GPU sortir d'un repos
  split_.observe(pair, starting, starting ? kStartCapUs : kMaxSampleUs, cold ? 1.0 : kRiseCap, heavy);
}

void FreeRate::starved(std::int64_t now_us, bool heavy) {
  last_pair_us_ = now_us;
  if (now_us < settled_until_us_) return;
  // Le temps qui a fixé l'écart de cette paire (step_us) : c'est lui qui l'a affamée.
  double& service = heavy && heavy_us_ > service_us_ ? heavy_us_ : service_us_;
  service *= 1.0 - kStarvedDecay;
  split_.starved(kStarvedDecay, heavy);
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
  const bool marginal = marginal_;
  *this = FreeRate{};
  min_gap_us_ = gap;
  marginal_ = marginal;
  settled_until_us_ = now_us + kStartUs;  // le démarrage perd toujours quelques images
  started_until_us_ = now_us + kStartUs;
  last_pair_us_ = now_us;
}

double FreeRate::pressure(std::int64_t now_us) const {
  if (pressure_ <= 1.0) return 1.0;
  const std::int64_t calm = now_us - last_loss_us_ - kCalmUs;
  if (calm <= 0) return pressure_;
  return 1.0 + (pressure_ - 1.0) * std::exp(-static_cast<double>(calm) / static_cast<double>(kReleaseUs));
}

std::int64_t FreeRate::step_us(std::int64_t now_us, bool heavy) const {
  double service = service_us_;
  // Mouvement fort annoncé : son propre temps, jamais moins qu'une paire calme ; deviné s'il manque.
  if (heavy) service = heavy_us_ > 0.0 ? std::max(heavy_us_, service_us_) : service_us_ * kHeavyGuess;
  if (service <= 0.0) service = heavy_us_;  // que des paires lourdes mesurées
  if (service <= 0.0) return 0;
  const auto step = static_cast<std::int64_t>(std::llround(service * kMargin * pressure(now_us)));
  return std::max(step, min_gap_us_);
}

FreePlan FreeRate::plan(std::int64_t now_us, bool heavy) const {
  if (!marginal_ || !split_.known()) return {.step_us = step_us(now_us, heavy)};
  // La contre-pression élargit les deux coûts comme elle élargit le pas moyen : la paire tient le même
  // nombre d'images qu'avec le temps moyen à l'équilibre, sans dépendre du nombre que l'écart a choisi.
  const double scale = kMargin * pressure(now_us);
  return {.step_us = std::llround(split_.marginal_us(heavy, kHeavyGuess) * scale),
          .fixed_us = std::llround(split_.fixed_us() * scale)};
}

FreeInfo FreeRate::info(std::int64_t now_us) const {
  FreeInfo out;
  // Les tranches finies seules (B12-05) : la tranche en cours, à peine entamée, ferait sous-compter la
  // cadence et la charge de 0 à 12,5 % en dents de scie toutes les 250 ms.
  const int produced = produced_in(now_us - kBucketUs, kInfoWindowUs);
  out.fps = static_cast<double>(produced) * 1e6 / static_cast<double>(kInfoWindowUs);
  out.service_us = static_cast<std::int64_t>(std::llround(service_us_));
  out.heavy_service_us = static_cast<std::int64_t>(std::llround(heavy_us_));
  out.step_us = step_us(now_us);
  out.pressure = pressure(now_us);
  out.lost = lost_total_;
  if (marginal_ && split_.known()) {
    out.fixed_us = std::llround(split_.fixed_us());
    out.marginal_us = std::llround(split_.marginal_us(false, kHeavyGuess));
  }
  if (service_us_ > 0.0 && out.fps > 0.0)
    out.load_pct = static_cast<int>(std::lround(service_us_ * out.fps / 10'000.0));
  return out;
}

}  // namespace kirari::core
