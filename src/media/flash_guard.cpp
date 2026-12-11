// Détection des flashs dangereux (flash_guard.h) : la transition d'IRIS (Flash::CheckTransition et
// IsFlashTransition), sur la moyenne des cases de l'image.
#include "media/flash_guard.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace kirari::media {

// --- Images ---

bool FlashGuard::push(std::int64_t pts_us, const FlashCells& cells) {
  if (cells.empty()) return missed(pts_us);
  if (pts_us <= last_pts_ || cells.w != w_ || cells.h != h_) {
    reset();
    w_ = cells.w;
    h_ = cells.h;
  }
  last_pts_ = pts_us;
  missing_ = false;
  feed(luminance_, pts_us, cells.nits, true);
  if (cells.has_red()) feed(red_, pts_us, cells.red, false);
  started_ = true;
  return judge(pts_us);
}

bool FlashGuard::push(std::int64_t pts_us, std::span<const float, kFlashZones> zone_nits) {
  FlashCells cells;
  cells.w = 4;
  cells.h = 4;
  cells.nits.assign(zone_nits.begin(), zone_nits.end());
  return push(pts_us, cells);
}

bool FlashGuard::push(std::int64_t pts_us, double nits) {
  return push(pts_us, flat_cells(4, 4, static_cast<float>(nits)));
}

void FlashGuard::feed(Kind& kind, std::int64_t pts_us, std::span<const float> values, bool luminance) {
  double sum = 0.0;
  for (const float v : values) sum += v;
  const double mean = values.empty() ? 0.0 : sum / static_cast<double>(values.size());
  if (kind.last.size() != values.size()) {
    kind.last.assign(values.begin(), values.end());
    kind.last_mean = mean;
    return;
  }
  // Un écart de la moyenne ne compte que si un quart de l'écran a changé (IRIS : CheckSafeArea).
  constexpr double kMoved = 0.5;  // cd/m², ou rouge : sous ce pas, une case n'a pas changé
  std::size_t moved = 0;
  for (std::size_t i = 0; i < values.size(); ++i)
    moved += std::abs(values[i] - kind.last[i]) > kMoved ? 1U : 0U;
  const double area = static_cast<double>(moved) / static_cast<double>(values.size());
  const double diff = area >= kFlashArea ? mean - kind.last_mean : 0.0;
  const double darker = std::min(mean, kind.last_mean);
  kind.last.assign(values.begin(), values.end());
  kind.last_mean = mean;
  // Les écarts d'un même sens s'additionnent sur une seconde au plus ; un écart de l'autre sens recommence.
  const auto same_sign = [](double a, double b) { return (a <= 0.0 && b <= 0.0) || (a >= 0.0 && b >= 0.0); };
  const double before = kind.run_sum;
  if (same_sign(before, diff)) {
    while (!kind.run.empty() && kind.run.front().first <= pts_us - 1'000'000) {
      kind.run_sum -= kind.run.front().second;
      kind.run.pop_front();
    }
  } else {
    kind.run.clear();
    kind.run_sum = 0.0;
  }
  kind.run.emplace_back(pts_us, diff);
  kind.run_sum += diff;
  // Une transition quand la somme passe le seuil, une fois par variation : une montée qui continue n'en
  // refait pas une (IRIS : IsFlashTransition).
  const double threshold = luminance ? kFlashStepNits : kFlashRedStep;
  if (same_sign(before, kind.run_sum) && std::abs(before) >= threshold) return;
  if (std::abs(kind.run_sum) >= threshold && (!luminance || darker < kFlashDarkNits))
    kind.turns.push_back(pts_us);
}

bool FlashGuard::missed(std::int64_t pts_us) {
  if (pts_us <= last_pts_) return pts_us < limited_until_;
  std::deque<std::int64_t>& turns = luminance_.turns;
  while (!turns.empty() && turns.front() <= pts_us - 1'000'000) turns.pop_front();
  if (!missing_ && std::ssize(turns) >= 2 * kFlashesPerSecond - 1) turns.push_back(pts_us);
  missing_ = true;
  return judge(pts_us);
}

void FlashGuard::reset() {
  *this = FlashGuard{};
}

// --- Jugement ---

bool FlashGuard::dangerous(Kind& kind, std::int64_t pts_us, std::int64_t& from) {
  while (!kind.turns.empty() && kind.turns.front() <= pts_us - 1'000'000) kind.turns.pop_front();
  const auto in_second = std::ssize(kind.turns);
  kind.busy.push_back({.pts_us = pts_us,
                       .busy = in_second >= kFlashLongTransitions,
                       .first_turn_us = kind.turns.empty() ? pts_us : kind.turns.front()});
  while (!kind.busy.empty() && kind.busy.front().pts_us <= pts_us - kFlashLongWindowUs) kind.busy.pop_front();
  // Deux transitions font un flash : plus de trois flashs, au moins sept transitions dans la seconde.
  if (in_second > std::ptrdiff_t{2} * kFlashesPerSecond) {
    from = kind.turns.front();
    return true;
  }
  // La séquence longue : le temps passé à kFlashLongTransitions ou plus, sur les cinq dernières secondes.
  if (in_second < kFlashLongTransitions || kind.busy.size() < 2) return false;
  std::int64_t busy_us = 0;
  std::optional<std::int64_t> first;
  // Elle commence à la première transition de sa première seconde chargée, pas à la fin de cette seconde.
  for (auto it = kind.busy.begin(); std::next(it) != kind.busy.end(); ++it) {
    if (!it->busy) continue;
    busy_us += std::next(it)->pts_us - it->pts_us;
    if (!first) first = it->first_turn_us;
  }
  if (busy_us < kFlashLongBusyUs || !first) return false;
  from = *first;
  return true;
}

bool FlashGuard::judge(std::int64_t pts_us) {
  std::int64_t from_lum = 0;
  std::int64_t from_red = 0;
  const bool lum = dangerous(luminance_, pts_us, from_lum);
  const bool red = dangerous(red_, pts_us, from_red);
  if (lum || red) {
    const std::int64_t from = lum && red ? std::min(from_lum, from_red) : lum ? from_lum : from_red;
    if (pts_us >= limited_until_) danger_from_ = from;
    limited_until_ = pts_us + kFlashHoldUs;
  }
  return pts_us < limited_until_;
}

}  // namespace kirari::media
