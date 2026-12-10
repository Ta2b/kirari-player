// Détection des flashs dangereux (flash_guard.h) : chaque case suit l'extrême de son sens et tourne sur une
// variation opposée assez grande ; les cases qui tournent ensemble font une transition de l'image quand elles
// ont la surface d'un flash.
#include "media/flash_guard.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace kirari::media {

// --- Surface d'un flash ---

bool flash_area(std::span<const std::uint8_t> marked, int w, int h) {
  if (w <= 0 || h <= 0 || marked.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h))
    return false;
  const auto at = [&](int x, int y) {
    return marked[(static_cast<std::size_t>(y) * static_cast<std::size_t>(w)) + static_cast<std::size_t>(x)];
  };
  const auto need = [](int cells) { return static_cast<int>(std::ceil(kFlashArea * cells - 1e-9)); };
  const auto total = std::ranges::count_if(marked, [](std::uint8_t m) { return m != 0; });
  if (total == 0) return false;
  if (total >= need(w * h)) return true;
  // Un quart d'un champ de 10°, n'importe où : chaque fenêtre de fw × fh cases.
  const int fw = std::min(flash_field_cells(w), w);
  const int fh = std::min(flash_field_cells(h), h);
  const int field_need = need(fw * fh);
  for (int y0 = 0; y0 + fh <= h; ++y0) {
    for (int x0 = 0; x0 + fw <= w; ++x0) {
      int count = 0;
      for (int y = y0; y < y0 + fh; ++y) {
        for (int x = x0; x < x0 + fw; ++x) count += at(x, y) != 0 ? 1 : 0;
      }
      if (count >= field_need) return true;
    }
  }
  return false;
}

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
  scaled_.resize(cells.nits.size());
  for (std::size_t i = 0; i < cells.nits.size(); ++i) scaled_[i] = static_cast<float>(cells.nits[i] * gain_);
  feed(luminance_, pts_us, scaled_, cells.w, cells.h, true);
  if (cells.has_red()) feed(red_, pts_us, cells.red, cells.w, cells.h, false);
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

void FlashGuard::feed(Kind& kind, std::int64_t pts_us, std::span<const float> values, int w, int h,
                      bool luminance) {
  const auto step = [luminance](double dark, double bright) {
    return luminance ? flash_step(dark, bright) : bright - dark >= kFlashRedStep;
  };
  if (kind.cells.size() != values.size()) {
    kind.cells.assign(values.size(), Cell{});
    for (std::size_t i = 0; i < values.size(); ++i) kind.cells[i] = Cell{.low = values[i], .high = values[i]};
    return;
  }
  std::vector<std::uint8_t> ups(values.size(), 0);
  std::vector<std::uint8_t> downs(values.size(), 0);
  for (std::size_t i = 0; i < values.size(); ++i) {
    Cell& cell = kind.cells[i];
    const double v = values[i];
    // Suit l'extrême du sens courant ; une variation opposée assez grande fait tourner la case. Au départ le
    // sens est inconnu : la première variation compte, montée ou descente (A42-17).
    if (cell.turned >= 0) cell.high = std::max(cell.high, v);
    if (cell.turned <= 0) cell.low = std::min(cell.low, v);
    if (cell.turned >= 0 && step(v, cell.high)) {
      cell = Cell{.low = v, .high = v, .at_us = pts_us, .turned = -1};
    } else if (cell.turned <= 0 && step(cell.low, v)) {
      cell = Cell{.low = v, .high = v, .at_us = pts_us, .turned = 1};
    }
    if (cell.turned != 0 && pts_us - cell.at_us <= kFlashTogetherUs) (cell.turned > 0 ? ups : downs)[i] = 1;
  }
  // Une transition de l'image : la surface d'un flash tourne dans un sens, l'autre que la fois d'avant.
  if (kind.sense <= 0 && flash_area(ups, w, h)) {
    kind.sense = 1;
    kind.turns.push_back(pts_us);
  } else if (kind.sense >= 0 && flash_area(downs, w, h)) {
    kind.sense = -1;
    kind.turns.push_back(pts_us);
  }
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
  const double gain = gain_;
  *this = FlashGuard{};
  gain_ = gain;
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
  if (in_second > 2 * kFlashesPerSecond) {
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
