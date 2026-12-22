// Detection of dangerous flashes (flash_guard.h): the IRIS transition (Flash::CheckTransition and
// IsFlashTransition), on the average of the image's cells.
#include "media/flash_guard.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace kirari::media {

// --- Images ---

bool FlashGuard::push(std::int64_t pts_us, const FlashCells& cells) {
  if (cells.empty()) return missed(pts_us);
  const PtsStep step = pts_step(last_pts_, pts_us);
  if (step == PtsStep::Stale) return limited();
  if (step == PtsStep::Jump || cells.w != w_ || cells.h != h_) {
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
  // A difference of the average only counts if a quarter of the screen carries it (IRIS: CheckSafeArea): the
  // cells that moved in its direction by at least half of it, or by half the threshold of a transition when
  // that is less. Counting any cell that moved made the rule vanish as soon as the background lives (grain, a
  // pan): a blinking tenth of the screen dimmed the whole picture. Asking for half of the average without a
  // ceiling let a very bright core raise the bar above the rest of the screen, which flashes too.
  constexpr double kMoved = 0.5;  // cd/m², or red: under this step, a cell has not changed
  const double change = mean - kind.last_mean;
  const double direction = change < 0.0 ? -1.0 : 1.0;
  const double threshold = luminance ? kFlashStepNits : kFlashRedStep;
  const double carried = std::max(kMoved, std::min(std::abs(change), threshold) / 2.0);
  std::size_t moved = 0;
  for (std::size_t i = 0; i < values.size(); ++i)
    moved += direction * (values[i] - kind.last[i]) > carried ? 1U : 0U;
  const double area = static_cast<double>(moved) / static_cast<double>(values.size());
  const double diff = area >= kFlashArea ? change : 0.0;
  const double from = kind.last_mean;
  kind.last.assign(values.begin(), values.end());
  kind.last_mean = mean;
  // Differences in the same direction add up over a second at most; a difference in the other direction
  // starts over, unless the mean barely moved (under kMoved: the texture changed, not the light), which would
  // otherwise cut a rise into steps that each stay under the threshold.
  const auto same_sign = [](double a, double b) { return (a <= 0.0 && b <= 0.0) || (a >= 0.0 && b >= 0.0); };
  if (same_sign(kind.run_sum, diff) || std::abs(diff) < kMoved) {
    while (!kind.run.empty() && kind.run.front().pts_us <= pts_us - 1'000'000) {
      kind.run_sum -= kind.run.front().diff;
      kind.run.pop_front();
    }
  } else {
    kind.run.clear();
    kind.run_sum = 0.0;
    kind.counted = false;
  }
  kind.run.push_back({.pts_us = pts_us, .diff = diff, .from = from});
  kind.run_sum += diff;
  // A transition when the sum passes the threshold, once per variation: a rise that continues does not make
  // another (IRIS: IsFlashTransition). A variation that passes the threshold above kFlashDarkNits counts as
  // soon as it reaches below it: a fall from 300 to 150 cd/m² by small steps is a transition.
  if (std::abs(kind.run_sum) < threshold) {
    kind.counted = false;
    return;
  }
  if (kind.counted) return;
  double darker = mean;
  for (const Kind::Step& step : kind.run) darker = std::min(darker, step.from);
  if (luminance && darker >= kFlashDarkNits) return;
  kind.counted = true;
  kind.turns.push_back(pts_us);
}

bool FlashGuard::missed(std::int64_t pts_us) {
  const PtsStep step = pts_step(last_pts_, pts_us);
  if (step == PtsStep::Stale) return limited();
  if (step == PtsStep::Jump) {
    reset();
    last_pts_ = pts_us;
    return false;
  }
  last_pts_ = pts_us;
  std::deque<std::int64_t>& turns = luminance_.turns;
  while (!turns.empty() && turns.front() <= pts_us - 1'000'000) turns.pop_front();
  if (!missing_ && std::ssize(turns) >= 2 * kFlashesPerSecond - 1) turns.push_back(pts_us);
  missing_ = true;
  return judge(pts_us);
}

void FlashGuard::reset() {
  *this = FlashGuard{};
}

// --- Judgement ---

bool FlashGuard::dangerous(Kind& kind, std::int64_t pts_us, std::int64_t& from) {
  while (!kind.turns.empty() && kind.turns.front() <= pts_us - 1'000'000) kind.turns.pop_front();
  const auto in_second = std::ssize(kind.turns);
  kind.busy.push_back({.pts_us = pts_us,
                       .busy = in_second >= kFlashLongTransitions,
                       .first_turn_us = kind.turns.empty() ? pts_us : kind.turns.front()});
  while (!kind.busy.empty() && kind.busy.front().pts_us <= pts_us - kFlashLongWindowUs) kind.busy.pop_front();
  // Two transitions make a flash: more than three flashes, at least seven transitions in the second.
  const bool fast = in_second > std::ptrdiff_t{2} * kFlashesPerSecond;
  if (fast) from = kind.turns.front();
  // The long sequence: the time spent at kFlashLongTransitions or more, over the last five seconds. Judged
  // even when the short rule holds: its start is older (a strobe that speeds up is dangerous from its first
  // seconds, IRIS's extended sequence), and the short rule's would leave them undimmed.
  if (in_second < kFlashLongTransitions || kind.busy.size() < 2) return fast;
  std::int64_t busy_us = 0;
  std::optional<std::int64_t> first;
  // It starts at the first transition of its first loaded second, not at the end of that second.
  for (auto it = kind.busy.begin(); std::next(it) != kind.busy.end(); ++it) {
    if (!it->busy) continue;
    busy_us += std::next(it)->pts_us - it->pts_us;
    if (!first) first = it->first_turn_us;
  }
  if (busy_us < kFlashLongBusyUs || !first) return fast;
  from = fast ? std::min(from, *first) : *first;
  return true;
}

bool FlashGuard::judge(std::int64_t pts_us) {
  for (const Kind* kind : {&luminance_, &red_})
    if (!kind->turns.empty()) last_turn_ = std::max(last_turn_, kind->turns.back());
  std::int64_t from_lum = 0;
  std::int64_t from_red = 0;
  const bool lum = dangerous(luminance_, pts_us, from_lum);
  const bool red = dangerous(red_, pts_us, from_red);
  if (lum || red) {
    const std::int64_t from = lum && red ? std::min(from_lum, from_red) : lum ? from_lum : from_red;
    if (pts_us >= limited_until_) {
      // A new sequence: it does not reach back into the previous one, which ended at limited_until_.
      previous_end_ = limited_until_;
      danger_from_ = std::max(from, previous_end_);
      red_sequence_ = red;
    } else {
      red_sequence_ = red_sequence_ || red;
      // Held already: a rule that concludes later can still move the start back (the long sequence behind a
      // short one), never into the previous sequence.
      danger_from_ = std::min(danger_from_, std::max(from, previous_end_));
    }
    limited_until_ = pts_us + kFlashHoldUs;
  }
  return pts_us < limited_until_;
}

}  // namespace kirari::media
