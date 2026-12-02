// La politique de la réserve ; le contrat est dans reserve_policy.h.
#include "chain/plan/reserve_policy.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace kirari::app::play {

namespace {

int last_cran(const ReserveCosts& costs) {
  return static_cast<int>(costs.new_frame_ms.size()) - 1;
}

// Le plus lourd des crans de 0 à top qui tient en direct, ou le plus léger si aucun.
int heaviest_live(const ReserveCosts& costs, int top) {
  for (int cran = top; cran > 0; --cran)
    if (sustained_ms(costs, cran) <= costs.frame_budget_ms) return cran;
  return 0;
}

// Le plus lourd des crans de 0 à top qui laisse au moins hold_s avant le minimum, ou -1 si aucun.
int heaviest_holding(const ReserveState& state, const ReserveCosts& costs, int top, double hold_s,
                     const ReservePolicy& policy) {
  for (int cran = top; cran >= 0; --cran)
    if (drain_time_s(state, costs, cran, policy) >= hold_s) return cran;
  return -1;
}

}  // namespace

double sustained_ms(const ReserveCosts& costs, int cran) {
  const double share = std::clamp(costs.held_share, 0.0, 1.0);
  const double fresh = costs.new_frame_ms[static_cast<std::size_t>(cran)];
  return (1.0 - share) * fresh + share * costs.held_frame_ms;
}

double drain_time_s(const ReserveState& state, const ReserveCosts& costs, int cran,
                    const ReservePolicy& policy) {
  const double ratio = sustained_ms(costs, cran) / std::max(costs.frame_budget_ms, 1e-9);
  // À ce cran, une seconde de vidéo coûte ratio secondes de calcul : la réserve perd ratio − 1 par seconde.
  if (ratio <= 1.0) return std::numeric_limits<double>::infinity();
  return std::max(state.ahead_s - policy.reservoir_s, 0.0) / (ratio - 1.0);
}

int next_cran(const ReserveState& state, const ReserveCosts& costs, int current, int ceiling,
              const ReservePolicy& policy) {
  if (costs.new_frame_ms.empty()) return 0;
  const int top = std::clamp(ceiling, 0, last_cran(costs));
  current = std::clamp(current, 0, top);
  if (state.ahead_s < policy.reservoir_s) return std::min(current, heaviest_live(costs, top));
  if (!state.at_cut) return current;
  // À une coupe : on garde le cran s'il tient encore un plan, on monte d'un seul cran s'il tient en plus la
  // marge de l'hystérésis.
  ReserveCosts shot_costs = costs;
  double stay_s = policy.stay_s;
  if (state.shot) {
    shot_costs.held_share = state.shot->held_share;
    stay_s = state.shot->length_s;
  }
  const double rise_s = stay_s + (policy.rise_s - policy.stay_s);
  const int stays = heaviest_holding(state, shot_costs, top, stay_s, policy);
  if (stays < current) return std::max(stays, heaviest_live(shot_costs, current));
  if (current < top && drain_time_s(state, shot_costs, current + 1, policy) >= rise_s) return current + 1;
  return current;
}

}  // namespace kirari::app::play
