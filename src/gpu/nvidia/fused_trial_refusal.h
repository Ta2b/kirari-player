// Résultat d'un essai après son drainage obligatoire. Pur, pour tester les replis sans appareil.
#pragma once

#include <expected>
#include <type_traits>
#include <utility>

#include "core/types.h"

namespace kirari::gpu::cuda::fused_trial {

using Result = std::expected<void, Refusal>;

constexpr bool fatal(RefusalCode code) {
  return code == RefusalCode::DeviceLost || code == RefusalCode::Cancelled;
}

inline Refusal merge(Refusal initial, Refusal cleanup) {
  if ((initial.code != RefusalCode::DeviceLost && cleanup.code == RefusalCode::DeviceLost) ||
      (!fatal(initial.code) && cleanup.code == RefusalCode::Cancelled)) {
    cleanup.detail += "; essai : " + initial.detail;
    return cleanup;
  }
  initial.detail += "; drainage : " + cleanup.detail;
  return initial;
}

// Un refus de qualité/mémoire peut rendre la route de secours, seulement si ses ressources ont fini.
constexpr bool may_fallback(RefusalCode code, bool drain_clean) {
  return drain_clean && !fatal(code);
}

// Un indice de réglage peut être fautif ; ne l'invalider que si l'essai a rendu ses ressources.
constexpr bool may_discard_hint(RefusalCode code, bool drain_clean, bool had_hint) {
  return had_hint && may_fallback(code, drain_clean);
}

template <class T>
std::expected<T, Refusal> finish_outcome(std::expected<T, Refusal>&& outcome, Result&& drained) {
  // Déplacer les seuls membres actifs (GCC16 -Wmaybe-uninitialized sur le move de certaines unions).
  if (outcome && drained) {
    if constexpr (std::is_void_v<T>)
      return {};
    else
      return std::move(*outcome);
  }
  if (!outcome && !drained)
    return std::unexpected(merge(std::move(outcome.error()), std::move(drained.error())));
  if (!outcome) return std::unexpected(std::move(outcome.error()));
  return std::unexpected(std::move(drained.error()));
}

}  // namespace kirari::gpu::cuda::fused_trial
