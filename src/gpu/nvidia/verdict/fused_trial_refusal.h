// Result of a trial after its mandatory drain. Pure, to test the fallbacks without a device.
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

// A quality/memory refusal can return the fallback route, only if its resources have finished.
constexpr bool may_fallback(RefusalCode code, bool drain_clean) {
  return drain_clean && !fatal(code);
}

// A tuning index may be at fault; only invalidate it if the trial has given back its resources.
constexpr bool may_discard_hint(RefusalCode code, bool drain_clean, bool had_hint) {
  return had_hint && may_fallback(code, drain_clean);
}

template <class T>
std::expected<T, Refusal> finish_outcome(std::expected<T, Refusal>&& outcome, Result&& drained) {
  // Move only the active members (GCC 16 -Wmaybe-uninitialized on the move of some unions).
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
