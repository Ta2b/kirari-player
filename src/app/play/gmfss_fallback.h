// Préparation de la paire et de la fusion GMFSS sous TensorRT : une variante native refusée
// laisse une chance aux deux ONNX entiers, jamais après une interruption de la lecture.
#pragma once

#include "app/play/player_engines.h"
#include "app/play/stage_fallback.h"

namespace kirari::app::play {

inline bool gmfss_may_retry(const Refusal& refusal) {
  return refusal.code != RefusalCode::DeviceLost && refusal.code != RefusalCode::Cancelled &&
         !watch_now(refusal) && !preparation_stopped(refusal);
}

// attempt(native) rend une valeur (éventuellement vide : fenêtre fermée) ou un refus.
template <class Attempt, class Notice>
auto gmfss_with_whole_fallback(bool native, Attempt&& attempt, Notice&& notice) {
  if (native) {
    auto loaded = attempt(true);
    if (loaded || !gmfss_may_retry(loaded.error())) return loaded;
    notice(loaded.error());
  }
  return attempt(false);
}

}  // namespace kirari::app::play
