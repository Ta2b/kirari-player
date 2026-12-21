// The choice of the SPAN and RIFE models of a playback; the contract is in model_choice.h.
#include "chain/plan/model_choice.h"

#include <string_view>

namespace kirari::app::play {

std::span<const std::string_view> rife_preference(const GpuFacts& gpu) {
  if (matrix_units(gpu)) return kRifeForRtx;
  return kRifeForOthers;
}

}  // namespace kirari::app::play
