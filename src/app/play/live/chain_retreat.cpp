// Retiring a stage on a refusal during playback: the contract is in chain_retreat.h.
#include "app/play/live/chain_retreat.h"

#include "app/play/live/stage_fallback.h"
#include "app/play/player/links.h"

namespace kirari::app::play {

bool retreats(const Refusal& failure, const ChainEngines& c) {
  return (is_fatal_stage_key(failure.key) || display_retreats(failure)) &&
         failure.code != RefusalCode::DeviceLost && c.backend && c.backend->kernels()->health();
}

}  // namespace kirari::app::play
