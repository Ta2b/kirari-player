// When a refusal during playback retires a stage instead of stopping the video.
#pragma once

#include "app/play/live/chain_setup.h"
#include "core/types.h"

namespace kirari::app::play {

// A refusal from the GPU stage during playback (enqueue, memory) retires a stage; the chain reopens at the
// same place without it, with the notice and "Retry". A lost device stays a loss. A refusal from the display
// (saturated video memory, pl_render_image refused) on a healthy device also retires a stage, interpolation
// first, instead of stopping the video.
bool retreats(const Refusal& failure, const ChainEngines& c);

}  // namespace kirari::app::play
