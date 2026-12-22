// The gpu stage under per-shot Auto (shot_plan.h, upscale_shot.cpp).
#pragma once

#include <expected>

#include "chain/run/upscale_setup.h"
#include "core/types.h"

namespace kirari::app::play {

// The interpolation engines of a setup counted (per shot: DistilDRBA and RIFE for one), and the refusal of a
// chain shape that the switch does not follow.
int estimators_of(const UpscaleSetup& setup);
std::expected<void, Refusal> check_by_shot(const UpscaleSetup& setup);

}  // namespace kirari::app::play
