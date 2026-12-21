// What each interpolation engine accepts from Fast mode (docs/interpolation.md): the number of instants a
// pair can receive, each at an arbitrary tau in ]0, 1[.
//
// - RIFE (whole, fused, motion variant): one input per instant, tau is an input plane (or the warp factor);
//   the free grid has no constraint.
// - DistilDRBA: drba_call(t) takes any t in ]0, 1[ (window centered on a before the middle, on b after); one
//   graph pass per instant.
// - GMFSS Fortuna Union: one pass per instant at its tau, like RIFE.
// - At most kMaxInstantsPerPair instants per pair for all: it is the bound of the ring
//   (RingStage::kMaxOutputs).
// - Apple, retired and only read from old play.toml files (interp_retired.h): no arbitrary tau, Auto.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "chain/plan/chain_settings.h"
#include "core/cadence.h"

namespace kirari::app::play {

// The maximum number of instants per pair for this engine; 0: the engine does not compute at an arbitrary
// tau, and free mode falls back to Auto there.
constexpr std::uint32_t free_instants_limit(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::Rife:
    case MotionEngine::DistilDrba:
    case MotionEngine::Gmfss:
      return static_cast<std::uint32_t>(core::kMaxInstantsPerPair);
    case MotionEngine::Apple:
      return 0;
  }
  return 0;
}

}  // namespace kirari::app::play
