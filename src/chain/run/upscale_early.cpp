// Passes at the arrival of the pair (RifeMotion::early): RIFE motion decides the pair and queues all its
// passes at once, each into the buffers of its output, instead of one pass per slot that the display returns.
// At ×8 the ring only has eight places: at the slot, the passes of a strong pair would go at the display's
// pace and the GPU would wait between them (measured: 39 s waiting for a slot out of 40 s in SPAN ×2 4K with
// RIFE). Only the warps, which write into the slot, still wait for it.
//
// The same computation, in the same order on the interpolation lane: same decision for the pair, same passes,
// same inputs; only the output buffers of the passes change, one per output. Not in Fast mode at constant
// step (late_fate: each instant is judged just before its computation), nor for the copy of a pose. A refused
// allocation brings the passes back to the slot for the whole playback.
#include <optional>
#include <utility>

#include "chain/run/upscale_motion.h"
#include "core/log.h"

namespace kirari::app::play {

std::optional<gpu::Motion> RifeMotion::early_buffers(std::uint32_t output) {
  Buffers& buffers = early_.buffers[output];
  if (auto ok = allocate(buffers); !ok) {
    log_channel("gpu")->warn("RIFE: pass buffers on arrival refused ({}), passes at the slot",
                             ok.error().detail);
    return std::nullopt;
  }
  return motion_of(buffers);
}

std::expected<void, Refusal> RifeMotion::early(bool allowed) {
  early_.ready = false;
  early_.runs.fill(std::nullopt);
  if (!allowed || early_.refused || !shared_.engines.by_motion() || !shared_.frames.previous ||
      plan_.intermediates == 0)
    return {};
  std::uint32_t first = 0;
  while (first < plan_.outputs && plan_.instants[first].t >= 1.0F) ++first;
  if (first == plan_.outputs) return {};
  const gpu::Lane back = shared_.lane.now();
  shared_.lane.use(gpu::Lane::Interpolate);
  if (auto ok = decide(plan_.instants[first].t); !ok) return ok;
  early_.ready = true;
  bool queued = false;
  for (std::uint32_t k = first; k < plan_.outputs; ++k) {
    const float t = plan_.instants[k].t;
    if (t >= 1.0F || !own_pass(t)) continue;
    const std::optional<gpu::Motion> into = early_buffers(k);
    if (!into) {
      early_.refused = true;  // the outputs without a pass do it at the slot (instant_motion)
      break;
    }
    auto motion = run(t, *into);
    if (!motion) return std::unexpected(std::move(motion.error()));
    // The first instant of a pair taken from the start measures its motion for the next pair, as if it were
    // done at the slot.
    if (k == first && direct_) measure_direct(*motion, t);
    early_.runs[k] = *motion;
    ++early_.passes;
    queued = true;
  }
  if (queued) ++early_.pairs;
  shared_.lane.use(back);
  return {};
}

}  // namespace kirari::app::play
