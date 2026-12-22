// Passes at the arrival of the pair in the gpu stage (upscale_stage.h): RIFE motion decides the pair and
// queues all its passes from outputs(), each into the buffers of its output, instead of one pass per slot
// that the display returns. At ×8 the ring only has eight places: at the slot, the passes of a strong pair
// would go at the display's pace and the GPU would wait between them (measured: 39 s waiting for a slot out
// of 40 s in SPAN ×2 4K with RIFE). Only the warps, which write into the slot, still wait for it.
//
// The same computation, in the same order on the interpolation lane: same decision for the pair, same passes,
// same inputs; only the output buffers of the passes change, one per output. Not in Fast mode at constant
// step (late_fate: each instant is judged just before its computation), nor for the copy of a pose. A refused
// allocation brings the passes back to the slot for the whole playback.
#include <algorithm>
#include <array>
#include <optional>
#include <utility>

#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

std::optional<gpu::Motion> UpscaleStage::early_motion(std::uint32_t output) {
  const int w = setup_.rife_width;
  const int h = setup_.rife_height;
  const kernels::RifeGeometry g = kernels::rife_geometry(w, h);
  MotionBuffers& buffers = early_.full[output];
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, int channels) {
    if (into) return true;
    auto tensor = setup_.backend->alloc_tensor(
        gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, g.padded_height, g.padded_width}});
    if (!tensor) {
      log_channel("gpu")->warn("RIFE: pass buffers on arrival refused ({}), passes at the slot",
                               tensor.error().detail);
      return false;
    }
    into = std::move(*tensor);
    return true;
  };
  if (!alloc(buffers.flow, 4) || !alloc(buffers.mask, 1)) return std::nullopt;
  return gpu::Motion{.flow = buffers.flow->tensor(),
                     .mask = buffers.mask->tensor(),
                     .area = kernels::Window{.x = g.left, .y = g.top, .width = w, .height = h}};
}

bool UpscaleStage::early_possible() const {
  return !early_.refused && plan_.intermediates > 0 && !copy_pair_ && frames_.previous &&
         plan_.outputs <= early_.runs.size();
}

std::expected<void, Refusal> UpscaleStage::run_early() {
  if (auto ok = run_early_passes(); !ok) return ok;
  return run_gmfss_ahead();  // behind all the work of the current pair
}

std::expected<void, Refusal> UpscaleStage::run_early_passes() {
  early_.ready = false;
  early_.runs.fill(std::nullopt);
  if (gmfss_only()) return run_gmfss_early();
  if (!by_motion() || drba() || late_fate_now_ || !early_possible()) return {};
  std::uint32_t first = 0;
  while (first < plan_.outputs && plan_.instants[first].t >= 1.0F) ++first;
  if (first == plan_.outputs) return {};
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Interpolate);
  if (auto ok = begin_motion_pair(plan_.instants[first].t); !ok) return ok;
  early_.ready = true;
  bool queued = false;
  for (std::uint32_t k = first; k < plan_.outputs && !early_.refused; ++k) {
    const float t = plan_.instants[k].t;
    if (t >= 1.0F) continue;
    if (!strong_pass(t)) continue;
    const std::optional<gpu::Motion> into = early_motion(k);
    if (!into) {
      early_.refused = true;  // the outputs without a pass do it at the slot (strong_for)
      break;
    }
    auto run = run_strong(t, *into);
    if (!run) return std::unexpected(std::move(run.error()));
    // The first instant of a pair taken from the start measures its motion for the next pair
    // (interpolate_direct), as if it were done at the slot.
    if (k == first && direct_run_) {
      if (auto ticket = setup_.backend->kernels()->flow_max_start(*run)) {
        motion_ = PendingMotion{.ticket = *ticket, .scale = 0.5F / std::max(t, 1.0F - t), .known = true};
      } else {
        flow_max_async_ = false;
      }
    }
    early_.runs[k] = *run;
    ++early_.passes;
    queued = true;
  }
  if (queued) ++early_.pairs;
  lane_.use(back);
  return {};
}

std::expected<gpu::Motion, Refusal> UpscaleStage::strong_for(std::uint32_t output, float t,
                                                             const gpu::Motion& full) {
  if (early_.ready && output < early_.runs.size()) {
    if (const auto& run = early_.runs[output]) return *run;
  }
  return run_strong(t, full);
}

std::expected<gpu::Motion, Refusal> UpscaleStage::run_strong(float t, const gpu::Motion& into) {
  if (auto ok = run_motion(t, into.flow, into.mask); !ok) return std::unexpected(std::move(ok.error()));
  return into;
}

}  // namespace kirari::app::play
