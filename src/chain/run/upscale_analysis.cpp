#include "chain/run/upscale_analysis.h"

#include "core/log.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

void SourceAnalysis::start(const DecodedFrame& frame, const gpu::Tensor& rgb) {
  if (!possible_ || !setup_.live) return;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Finished analyses go to the scenes, in order; a refused analysis is dropped and the next one continues.
  // Its frame is missing from the scenes like a late one: the flash limiter learns it.
  while (!pending_.empty()) {
    auto taken = ops.frame_stats_take(pending_.front().ticket);
    if (!taken) {
      setup_.live->scenes().missed(pending_.front().pts_us);
      pending_.erase(pending_.begin());
      continue;
    }
    if (!*taken) break;
    useful_area_ = ((*taken)->right - (*taken)->left) * ((*taken)->bottom - (*taken)->top);
    setup_.live->scenes().push(pending_.front().pts_us, **taken, pending_.front().transfer);
    pending_.erase(pending_.begin());
  }
  // Two readbacks are still waiting: the oldest is abandoned. Its frame is missing from the scenes; the flash
  // limiter learns it, otherwise a lost bright frame would erase two transitions.
  if (pending_.size() >= gpu::kPendingReadbacks) {
    setup_.live->scenes().missed(pending_.front().pts_us);
    if (dropped_++ == 0)
      log_channel("gpu")->info(
          "frame analysis: a late readback abandoned (the next ones are "
          "no longer logged)");
    pending_.erase(pending_.begin());
  }
  const kernels::FrameTransfer transfer = frame.color.transfer == Transfer::Pq ? kernels::FrameTransfer::Pq
                                          : frame.color.transfer == Transfer::Hlg
                                              ? kernels::FrameTransfer::Hlg
                                              : kernels::FrameTransfer::Sdr;
  auto ticket = ops.frame_stats_start(rgb, transfer);
  if (!ticket) {
    possible_ = false;
    pending_.clear();
    return;
  }
  pending_.push_back({.ticket = *ticket, .pts_us = frame.pts_us, .transfer = transfer});
}

}  // namespace kirari::app::play
