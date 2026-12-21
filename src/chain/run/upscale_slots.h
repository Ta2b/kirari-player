// The slots of the export through a CUDA sink, next to the gpu stage (upscale_stage.h) that includes them.
#pragma once

#include <cstdint>
#include <span>

#include "gpu/kernel_ops.h"

namespace kirari::app::play {

// The slots of the export through a CUDA sink (export_sink.h): each slot is an encoder frame, which
// write_slot fills in YUV (KernelOps::write_yuv) instead of the ring; done_value is the value the ring slot
// would have signaled (RingFrame::ready_value). Called from the gpu thread.
class YuvSlots {
 public:
  virtual ~YuvSlots() = default;
  virtual gpu::YuvTarget target(std::uint32_t slot, std::uint64_t done_value) const = 0;
  // The block that holds the targets' done signals, page-aligned and a multiple of pages, so that the backend
  // writes into it from the GPU (KernelOps::map_fences); empty: host callbacks.
  virtual std::span<std::byte> fence_block() const { return {}; }
};

}  // namespace kirari::app::play
