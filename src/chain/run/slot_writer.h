// Where the gpu stage (upscale_stage.h) writes its outputs: render's ring slot, or the encoder's YUV frame
// behind it (upscale_slots.h).
#pragma once

#include <cstdint>
#include <expected>

#include "chain/run/upscale_setup.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class SlotWriter {
 public:
  explicit SlotWriter(const UpscaleSetup& setup) : setup_(setup) {}
  // Before the first write. warp_at_output: the warp's output is a frame of the slot's size. Refusal: YUV
  // slots and a backend that does not write YUV.
  std::expected<void, Refusal> open(bool warp_at_output);
  // After the last one.
  void close();

  // The warp and the composition write the intermediate frame directly into the slot
  // (BackendCaps::ring_targets): after SPAN, or without SPAN through the motion variant.
  bool direct() const { return direct_; }
  // An engine can write the slot itself (Backend::enqueue_ring): read once, each frame asks.
  bool ring_targets() const { return ring_targets_; }
  bool yuv() const { return setup_.yuv_slots != nullptr; }
  gpu::RingTarget target(std::uint32_t slot, const gpu::RingWrite& sync) const {
    return gpu::RingTarget{.slot = &setup_.slots[slot], .sync = sync};
  }
  // The write of a frame at the slot's size.
  std::expected<void, Refusal> write(const gpu::Tensor& image, std::uint32_t slot,
                                     const gpu::RingWrite& sync) const;

 private:
  const UpscaleSetup& setup_;
  bool ring_targets_ = false;
  bool direct_ = false;
  bool fences_mapped_ = false;  // the export's signals written by the GPU (KernelOps::map_fences)
};

}  // namespace kirari::app::play
