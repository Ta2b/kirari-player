#include "chain/run/slot_writer.h"

#include <cstddef>
#include <format>
#include <span>

#include "core/log.h"

namespace kirari::app::play {

std::expected<void, Refusal> SlotWriter::open(bool warp_at_output) {
  const gpu::BackendCaps caps = setup_.backend->capabilities();
  if (yuv() && !caps.yuv_targets) {
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("gpu stage: backend {} does not write YUV for the encoder", caps.name));
  }
  ring_targets_ = caps.ring_targets && !yuv();
  direct_ = ring_targets_ && warp_at_output;
  if (direct_) log_channel("gpu")->info("intermediate frames written directly into the ring slot");
  if (!yuv()) return {};
  // The export: the signals of its YUV frames written by the GPU, if it can.
  log_channel("gpu")->info("frames written in YUV into the encoder's frames");
  const std::span<std::byte> block = setup_.yuv_slots->fence_block();
  fences_mapped_ = !block.empty() && setup_.backend->kernels()->map_fences(block);
  if (fences_mapped_) log_channel("gpu")->info("export signals written by the GPU, without a host callback");
  return {};
}

void SlotWriter::close() {
  if (fences_mapped_) setup_.backend->kernels()->unmap_fences(setup_.yuv_slots->fence_block());
  fences_mapped_ = false;
}

std::expected<void, Refusal> SlotWriter::write(const gpu::Tensor& image, std::uint32_t slot,
                                               const gpu::RingWrite& sync) const {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (yuv()) return ops.write_yuv(image, setup_.yuv_slots->target(slot, sync.signal_value));
  return ops.write_ring(image, setup_.slots[slot], sync);
}

}  // namespace kirari::app::play
