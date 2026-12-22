#include "chain/run/upscale_warp.h"

#include "kernels/spec/resample.h"

namespace kirari::app::play {

std::expected<void, Refusal> blend(const UpscaleSetup& setup, const WarpSources& from,
                                   const gpu::Motion& motion, float t, const Target& out) {
  gpu::KernelOps& ops = *setup.backend->kernels();
  gpu::Motion read = motion;
  read.warp = setup.warp;
  read.pan_lock = setup.pan_lock;
  if (out.ring != nullptr) return ops.warp_blend_ring(from.a, from.b, read, t, *out.ring);
  return ops.warp_blend(from.a, from.b, read, t, *out.tensor);
}

std::expected<void, Refusal> blend_poses(const UpscaleSetup& setup, const WarpSources& from,
                                         const gpu::Motion& motion, const gpu::Motion* previous, float t,
                                         const Target& out) {
  gpu::KernelOps& ops = *setup.backend->kernels();
  gpu::Motion read = motion;
  read.warp = setup.warp;
  if (out.ring != nullptr) return ops.warp_blend_poses_ring(from.a, from.b, read, previous, t, *out.ring);
  return ops.warp_blend_poses(from.a, from.b, read, previous, t, *out.tensor);
}

std::expected<void, Refusal> copy_out(const UpscaleSetup& setup, const gpu::Tensor& image,
                                      const Target& out) {
  gpu::KernelOps& ops = *setup.backend->kernels();
  if (out.ring != nullptr) return ops.write_ring(image, *out.ring->slot, out.ring->sync);
  return ops.resample(image, kernels::Filter::Area, *out.tensor);
}

}  // namespace kirari::app::play
