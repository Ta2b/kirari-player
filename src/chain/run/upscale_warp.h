// The last step of an intermediate frame in the gpu stage (upscale_stage.h): the warp and the blend of its
// two sources by the estimated motion (kernels/spec/warp.h), shared by RIFE and DistilDRBA, into a tensor or
// directly into the ring slot.
#pragma once

#include <expected>

#include "chain/run/upscale_setup.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

// Where an intermediate frame goes: a tensor, or directly the ring slot (SlotWriter::direct).
struct Target {
  const gpu::Tensor* tensor = nullptr;
  const gpu::RingTarget* ring = nullptr;
};

// The two sources of an intermediate frame, at the size of its Target.
struct WarpSources {
  const gpu::Tensor& a;
  const gpu::Tensor& b;
};

// warp_blend and warp_blend_poses into out (KernelOps, or their _ring variants).
std::expected<void, Refusal> blend(const UpscaleSetup& setup, const WarpSources& from,
                                   const gpu::Motion& motion, float t, const Target& out);
std::expected<void, Refusal> blend_poses(const UpscaleSetup& setup, const WarpSources& from,
                                         const gpu::Motion& motion, const gpu::Motion* previous, float t,
                                         const Target& out);
// Copy of a frame of out's size (held side): the ring write, or a tensor copy.
std::expected<void, Refusal> copy_out(const UpscaleSetup& setup, const gpu::Tensor& image, const Target& out);

}  // namespace kirari::app::play
