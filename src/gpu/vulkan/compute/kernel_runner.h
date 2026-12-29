// GLSL kernels of kernels/spec.h recorded in a Recorder: each call checks its views, prepares its tables,
// then adds its dispatches (barriers included). Nothing runs before the recording is submitted, which can
// then be replayed without recomputing anything. Common refusals: InputMismatch (size, format or layout
// outside the contract), FieldOutOfRange (instant, peak or black outside their range), FeatureUnavailable
// (float16 without 16-bit storage), those of the Recorder and of the pipeline cache.
#pragma once

#include <cstdint>
#include <span>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/weights.h"
#include "kernels/spec/color.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/resample.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {

class KernelRunner {
 public:
  // f16_math: float16 computed at full speed, which the device's features alone do not say (GeForce GTX 10).
  KernelRunner(const VkContext& context, PipelineCache& pipelines, bool f16_math = true)
      : context_(&context), pipelines_(&pipelines), f16_math_(f16_math) {}

  // YUV → 3-plane RGB tensor of the same dimensions (ref yuv_to_rgb): 4:2:0 chroma resampled by chroma, from
  // the siting of color.
  Done ingest(Recorder& recorder, const YuvView& src, const ColorSpec& color, const TensorView& dst,
              kernels::Filter chroma = kernels::kChainChromaFilter);
  // The same ingestion from the planes of a decoded frame read in place (kernels_planes.cpp): same results as
  // from its packed copy. The planes are read in VK_IMAGE_LAYOUT_GENERAL.
  Done ingest(Recorder& recorder, const YuvPlanes& src, const ColorSpec& color, const TensorView& dst,
              kernels::Filter chroma = kernels::kChainChromaFilter);

  // Separable resampling of a tensor (ref resize): even dimensions in [2, 16384].
  Done resize(Recorder& recorder, const TensorView& src, const TensorView& dst, kernels::Filter filter);
  // The same pass with the caller's tables (wx: widths, wy: heights), for example those of the downscale
  // fused into ingestion; tables of other dimensions are refused.
  Done resize(Recorder& recorder, const TensorView& src, const TensorView& dst, const WeightTable& wx,
              const WeightTable& wy);

  // Crop of the window of rife_geometry(dst) from a padded output (ref rife_crop).
  Done rife_crop(Recorder& recorder, const TensorView& padded, const TensorView& dst);
  // Constant planes 6 to 10 of RIFE's input tensor (11 planes pw × ph), t in [0, 1].
  Done rife_constants(Recorder& recorder, const TensorView& input, float t);
  // Plane 6 alone, at instant t in ]0, 1[: the next instant of an input already filled, the frames and the
  // grid left as they are. whole false: its first values alone, for the engines that read no other.
  //
  // The instant of these kernels and of warp_blend is a parameter word of the recording
  // (Recorder::parameter), in the order of their calls: the backend rewrites it to replay the recording at
  // another instant.
  Done rife_time(Recorder& recorder, const TensorView& input, float t, bool whole = true);

  // a and b warped by the motion and blended at instant t in ]0, 1[ (ref warp_blend_at; t = 1/2: warp_blend).
  // All tensors of the same precision. poses.keep: the instant of each pixel set from poses.previous (ref
  // warp_blend_poses).
  Done warp_blend(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion,
                  float t, const TensorView& dst, const PoseView& poses = {});
  // The same, written into the ring slot through its R16G16B16A16_UNORM storage view
  // (VK_IMAGE_LAYOUT_GENERAL, of a's size): the codes that ring_store would write from warp_blend's tensor,
  // bit for bit.
  Done warp_blend_ring(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion,
                       float t, VkImageView slot, const PoseView& poses = {});
  // An RGB tensor into a slot of its size through the same view (ref to_rgba16), and back, alpha ignored
  // (kernels_ring.cpp).
  Done ring_store(Recorder& recorder, const TensorView& rgb, VkImageView slot);
  Done ring_load(Recorder& recorder, VkImageView slot, const TensorView& rgb);

  // Extensions of the vertical slice (gpu/kernel_ops.h), on RGB tensors already ingested.
  //
  // Planes 0 to 5 of RIFE's input: a and b (w × h) in the window of rife_geometry(w, h) of input (planes
  // planes: 11 for RIFE, of which planes 6 to 10 stay with rife_constants), black around, or the nearest
  // pixel of the frame if replicate (the input of the GMFSS pair).
  Done rife_frames(Recorder& recorder, const TensorView& a, const TensorView& b, const TensorView& input,
                   float black, std::uint32_t planes = kernels::kRifeInputChannels, bool replicate = false);
  // One of these images alone, into planes (3 of them).
  Done rife_frame(Recorder& recorder, const TensorView& frame, const TensorView& planes, float black);
  // GMFSS Fortuna Union (kernels_gmfss.cpp, kernels/spec/gmfss.h). The softmax splatting of source by motion
  // (3 planes fx, fy, z of the same size, for t = 1) at instant s in [0, 1], into out (the planes of source,
  // possibly a slice of a larger tensor): sums (at least splat_sums_bytes) reset, the atomic sums, then the
  // normalization. s is a parameter word.
  Done soft_splat(Recorder& recorder, const TensorView& source, const TensorView& motion, float s,
                  const TensorView& out, const BufferView& sums);
  // The "time" input of the fusion: each element of time at t in [0, 1], a parameter word.
  Done gmfss_time(Recorder& recorder, const TensorView& time, float t);
  // Keep poses on GMFSS (kernels_gmfss_poses.cpp, kernels/spec/gmfss_poses.h): the ratios of a pair, before
  // null after a held one; then a motion of side scaled for instant t in ]0, 1[, two parameter words.
  Done gmfss_pose_ratios(Recorder& recorder, const TensorView* before, const TensorView& from_a,
                         const TensorView& from_b, const TensorView& ratios);
  Done gmfss_pose_motion(Recorder& recorder, const TensorView& ratios, const TensorView& motion, int side,
                         float t, const TensorView& out);
  // Bytes of the soft_splat sums for a source of planes planes w × h: its planes and the weights, in float.
  static VkDeviceSize splat_sums_bytes(std::uint32_t width, std::uint32_t height, std::uint32_t planes);
  // Differences of the luma taken from the RGB with the source's coefficients k, per 16 × 16 block
  // (kernels/spec/detect.h): sums receives the sum of each block (block_count floats), worst[0] the worst
  // block in 1/256 of a level (levels steps between black and white), reset at each execution.
  Done rgb_pair_diff(Recorder& recorder, const TensorView& a, const TensorView& b, const BufferView& sums,
                     const BufferView& worst, float levels, kernels::Coefficients k);
  // Largest |displacement| of the motion within its window, as float bits in result[0].
  Done flow_max(Recorder& recorder, const MotionView& motion, const BufferView& result);
  // The analysis of an RGB frame for the grade (kernels/spec/frame_stats.h): counts receives FrameCounts.
  Done frame_stats(Recorder& recorder, const TensorView& rgb, kernels::FrameTransfer transfer,
                   const BufferView& counts);
  // The debanding of the source before SPAN, in place (ref::deband, up to the offset of ref/deband.h): two
  // passes through a work buffer of the recording.
  Done deband(Recorder& recorder, const TensorView& rgb);
  // The same debanding of in into out, of the same shape and precision, in one pass (the ingestion that
  // debands, KernelOps::debands_on_ingest).
  Done deband_into(Recorder& recorder, const TensorView& in, const TensorView& out);

  // 16 × 16 blocks of the pair measurement (rgb_pair_diff), truncated at the edges.
  static std::uint32_t block_count(std::uint32_t width, std::uint32_t height);

 private:
  // rife_constants on its first planes planes: 11, or 7 for the instant alone; whole: every row and column.
  Done rife_constant_planes(Recorder& recorder, const TensorView& input, float t, std::uint32_t planes,
                            bool whole = true);
  // rife_frames, or rife_frame if b is null, once checked.
  Done rife_images(Recorder& recorder, const TensorView& a, const TensorView* b, const TensorView& input,
                   float black, bool replicate);
  // warp_blend to dst, or to the slot when dst is null.
  Done warp(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion, float t,
            const TensorView* dst, VkImageView slot, const PoseView& poses);

  const VkContext* context_;
  PipelineCache* pipelines_;
  bool f16_math_;
};

}  // namespace kirari::gpu::vk
