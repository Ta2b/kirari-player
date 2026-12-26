// Chain kernels run by a backend on its own tensors: the contract of kernels/spec.h, which the CPU reference
// of kernels/ref/ fixes for each port.
//
// Each operation is added to the backend queue, in the order of the calls and of the engines' enqueue(); none
// waits on the host. Image tensors are NCHW, batch 1: planar RGB 1 × 3 × h × w, in F16 or F32; an output
// tensor describes the memory written. A format or a size outside the contract returns a named refusal
// (FormatUnsupported, ShapeInvalid, FieldOutOfRange) before any submission, never a silent conversion.
//
// An operation that reads a DecodedFrame (ingest) keeps a copy of frame.data until its read is complete on
// the GPU, observed without a host wait at a later call, and all of them at the destruction of the backend:
// the caller can release its own on return, the frame only goes back to the decoder's pool after the read. A
// Vulkan image is read between begin_vulkan_access and end_vulkan_access (core/frame.h).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "core/frame.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/gpu_profile.h"
#include "gpu/tensor.h"
#include "kernels/spec.h"

namespace kirari::gpu {

class Engine;

// Ingestion of a decoded frame: which conversion, depending on the stage that reads it. Filter of the
// downscale fused into ingestion: box (Area), triangle (stretched bilinear), Mitchell-Netravali cubic (B, C)
// or Spline36 (radius 3), stretched to the scale of the downscale, in source codes.
enum class ReduceKind : std::uint8_t { Area, Triangle, Cubic, Spline36 };
struct Reduction {
  ReduceKind kind = ReduceKind::Area;
  float b = 0.0F;
  float c = 0.0F;
  friend bool operator==(const Reduction&, const Reduction&) = default;
};

struct IngestSpec {
  // Matrix, range and siting of the source, chroma through this filter. RIFE's input does not go through
  // here: rife_input and rife_pair build it from the chain's RGB tensors.
  kernels::Filter chroma = kernels::kChainChromaFilter;
  Reduction reduce;  // tensor smaller than the frame
  // Debands at ingestion, without a copy: only if debands_on_ingest(), ignored otherwise.
  bool deband = false;
};

// Motion estimated in the middle of a pair, out of the RIFE engine (kernels/spec/warp.h).
struct Motion {
  // 1 × 4 × fh × fw: f0x, f0y, f1x, f1y, in window pixels. Only the backend that wrote it reads it, in its
  // own layout: four planes under Vulkan, the four values of a point side by side under CUDA
  // (gpu/nvidia/kernels/warp/motion.cuh).
  Tensor flow;
  Tensor mask;           // 1 × 1 × fh × fw: weight of a, in [0, 1]
  kernels::Window area;  // the frame's window within the filled planes
  // The filter that reads a and b in the warp (kernels/spec/warp.h); the flow and the mask stay bilinear.
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;
  // Global motion (kernels/spec/warp_pan.h): translation of the pair estimated by the warp, except when
  // keeping poses; pan_lock setting of [interpolation].
  bool pan_lock = false;
  // Flow and mask estimated at the output instant (DistilDRBA, direct RIFE), read as they are at any instant:
  // the warp instant then only serves the global motion (kernels/spec/warp_pan.h).
  bool at_instant = false;
};

// Synchronization of a write into the ring (protocol of core/ring.h).
struct RingWrite {
  std::uint64_t wait_value = 0;    // SlotFree::semaphore_value; 0 on the first round
  std::uint64_t signal_value = 0;  // RingFrame::ready_value, odd, > wait_value
};

// An intermediate frame written directly into a ring slot, with the write_ring protocol: its kernels wait on
// wait_value, the slot is signalled at signal_value after them.
struct RingTarget {
  const RingSlotDesc* slot = nullptr;
  RingWrite sync;
};

// A YUV 4:2:0 frame with interleaved chroma in the backend's device memory: a frame of the encoder's pool
// that write_yuv fills (export through a CUDA sink). The luma has width × height samples, the chroma (width /
// 2) × (height / 2) CbCr pairs; addresses and pitches in bytes.
struct YuvTarget {
  std::uintptr_t luma = 0;
  std::uintptr_t chroma = 0;
  std::size_t luma_pitch = 0;
  std::size_t chroma_pitch = 0;
  int width = 0;  // even
  int height = 0;
  kernels::Format format = kernels::Format::P010;  // Nv12 or P010
  kernels::Matrix matrix = kernels::Matrix::Bt709;
  kernels::Range range = kernels::Range::Limited;
  kernels::Siting siting = kernels::kOutputSiting;  // the one the encoded stream declares
  kernels::Dither dither = kernels::Dither::Bayer8;
  // The frame finished on the GPU: the backend stores done_value into *done (release) from a host callback of
  // the stream, after the kernels; the caller reads it without blocking before handing over the frame. The
  // values of the same done increase; *done must live until the callback.
  std::atomic<std::uint64_t>* done = nullptr;
  std::uint64_t done_value = 0;
};

// Measurements of a pair of sources (kernels/spec/detect.h), read on the unfilled luma.
struct PairScores {
  SourceId left;
  SourceId right;
  double scene_score = 0.0;       // kernels::is_scene_cut(scene_score)
  std::uint32_t worst_block = 0;  // worst 16 × 16 block, in 1/256 of an 8-bit level
  bool identical = false;         // bit-identical luma: zero sum of differences
  // The difference of each 16 × 16 block, row by row, blocks_x per row, in the unit of worst_block: the SPAN
  // tiles see there what the scene map lets through (chain/run/upscale_tiles.h). Empty if the backend does
  // not read it back.
  std::vector<std::uint32_t> blocks;
  std::uint32_t blocks_x = 0;
};

// Measurements launched without waiting (scores_start, flow_max_start) and not yet read back, per kind.
inline constexpr std::size_t kPendingReadbacks = 2;

// Decoded frames that a backend keeps at most after ingest, while the GPU finishes reading them in place
// (CUDA with NVDEC): the decoder reserves as many surfaces for them.
inline constexpr int kMaxIngestHeldFrames = 12;

class KernelOps {
 public:
  virtual ~KernelOps() = default;

  // Decoded YUV (formats and ColorInfo of core/frame.h) → planar RGB of the same size, waited behind the
  // frame's ready_event / ready_value (kernels::ref::yuv_to_rgb).
  virtual std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                              const Tensor& rgb) = 0;

  // Separable resampling to the size of out (kernels::ref::resize). Area only downscales: an upscale by Area
  // is refused.
  virtual std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter,
                                                const Tensor& out) = 0;

  // RIFE output: the window of rife_geometry(w, h), w × h being the size of out (ref::rife_crop on RGB).
  virtual std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) = 0;

  // Backward warp and blend of a and b at instant t, 0 < t < 1 (ref::warp_blend_at); a, b and out have the
  // output size, the motion that of the RIFE window.
  virtual std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion,
                                                  float t, const Tensor& out) = 0;

  // RGB → RGBA16 UNORM of the slot (ref::to_rgba16), rgb having the size of the slot. The slot is imported at
  // the first call of its generation; another size or another format is refused. The first call of a newer
  // generation releases the imports of the previous ones, once their writes are complete on the GPU: a kept
  // import would hold on to the ring's memory.
  virtual std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                                  const RingWrite& sync) = 0;

  // The inverse of write_ring: the RGBA16 UNORM image of a slot (or of an image with the same protocol) into
  // rgb, of its size, each code c returned as c / 65535 and alpha ignored. Waits on wait_value (odd: the
  // image written), signals signal_value (wait_value + 1: the image read back, free). The grade before the
  // warp (chain/run/source_grade.h) reads back the source image graded off screen there.
  virtual std::expected<void, Refusal> read_ring(const RingSlotDesc& /*slot*/, const RingWrite& /*sync*/,
                                                 const Tensor& /*rgb*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "read_ring: missing from this backend"});
  }

  // The operations that follow have a default that refuses by name: a backend that does not have them leaves
  // them.
  //
  // RIFE input from two RGB frames already ingested, of the same size w × h: the 11 planes of
  // kernels/spec/rife.h (7 for a v2 model, depending on input) in rife_geometry(w, h), studio black around,
  // instant t (0 < t < 1).
  virtual std::expected<void, Refusal> rife_input(const Tensor& /*a*/, const Tensor& /*b*/, float /*t*/,
                                                  const Tensor& /*input*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_input: missing from this backend"});
  }
  // Only the instant of the RIFE input already filled by rife_input for the same pair (frames and grids
  // unchanged): the other instants of a pair without rewriting its frames.
  virtual std::expected<void, Refusal> rife_time(const Tensor& /*input*/, float /*t*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_time: missing from this backend"});
  }
  // rife_input of a new pair into an input already filled once by rife_input: only the frames and the
  // instant, the grid (planes 7 to 10, constant for a given size) stays.
  virtual std::expected<void, Refusal> rife_pair(const Tensor& /*a*/, const Tensor& /*b*/, float /*t*/,
                                                 const Tensor& /*input*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_pair: missing from this backend"});
  }
  // rife_input for the engines that give a motion and read the frames where they are: of the input, only the
  // instant is written, for a first pair as for the others. a and b keep their pixels until the last enqueue
  // that takes this input for them. Another engine refuses such an input.
  virtual std::expected<void, Refusal> rife_frames(const Tensor& /*a*/, const Tensor& /*b*/, float /*t*/,
                                                   const Tensor& /*input*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_frames: missing from this backend"});
  }
  // Measurements of the pair a, b (RGB of the same size, BT.709 luma taken from the RGB), returned at once at
  // the cost of a host wait, to decide on RIFE before launching it. left and right are zero. Outside the
  // tickets of scores_start: it makes none of them stale.
  virtual std::expected<PairScores, Refusal> scores_now(const Tensor& /*a*/, const Tensor& /*b*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "scores_now: missing from this backend"});
  }
  // scores_now in two steps: scores_start queues the measurement without waiting and returns a ticket;
  // scores_take waits for the end of this measurement only, not for the work queued behind it. A ticket is
  // valid until kPendingReadbacks scores_start further on; once stale, it is refused.
  virtual std::expected<std::uint64_t, Refusal> scores_start(const Tensor& /*a*/, const Tensor& /*b*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "scores_start: missing from this backend"});
  }
  virtual std::expected<PairScores, Refusal> scores_take(std::uint64_t /*ticket*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "scores_take: missing from this backend"});
  }
  // Largest |displacement| of the motion in its window, in window pixels, returned at once at the cost of a
  // host wait (ref::flow_max): decides whether one RIFE pass serves the whole pair.
  virtual std::expected<float, Refusal> flow_max_now(const Motion& /*motion*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "flow_max_now: missing from this backend"});
  }
  // flow_max_now in two steps, like scores_start and scores_take.
  virtual std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& /*motion*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "flow_max_start: missing from this backend"});
  }
  virtual std::expected<float, Refusal> flow_max_take(std::uint64_t /*ticket*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "flow_max_take: missing from this backend"});
  }
  // Keep poses (kernels/spec/poses.h): warp_blend at the set instant of each pixel, from the motion in the
  // middle of the previous pair (same planes, same window); previous null: the previous pair was held. motion
  // is that of the middle of the pair (ref::warp_blend_poses).
  virtual std::expected<void, Refusal> warp_blend_poses(const Tensor& /*a*/, const Tensor& /*b*/,
                                                        const Motion& /*motion*/, const Motion* /*previous*/,
                                                        float /*t*/, const Tensor& /*out*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "warp_blend_poses: missing from this backend"});
  }
  // The same, with the frame written directly into the slot: the RGBA16 code that write_ring would write from
  // out, bit for bit, without the tensor or its read-back. a, b and high_a have the size of the slot.
  // BackendCaps::ring_targets says the backend has them; otherwise, refused.
  virtual std::expected<void, Refusal> warp_blend_ring(const Tensor& /*a*/, const Tensor& /*b*/,
                                                       const Motion& /*motion*/, float /*t*/,
                                                       const RingTarget& /*target*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "warp_blend_ring: missing from this backend"});
  }
  virtual std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& /*a*/, const Tensor& /*b*/,
                                                             const Motion& /*motion*/,
                                                             const Motion* /*previous*/, float /*t*/,
                                                             const RingTarget& /*target*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "warp_blend_poses_ring: missing from this backend"});
  }
  // The RGB tensor, of the target's size, as YUV into the target (ref rgb_to_yuv with the target's dithering
  // and siting); the codes within kernels::tolerance::kCode of the reference. Then *done receives done_value.
  // BackendCaps::yuv_targets says the backend has it; otherwise, refused.
  virtual std::expected<void, Refusal> write_yuv(const Tensor& /*rgb*/, const YuvTarget& /*target*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "write_yuv: missing from this backend"});
  }
  // Debands in place the FP16 RGB image 1 × 3 × h × w of a source, at its size, before SPAN: the grain-free
  // debanding that the screen otherwise applied before the grade, on the upscaled image. FormatUnsupported:
  // the screen keeps its own.
  virtual std::expected<void, Refusal> deband(const Tensor& /*rgb*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "deband: missing from this backend"});
  }
  // True if ingest() debands itself when IngestSpec::deband is set (same result as deband()).
  virtual bool debands_on_ingest() const { return false; }
  // GMFSS Fortuna Union (kernels/spec/gmfss.h). Input of the "pair" graph from two ingested RGB frames of the
  // same size w × h: a then b (kGmfssFramePlanes planes) in rife_geometry(w, h) of the size of frames, the
  // edge copying the nearest pixel of the frame. BackendCaps::gmfss says the backend has it.
  virtual std::expected<void, Refusal> gmfss_frames(const Tensor& /*a*/, const Tensor& /*b*/,
                                                    const Tensor& /*frames*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "gmfss_frames: missing from this backend"});
  }
  // The splats of one instant (GMFSS's eight: the frame and the level-1 features, levels 2 and 3, two sides)
  // in a single pass, then each element of time (FP16, the "time" input of the fusion) set to t. Each job
  // follows ref::soft_splat: source, C planes h × w, pushed to instant s of [0, 1] by motion
  // (kGmfssMotionChannels planes fx, fy, z of the same size, given for t = 1), into out (C planes, possibly a
  // slice of a larger tensor). At the first refusal, the outputs are undefined. time without memory (handle
  // 0): nothing is filled. Only for a fusion that reads them (Engine::next_instant).
  struct SplatJob {
    Tensor source;
    Tensor motion;
    float s = 0.5F;
    Tensor out;
  };
  virtual std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> /*jobs*/,
                                                       const Tensor& /*time*/, float /*t*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "soft_splat: missing from this backend"});
  }
  // Keep poses on GMFSS (kernels/spec/gmfss_poses.h), once per pair: into ratios (kGmfssRatioPlanes planes at
  // level 1), from motion1_1 of the previous pair, without memory (handle 0) if it was held, and motion0_1,
  // motion1_1 of this one (ref::gmfss_pose_ratios). All in FP16.
  virtual std::expected<void, Refusal> gmfss_pose_ratios(const Tensor& /*before*/, const Tensor& /*from_a*/,
                                                         const Tensor& /*from_b*/, const Tensor& /*ratios*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "gmfss_pose_ratios: missing from this backend"});
  }
  // Then at each instant t of ]0, 1[, before its splats: the motions of the pair scaled by its ratios, each
  // into another tensor of its shape (ref::gmfss_pose_motion), at most kMaxPosedMotions.
  static constexpr std::size_t kMaxPosedMotions = 6;
  struct PosedMotion {
    int side = 0;
    Tensor motion;
    Tensor out;
  };
  virtual std::expected<void, Refusal> gmfss_pose_motions(const Tensor& /*ratios*/,
                                                          std::span<const PosedMotion> /*motions*/,
                                                          float /*t*/) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "gmfss_pose_motions: missing from this backend"});
  }
  // Device memory, used and total, in bytes, for the statistics; callable from any thread. Nothing if the
  // backend cannot read it.
  struct DeviceMemory {
    std::uint64_t used = 0;
    std::uint64_t total = 0;
  };
  virtual std::optional<DeviceMemory> device_memory() { return std::nullopt; }
  // The analysis of an RGB frame for the grade (kernels/spec/frame_stats.h), launched without waiting on the
  // current lane; frame_stats_take reads it back when the GPU has finished it, never waiting for it (nullopt:
  // not yet). At most kPendingReadbacks analyses in flight: an overtaken ticket is stale (SequenceOrder).
  virtual std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& /*rgb*/,
                                                                  kernels::FrameTransfer /*transfer*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "frame_stats: missing from this backend"});
  }
  virtual std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(
      std::uint64_t /*ticket*/) {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "frame_stats: missing from this backend"});
  }
  // Does the device still respond? Each queue is polled without waiting for it; DeviceLost when the context
  // is lost. RingStage asks for it when a frame has been waiting for a slot for more than 200 ms.
  virtual std::expected<void, Refusal> health() { return {}; }
  // The GPU profile of the playback (gpu_profile.h): each stage measured since the opening, read back without
  // waiting. To ask for once the pipeline is drained. Empty: the backend measures nothing.
  virtual std::vector<GpuStageSummary> gpu_profile() { return {}; }
  // The YuvTarget::done signals placed in block (page-aligned, a multiple of pages), written by the GPU
  // itself instead of a host callback. False: the backend keeps the callback. unmap_fences waits for the
  // writes in flight and returns the block; to call before freeing it.
  virtual bool map_fences(std::span<std::byte> /*block*/) { return false; }
  virtual void unmap_fences(std::span<std::byte> /*block*/) {}
  // The verdict of the native kernels (app/play/engines/verdict_probes.h): the bytes of a dense tensor sent
  // from the host, or read back to it, at its exact size (dense_tensor_bytes); the call waits for the end of
  // the copy and of everything the current lane had in flight. Outside playback: nothing is measured here.
  virtual std::expected<void, Refusal> write_tensor(const Tensor& /*tensor*/,
                                                    std::span<const std::byte> /*bytes*/) {
    return refuse(RefusalCode::FormatUnsupported, "write_tensor: missing from this backend");
  }
  virtual std::expected<void, Refusal> read_tensor(const Tensor& /*tensor*/, std::span<std::byte> /*bytes*/) {
    return refuse(RefusalCode::FormatUnsupported, "read_tensor: missing from this backend");
  }
};

}  // namespace kirari::gpu
