// The passes of the native kernels' verdict (kernel_verdict.h): each network runs the verdict's frames
// through the calls the gpu stage makes in playback (chain/run/upscale_*.cpp), on any backend. The same pass
// runs on the chain's CUDA engine and on the Vulkan reference engine of the same model; the cross parity of
// the networks (tests/unit/backend_cuda/cross_parity_*.cpp) runs them too, so that what the player judges is
// what the parity measures on the card.
//
// SPAN goes through the playback path: enqueue_ring into a ring slot read back (the CUDA backend fuses the
// slot write into its last kernel), the ring write without an output tensor (intermediate frames), and the
// moving tiles (next_span_tiles) on a frame changed in its middle. The ingestion of a decoded frame, which
// every frame of playback goes through before the networks, has its own pass. RIFE runs two instants of a
// pair, the second with only its time changed (rife_time, next_times_only), then the next pair taken over
// (next_pair_follows, rife_frames for a motion, rife_pair for an image). DistilDRBA, TemporalFix and GMFSS
// run as their stage queues them.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "app/play/engines/kernel_verdict.h"
#include "core/frame.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/lanes.h"
#include "kernels/image.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// One image a pass returns. reference: the index of the reference pass's image it must match (the same index
// for the networks whose two sides run the same pass). clamped: read back from a ring slot (RGBA16 UNORM),
// to compare with the reference clamped to [0, 1]. floors: those of its network, or of the warp alone.
struct VerdictShot {
  std::string what;
  std::size_t reference = 0;
  TensorImage image;
  bool clamped = false;
  VerdictFloors floors;
};
using VerdictShots = std::vector<VerdictShot>;

// --- Tensors ---

std::expected<std::unique_ptr<gpu::TensorBuffer>, Refusal> verdict_tensor(
    gpu::Backend& backend, int channels, int width, int height, gpu::TensorType type = gpu::TensorType::F16);
// An RGB image into a 1 × 3 × h × w tensor, and back after all the work queued on each lane.
std::expected<void, Refusal> put_verdict_image(gpu::Backend& backend, const gpu::Tensor& tensor,
                                               const kernels::RgbImage& image);
std::expected<TensorImage, Refusal> take_verdict_image(gpu::Backend& backend, const gpu::Tensor& tensor);

// --- Ingestion ---

// KernelOps::ingest as playback makes it, on frames in host memory that the CUDA backend uploads then reads
// with the kernels of its NVDEC frames: verdict_image of width × height in 8-bit NV12, in P010 and in planar
// if the source is decoded so, of its matrix, range and siting (color), into an RGB tensor of out_width ×
// out_height (the reduction spec.reduce when smaller), with the chroma filter of spec. deband: the debanding
// before SPAN, fused into the ingestion where the backend can, otherwise after it (deband).
struct IngestProbe {
  int width = 0;
  int height = 0;
  ColorInfo color;
  int out_width = 0;
  int out_height = 0;
  gpu::IngestSpec spec;
  bool deband = false;
  // Judged too: the planar format of a source that NVDEC does not take (media::software_planar_format), which
  // goes through other branches of the kernel.
  std::optional<PixelFormat> planar = std::nullopt;
};
std::expected<VerdictShots, Refusal> ingest_verdict_pass(gpu::Backend& backend, const IngestProbe& probe);

// --- SPAN ---

// Runs input through engine (one input, one output of out_width × out_height, tensors of type) on backend
// with enqueue, and returns the output. Refusals: allocation, copy, enqueue, or a backend without host
// copies.
std::expected<TensorImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
                                                    const kernels::RgbImage& input, int out_width,
                                                    int out_height, gpu::TensorType type);

// The two inputs of SPAN's verdict at width × height: verdict_image, and the same with a disc drawn in its
// middle (the frame of the moving tiles).
std::vector<kernels::RgbImage> span_verdict_inputs(int width, int height);
// The reference: each input of span_verdict_inputs through enqueue, whole, in tensors of type.
std::expected<VerdictShots, Refusal> span_reference_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                         int width, int height, int factor,
                                                         gpu::TensorType type);
// Playback's calls on F16 tensors: with slot (a ring slot of the output size, fresh), enqueue_ring with and
// without the output tensor, then the moving tiles if the engine has a grid, each read back from the slot;
// without slot (no ring on this screen), enqueue and the moving tiles through the output tensor.
std::expected<VerdictShots, Refusal> span_playback_pass(gpu::Backend& backend, gpu::Engine& engine, int width,
                                                        int height, int factor, const RingSlotDesc* slot);

// --- Interpolation and stabilization ---

// The warp as playback reads it (chain/run/upscale_warp.h, blend): the filter of a and b (Catmull-Rom with
// cubic_warp). doubled: the motion warps SPAN's frames, twice the flow's size; without SPAN, that shot would
// only cost its 8K frames. slot: a ring slot of the frames' size, on the CUDA side only, which the warps of
// the global motion write like playback's intermediate frames (warp_blend_ring).
//
// The global motion (kernels/spec/warp_pan.h), always on with a motion variant, is judged apart: the
// networks' shots go without it, and the last ones warp a slow pan (verdict_slow_pan) along a motion given to
// both sides.
struct WarpPlay {
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;
  bool doubled = true;
  const RingSlotDesc* slot = nullptr;
};

// RIFE (fused, image or motion) at geometry, on frames of width × height: motion, the flow and mask warped
// and blended at the instant; otherwise the padded image cropped. planes: the input's planes. Motion adds
// playback's other warps, after the four instants: the poses from the middles of the two pairs (RIFE at ½,
// the warp at ⅓), the law from the middle on frames at twice the flow's size (play.doubled), and the global
// motion, from the middle and at the instant.
struct RifeProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
  int planes = kernels::kRifeInputChannels;
  bool motion = true;
  WarpPlay play;
  gpu::Lane lane = gpu::Lane::Interpolate;  // where the engine loaded and plays (played_lane)
};
std::expected<VerdictShots, Refusal> rife_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const RifeProbe& probe);

// DistilDRBA (pair01, pair12) at geometry, over four frames, an instant on each side of the middle; then the
// call that only changes the instant (rife_time, next_times_only) and, for motion, the frames at twice the
// flow's size (play.doubled) and the global motion.
struct DrbaProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
  bool motion = true;
  WarpPlay play;
  gpu::Lane lane = gpu::Lane::Interpolate;  // like RifeProbe's
};
std::expected<VerdictShots, Refusal> drba_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const DrbaProbe& probe);

// TemporalFix: the encoder on seven frames of width × height, then the window over them; packed_planes, the
// channels of an encoding (kernels::tfix_packed_planes, or onnx::feature_channels for the graph).
struct TfixProbe {
  int width = 0;
  int height = 0;
  int packed_planes = 0;
};
std::expected<VerdictShots, Refusal> tfix_verdict_pass(gpu::Backend& backend, gpu::Engine& encoder,
                                                       gpu::Engine& window, const TfixProbe& probe);

// GMFSS union: the pair graph on a pair of frames of width × height, then two instants of splats and fusion,
// the image cropped; then the next pair, which takes over the first one's features where the engine keeps
// them (next_gmfss_pair) and keeps its poses. geometry with kernels::kGmfssAlign.
struct GmfssProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
  gpu::Lane pair_lane = gpu::Lane::Pair;  // like RifeProbe's, for each of the two engines
  gpu::Lane fusion_lane = gpu::Lane::Interpolate;
};
std::expected<VerdictShots, Refusal> gmfss_verdict_pass(gpu::Backend& backend, gpu::Engine& pair,
                                                        gpu::Engine& fusion, const GmfssProbe& probe);

}  // namespace kirari::app::play
