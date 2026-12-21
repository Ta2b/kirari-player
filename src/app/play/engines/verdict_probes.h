// The passes of the native kernels' verdict (kernel_verdict.h): each network runs the verdict's frames
// through the calls the gpu stage makes in playback (chain/run/upscale_*.cpp), on any backend. The same pass
// runs on the chain's CUDA engine and on the Vulkan reference engine of the same model; the cross parity of
// the networks (tests/unit/backend_cuda/cross_parity_*.cpp) runs them too, so that what the player judges is
// what the parity measures on the card.
//
// SPAN goes through the playback path: enqueue_ring into a ring slot read back (the CUDA backend fuses the
// slot write into its last kernel), the ring write without an output tensor (intermediate frames), and the
// moving tiles (next_span_tiles) on a frame changed in its middle. RIFE runs two instants of a pair, the
// second with only its time changed (rife_time, next_times_only), then the next pair taken over
// (next_pair_follows, rife_pair). DistilDRBA, TemporalFix and GMFSS run as their stage queues them.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "core/ring.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "kernels/image.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// One image a pass returns. reference: the index of the reference pass's image it must match (the same index
// for the networks whose two sides run the same pass). clamped: read back from a ring slot (RGBA16 UNORM),
// to compare with the reference clamped to [0, 1].
struct VerdictShot {
  std::string what;
  std::size_t reference = 0;
  kernels::RgbImage image;
  bool clamped = false;
};
using VerdictShots = std::vector<VerdictShot>;

// --- Tensors ---

std::expected<std::unique_ptr<gpu::TensorBuffer>, Refusal> verdict_tensor(
    gpu::Backend& backend, int channels, int width, int height, gpu::TensorType type = gpu::TensorType::F16);
// An RGB image into a 1 × 3 × h × w tensor, and back after all the work queued on each lane.
std::expected<void, Refusal> put_verdict_image(gpu::Backend& backend, const gpu::Tensor& tensor,
                                               const kernels::RgbImage& image);
std::expected<kernels::RgbImage, Refusal> take_verdict_image(gpu::Backend& backend,
                                                             const gpu::Tensor& tensor);

// --- SPAN ---

// Runs input through engine (one input, one output of out_width × out_height, tensors of type) on backend
// with enqueue, and returns the output. Refusals: allocation, copy, enqueue, or a backend without host
// copies.
std::expected<kernels::RgbImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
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

// RIFE (fused, image or motion) at geometry, on frames of width × height: motion, the flow and mask warped
// and blended at the instant; otherwise the padded image cropped. planes: the input's planes.
struct RifeProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
  int planes = kernels::kRifeInputChannels;
  bool motion = true;
};
std::expected<VerdictShots, Refusal> rife_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const RifeProbe& probe);

// DistilDRBA (pair01, pair12) at geometry, over four frames, an instant on each side of the middle.
struct DrbaProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
  bool motion = true;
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
// the image cropped; geometry with kernels::kGmfssAlign.
struct GmfssProbe {
  kernels::RifeGeometry geometry;
  int width = 0;
  int height = 0;
};
std::expected<VerdictShots, Refusal> gmfss_verdict_pass(gpu::Backend& backend, gpu::Engine& pair,
                                                        gpu::Engine& fusion, const GmfssProbe& probe);

}  // namespace kirari::app::play
