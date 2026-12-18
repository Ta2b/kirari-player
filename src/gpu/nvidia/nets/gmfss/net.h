// Sections: Fused native network; Pair native network; Native IFNet.
//
// The GridNet of the GMFSS Fortuna Union fusion through the kernels of kernels/conv/conv.cuh
// (docs/engines.md); the fusion's IFNet, native too (Native IFNet section), gives it its frame. The inputs
// are those of the fusion, in FP16 planes; the output, the three planes of the frame at twice the size,
// clamped to [0, 1]. Header without std::expected: it is read by nvcc in C++20.

#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/nets/gmfss/parts.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "onnx/gmfss_grid.h"
#include "onnx/gmfss_pair_grid.h"

// --- Fused native network ---

namespace kirari::gpu::cuda {

// The input planes: warped0_1..3 and warped1_1..3 (3 + 64, 128 and 192 planes at the size of the fusion, its
// half and its quarter), then the IFNet's frame (3 planes).
struct GmfssNativeInputs {
  std::array<const void*, 3> warped0{};
  std::array<const void*, 3> warped1{};
  const void* rife = nullptr;
  bool packed_features = false;  // the splats wrote the six slices of x1 to x3
};

// The pieces (GmfssNativeParts): row 0, row 1 and row 2 (the convolutions that write a tensor of that level:
// 64 channels at the size of the fusion, 128 at half, 192 at the quarter), then the tail (the convolution
// before the PixelShuffle, the PixelShuffle one and conv_last, the head).
class GmfssNativeNet : public GmfssNativeParts {
 public:
  // height × width: the size of the fusion (multiples of 32). The activations are placed once (two tensors
  // that live together do not overlap) in an area allocated here; each convolution takes its fixed shape for
  // the three sums, those set being f32 everywhere. Nothing, and error filled, if a convolution goes beyond
  // what the kernels do, or on a CUDA error (memory).
  static std::unique_ptr<GmfssNativeNet> create(const onnx::GmfssGrid& grid, int height, int width,
                                                cudaStream_t stream, std::string& error,
                                                bool features_c8 = false);
  // The network on stream: out receives 3 FP16 planes of 2·height × 2·width.
  virtual cudaError_t run(cudaStream_t stream, const GmfssNativeInputs& in, void* out) const = 0;
  // x1 to x3, with the channels of A then B in each pixel.
  virtual std::array<void*, 3> feature_inputs() const = 0;
  // The tail by bands (PixelShuffle then conv_last, grid.cuh), when the fixed plan allows it.
  virtual bool tail_ready() const = 0;
  virtual void use_tail(bool enabled) = 0;
};

}  // namespace kirari::gpu::cuda

// --- Pair native network ---

// GMFSS's native FeatureNet and MetricNet (docs/engines.md); GMFlow and the MetricNet's input are the "flow",
// native too (nets/gmflow, onnx/gmfss_pair_split.h). The inputs and outputs are those of the pair, in FP16
// planes, so that the splats and the fusion read them as before. Header without std::expected: it is read by
// nvcc in C++20.
//
// The features of a frame depend only on it: the engine can reuse the three outputs of a frame already passed
// through features() if the player has identified the same source.

namespace kirari::gpu::cuda {

// The FeatureNet outputs for a frame: feature_1 (64 planes at the size of the fusion), source_2 (128 planes
// at half) and source_3 (192 at the quarter).
struct GmfssPairFeatures {
  std::array<void*, onnx::kGmfssFeatureLevels> levels{};
};

// The motions motion{k}_{l} of the pair (3 planes: the flow, which the flow engine writes, then the metric,
// which metric() writes), stored at k · 3 + l - 1.
struct GmfssPairMotion {
  std::array<void*, 6> motion{};
};

// The pieces (GmfssNativeParts): the FeatureNet (0), whose head writes the three outputs, and the MetricNet
// (1), whose head is metric_out.
class GmfssPairNativeNet : public GmfssNativeParts {
 public:
  static constexpr int kFeatureNet = 0;
  static constexpr int kMetricNet = 1;
  // height × width: the size of the fusion (multiples of 32), the frames being at twice that. One area for
  // both networks, which run one after the other on the same stream; each convolution takes its fixed shape
  // for the three sums, those set being f32 everywhere. Nothing, and error filled, if a convolution goes
  // beyond what the kernels do, or on a CUDA error (memory).
  static std::unique_ptr<GmfssPairNativeNet> create(const onnx::GmfssPairNets& nets, int height, int width,
                                                    cudaStream_t stream, std::string& error);
  // The FeatureNet of a frame: three FP16 planes of 2·height × 2·width (frames, or frames + 3 planes for the
  // second frame).
  virtual cudaError_t features(cudaStream_t stream, const void* image,
                               const GmfssPairFeatures& out) const = 0;
  // The MetricNet: in, the 14 planes of height × width that the flow engine returns; the metric, tanh × 10,
  // goes to the third plane of the six motions, halved (2 × 2 mean) and quartered (mean of the four centre
  // pixels of each 4 × 4) like the pair's linear Resize.
  virtual cudaError_t metric(cudaStream_t stream, const void* in, const GmfssPairMotion& motion) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Native IFNet ---

namespace kirari::gpu::cuda {

// IFNet of the GMFSS fusion. A/B inputs and output in three FP16 planes, scalar FP16 instant.
class GmfssIfnetNative {
 public:
  virtual ~GmfssIfnetNative() = default;
  static std::unique_ptr<GmfssIfnetNative> create(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                  int width, cudaStream_t stream, std::string& error);
  virtual cudaError_t run(cudaStream_t stream, const void* a, const void* b, const void* time,
                          void* out) const = 0;
};

}  // namespace kirari::gpu::cuda
