// Native ArtCNN (docs/engines.md): ArtCNN's seven convolutions through the common engine of the native
// convolutions (kernels/conv), then the end of its RGB wrapper (DepthToSpace, upscaled colour, bounds) in one
// kernel. Activations in FP16 per pixel, sums in f32. Input 1×3×H×W and output 1×3×2H×2W in FP16 NCHW, like
// the ONNX. Header without std::expected: it is read by nvcc in C++20; nets/artcnn/engine.cpp converts.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

// The layers as the kernels take them (nets/artcnn/engine.cpp draws them from onnx::ArtcnnNative): the first
// reads the three R'G'B' planes, the luma folded into its weights (3 → C); the next four have their Relu
// (slope); the sixth receives the output of the first; the last returns the four phases.
struct ArtcnnLayers {
  static constexpr int kCount = 7;
  std::array<RifeNativeConv, kCount> conv;
  std::array<float, 3> luma{};
  float low = 0.F, high = 1.F;
};

class ArtcnnNet {
 public:
  virtual ~ArtcnnNet() = default;
  // Uploads the weights for a height × width frame. Nothing, and error filled, if a layer goes beyond what
  // the kernels do (channels not multiples of 16) or if an upload fails; failure: the CUDA error of the
  // upload (video memory full…), cudaSuccess for a layer the kernels do not do.
  static std::unique_ptr<ArtcnnNet> create(const ArtcnnLayers& layers, int height, int width,
                                           std::string& error, cudaError_t& failure);
  // Bytes of the work area (activations between the layers), to be provided aligned on 256 bytes.
  virtual std::int64_t workspace_bytes() const = 0;
  // input: 3 × H × W FP16; output: 3 × 2H × 2W FP16 (device addresses), on stream.
  virtual cudaError_t launch(cudaStream_t stream, const void* input, void* output, void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda
