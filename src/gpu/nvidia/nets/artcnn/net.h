// Native ArtCNN (docs/cuda-kernels.md): the seven convolutions and the end of the RGB wrapper (DepthToSpace,
// upscaled colour, bounds) in one launch (nets/artcnn/stream.cuh), in f16. Input 1×3×H×W and output
// 1×3×2H×2W in FP16 NCHW, like the ONNX. Header without std::expected: it is read by nvcc in C++20;
// nets/artcnn/engine.cpp converts.
#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

// The layers as nets/artcnn/engine.cpp draws them from onnx::ArtcnnNative: the first reads the luma (1 → C);
// the next four have an activation; the sixth receives the output of the first; the last returns the four
// phases.
struct ArtcnnLayers {
  static constexpr int kCount = 7;
  std::array<RifeNativeConv, kCount> conv;
  std::array<float, 3> luma{};  // of R'G'B'; their sum is one
  float low = 0.F, high = 1.F;
};

class ArtcnnNet {
 public:
  virtual ~ArtcnnNet() = default;
  // Uploads the weights for a height × width frame. Nothing, and error filled, if the network is not one that
  // the kernel does (16 or 32 channels) or if an upload fails; failure: the CUDA error of the upload (video
  // memory full…), cudaSuccess for a network the kernel does not do.
  static std::unique_ptr<ArtcnnNet> create(const ArtcnnLayers& layers, int height, int width,
                                           std::string& error, cudaError_t& failure);
  // input: 3 × H × W FP16; output: 3 × 2H × 2W FP16 (device addresses), on stream.
  virtual cudaError_t launch(cudaStream_t stream, const void* input, void* output) const = 0;
};

}  // namespace kirari::gpu::cuda
