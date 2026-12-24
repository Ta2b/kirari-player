// A convolution of GMFlow's backbone on the card: its kernel, its weights and its launches, an image at a
// time (backbone_units.cu). Without std::expected, because nvcc reads this header in C++20.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "onnx/gmflow_backbone.h"

namespace kirari::gpu::cuda::gmflow_backbone {

struct Size {
  int height = 0, width = 0, channels = 0;
};

// What surrounds the convolution in the plan.
struct Use {
  Size in, out;
  int stride = 1;
  bool normalized = false;  // its input goes through an InstanceNorm then a Relu
  bool summed = false;      // its output goes through an InstanceNorm
};

struct Card {
  int sms = 1;
  bool resident = false;  // it runs the resident Winograd (kernels/conv/net.h)
};

class Unit {
 public:
  virtual ~Unit() = default;
  // How many blocks leave their part of the sums.
  virtual int parts() const = 0;
  // in, out: NHWC FP16; for the 7 × 7, in is the three planes of the image. stats: of the input, (mean,
  // inverse of the deviation) per channel, if normalized. sums: [parts()][Σx, Σx²][outputs], if summed.
  virtual void launch(cudaStream_t stream, const __half* in, const float2* stats, __half* out,
                      float* sums) const = 0;
};

// The end of a residual block and the two convolutions of stride 2 that alone read it, in one launch
// (backbone_down.cuh).
class Down {
 public:
  struct Output {
    __half* to = nullptr;
    float* sums = nullptr;  // [parts()][Σx, Σx²][outputs]
  };
  virtual ~Down() = default;
  virtual int parts() const = 0;
  // skip: a sum of rectified values; in: normalized by its statistics, rectified, then added to it.
  virtual void launch(cudaStream_t stream, const __half* skip, const __half* in, const float2* in_stats,
                      Output wide, Output narrow) const = 0;
};

// Null, with an empty error, if the kernel is not that of these convolutions, of kernels 3 and 1, or of this
// card.
std::unique_ptr<Down> make_down(const onnx::GmflowConv& wide, const onnx::GmflowConv& narrow, const Size& in,
                                const Size& out, const Card& card, std::string& error);

// Null, and error filled, if no kernel does it or on a CUDA error.
std::unique_ptr<Unit> make_unit(const onnx::GmflowBackbone& backbone, const onnx::GmflowConv& conv,
                                const Use& use, const Card& card, std::string& error);

}  // namespace kirari::gpu::cuda::gmflow_backbone
