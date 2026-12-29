// The parts of native GMFlow (docs/cuda-kernels.md), chained for the pair's flow by pair_flow_net.h. Without
// std::expected, because nvcc reads this header in C++20.
//
// Sections: Backbone; Convex upsampling; Global matching; Propagation; Transformer.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/bands.h"
#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_backbone.h"
#include "onnx/gmflow_mlp_plan.h"
#include "onnx/gmflow_propagation_plan.h"
#include "onnx/gmflow_upsampler.h"

// --- Backbone ---

// The CNN backbone of native GMFlow (docs/cuda-kernels.md): the plan of onnx/gmflow_backbone.h run to the
// letter by the convolutions of nets/gmflow/backbone_units.h, on GMFlow's two frames one after the other. The
// trident reuses the quarter convolution when both branches share exactly the same weights. Without
// std::expected, because nvcc reads this header in C++20.

namespace kirari::gpu::cuda {

// The two outputs, 128 NHWC FP16 features per pixel: the stride-1 trident at the quarter (2 × height/4 ×
// width/4 × 128) and the stride-2 one at the eighth (2 × height/8 × width/8 × 128), without the position.
struct GmflowFeatures {
  void* quarter = nullptr;
  void* eighth = nullptr;
  bool quarter_swapped = false;      // quarter only, physical order B, A if true
  bool eighth_from_quarter = false;  // the consumer will read the even centres of the quarter directly
};

class GmflowBackboneNet {
 public:
  virtual ~GmflowBackboneNet() = default;
  // height × width: the size of GMFlow's frames (half the pair for the full flow, its quarter for the half
  // flow), multiples of 32. The tensors are placed once in an area allocated here (two that live together do
  // not overlap). direct: the kernels of an RTX 20, whatever the card. Nothing, and error filled, if the plan
  // goes beyond what the kernels do, or if memory runs out.
  static std::unique_ptr<GmflowBackboneNet> create(const onnx::GmflowBackbone& backbone, int height,
                                                   int width, std::string& error, bool direct = false);
  virtual std::int64_t workspace_bytes() const = 0;
  // images: the two frames, three FP16 planes of height × width each in [0, 1], frame 0 then frame 1
  // (normalization is done when reading). The statistics are rebuilt in a fixed order at each normalized
  // convolution. The operations can be captured in a CUDA graph. With reuse_left, the old right side must be
  // intact in out.quarter, at the address given by quarter_swapped. The kernel then swaps the roles of the
  // two slots without copying. The output says in eighth_from_quarter whether the eighth trident is read from
  // quarter. Otherwise the eighth is computed in logical order A, B in its own area.
  virtual cudaError_t run(cudaStream_t stream, const void* images, GmflowFeatures& out,
                          bool reuse_left = false) const = 0;
  // True if the eighth is drawn from the quarter: only this case reuses the left side (reuse_left).
  virtual bool decimates() const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Convex upsampling ---

// Learned mask (3 × 3, Relu, 1 × 1) and ×4 convex upsampling of native GMFlow.

namespace kirari::gpu::cuda {

class GmflowConvexNet {
 public:
  virtual ~GmflowConvexNet() = default;
  static std::unique_ptr<GmflowConvexNet> create(const onnx::GmflowUpsampler& weights, int height, int width,
                                                 std::string& error);
  virtual std::int64_t workspace_bytes() const = 0;
  // At the quarter: features [2][H*W][128] FP16, flow [2][H*W][2] FP32 (xy). Result [2][2][4H][4W] planar
  // FP32. The four buffers are distinct, workspace and features aligned on 16 bytes. CUDA graph capture
  // possible.
  virtual cudaError_t run(cudaStream_t stream, const void* features, const float* flow, void* workspace,
                          float* output) const = 0;
};

// The version of resident_convex.cu, for weights already checked, its launches cut for a card.
std::unique_ptr<GmflowConvexNet> make_resident_convex(const onnx::GmflowUpsampler& weights, int height,
                                                      int width, const bands::Card& card, std::string& error);
// The version of an RTX 20.
std::unique_ptr<GmflowConvexNet> make_layer_convex(const onnx::GmflowUpsampler& weights, int height,
                                                   int width, std::string& error);

}  // namespace kirari::gpu::cuda

// --- Global matching ---

// GMFlow's flow at the eighth: each token against all those of the other image, then the flow of each token
// against all those of its own image (docs/cuda-kernels.md).

namespace kirari::gpu::cuda {

class GmflowGlobalNet {
 public:
  virtual ~GmflowGlobalNet() = default;
  // height × width: the tokens of an image. From the RTX 30 on, the kernels that keep one block per SM
  // (resident_global.cu); on an RTX 20, the launches of kernels.h. Nothing, and error filled, if the weights
  // are not those of the 128 channels or if memory runs out.
  static std::unique_ptr<GmflowGlobalNet> create(const onnx::GmflowPropagation& weights, int height,
                                                 int width, std::string& error);
  virtual std::size_t scratch_bytes() const = 0;

  // tokens: [2][height × width][128] FP16, out of the transformer. The flows of both directions, flow and
  // out: [2][height × width][2] FP32, x then y, in tokens. The regions are distinct, tokens and scratch
  // aligned on 16 bytes. The launches can be captured in a CUDA graph. One run at a time on an instance.
  virtual cudaError_t match(cudaStream_t stream, const void* tokens, void* scratch, void* out) const = 0;
  virtual cudaError_t propagate(cudaStream_t stream, const void* tokens, const void* flow, void* scratch,
                                void* out) const = 0;
};

// The version of resident_global.cu, for weights already checked, its launches cut for a card.
std::unique_ptr<GmflowGlobalNet> make_resident_global(const onnx::GmflowPropagation& weights, int height,
                                                      int width, const bands::Card& card, std::string& error);
// The version of an RTX 20.
std::unique_ptr<GmflowGlobalNet> make_layer_global(const onnx::GmflowPropagation& weights, int height,
                                                   int width, std::string& error);

}  // namespace kirari::gpu::cuda

// --- Propagation ---

// The projections of GMFlow's propagation: of the local one, and of the global one on an RTX 20.

namespace kirari::gpu::cuda {

class GmflowPropagationNet {
 public:
  virtual ~GmflowPropagationNet() = default;
  static std::unique_ptr<GmflowPropagationNet> create(const onnx::GmflowPropagation& weights,
                                                      std::string& error);

  // [2][pixels][128] FP16, distinct regions aligned on 16 bytes. Sums and biases in FP32. In global mode the
  // keys read the projected queries. In local mode they read the same features.
  virtual cudaError_t project(cudaStream_t stream, const void* features, long pixels, bool global,
                              void* query, void* keys) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Transformer ---

// The six blocks of GMFlow's transformer at one scale (docs/cuda-kernels.md).

namespace kirari::gpu::cuda {

class GmflowTransformerNet {
 public:
  virtual ~GmflowTransformerNet() = default;
  // 0: eighth (batch 2), 1: quarter (batch 4). Both plans come from the same ONNX pair.
  static std::unique_ptr<GmflowTransformerNet> create(const onnx::GmflowAttention& attention,
                                                      const onnx::GmflowMlp& mlp, int scale, int height,
                                                      int width, std::string& error);

  // In addition to what the instance allocates.
  std::size_t scratch_bytes() const { return scratch_bytes_; }

  // in and out: [batch][height][width][128] FP16. The input already holds the positions and, at the quarter,
  // the warped features. in, out and scratch are distinct, aligned on 16 bytes. One instance per lane. The
  // launches can be captured in a CUDA graph.
  cudaError_t run(cudaStream_t stream, const void* in, void* out, void* scratch) const;

 protected:
  // token_bytes: of the input, as of the output.
  GmflowTransformerNet(std::size_t token_bytes, std::size_t scratch_bytes)
      : token_bytes_(token_bytes), scratch_bytes_(scratch_bytes) {}

 private:
  virtual cudaError_t launch_blocks(cudaStream_t stream, const void* in, void* out, void* scratch) const = 0;

  std::size_t token_bytes_, scratch_bytes_;
};

// Of resident_transformer.cu, for a plan already checked, its launches cut for a card.
std::unique_ptr<GmflowTransformerNet> make_resident_transformer(const onnx::GmflowAttention& attention,
                                                                const onnx::GmflowMlp& mlp, int scale,
                                                                int height, int width,
                                                                const bands::Card& card, std::string& error);
}  // namespace kirari::gpu::cuda
