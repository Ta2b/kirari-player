// Sections: Attention; Backbone; Convex upsampling; Global matching; MLP; Propagation; Transformer.
//
// The attention layers of native GMFlow's transformer (docs/engines.md): a layer of the plan of
// onnx/gmflow_attention.h run by the kernels of nets/gmflow/attention.cuh (the QKV GEMM, then the attention
// fused with the merge, the LayerNorm and the residual). GmflowTransformerNet chains it with the MLP for the
// pair's flow (pair_flow_net.h). Without std::expected, because nvcc reads this header in C++20.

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

// --- Attention ---

namespace kirari::gpu::cuda {

class GmflowAttentionNet {
 public:
  virtual ~GmflowAttentionNet() = default;
  // One scale of the transformer: scale 0 (the eighth) or 1 (the quarter), batch frames of height × width
  // tokens (GMFlow's batch: 2 at the eighth, 4 at the quarter), cut into windows of splits[scale] per side.
  // Sums of the GEMMs (QKV, merge) and of the attention in f32 at the eighth; at the quarter, whose flow only
  // corrects the eighth's, QKV and the attention sum in f16. Nothing, and error filled, if the grid does not
  // cut into equal windows, if the batch is odd or if memory runs out.
  static std::unique_ptr<GmflowAttentionNet> create(const onnx::GmflowAttention& attention, int scale,
                                                    int batch, int height, int width, std::string& error);
  // The buffer of q, k, v: [batch][height · width][384] FP16.
  virtual std::int64_t workspace_bytes() const = 0;
  // The layer layer (0 to 11): query and keys [batch][height · width][128] FP16, out likewise (distinct from
  // both), aligned on 16 bytes (otherwise cudaErrorInvalidValue). Self: keys = query, out = query + LN.
  // Cross: keys is the block's input (k and v read from the other half of the batch), out = LN, the MLP's
  // message. Capturable in a CUDA graph.
  virtual cudaError_t run_layer(cudaStream_t stream, int layer, const void* query, const void* keys,
                                void* out) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Backbone ---

// The CNN backbone of native GMFlow (docs/engines.md): the plan of onnx/gmflow_backbone.h run to the letter
// by the convolutions of nets/gmflow/backbone_units.h, on GMFlow's two frames one after the other. The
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
// against all those of its own image (docs/engines.md).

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

// --- MLP ---

// The fused MLP of the cross-attention layers of native GMFlow's transformer (docs/engines.md): the layers of
// onnx/gmflow_mlp_plan.h run by the kernel of nets/gmflow/mlp.cuh, chained by GmflowTransformerNet;
// tools/gmfss/gmflow_mlp/gmflow_mlp_bench.cpp times it. Without std::expected, because nvcc reads this header
// in C++20.

namespace kirari::gpu::cuda {

class GmflowMlpNet {
 public:
  virtual ~GmflowMlpNet() = default;
  // max_tokens: the most tokens of a launch (batch × height × width of the scale). Sums in f32; with halves
  // (the quarter), in f16 except for the last layer. Nothing, and error filled, if the MLP goes beyond what
  // the kernel does, if the card lacks the block's shared memory, or if memory runs out.
  static std::unique_ptr<GmflowMlpNet> create(const onnx::GmflowMlp& mlp, long max_tokens, std::string& error,
                                              bool halves = false);
  virtual std::int64_t workspace_bytes() const = 0;
  // The layer layer over tokens tokens, x, message and out as [tokens][128] FP16 aligned on 16 bytes
  // (otherwise cudaErrorInvalidValue): out = x + LayerNorm(W2 · GELU(W1 · [x, message])). out can be x.
  // Capturable in a CUDA graph.
  virtual cudaError_t run(cudaStream_t stream, int layer, const void* x, const void* message, void* out,
                          long tokens) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Propagation ---

// The projections of GMFlow's propagation, run by the transformer's GEMM.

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

// The six blocks of GMFlow's transformer at one scale (docs/engines.md).

namespace kirari::gpu::cuda {

class GmflowTransformerNet {
 public:
  virtual ~GmflowTransformerNet() = default;
  // 0: eighth (batch 2), 1: quarter (batch 4). Both plans come from the same ONNX pair. From the RTX 30 on,
  // the kernels that keep one block per SM (resident_transformer.cu); on an RTX 20, the attention and the MLP
  // above.
  static std::unique_ptr<GmflowTransformerNet> create(const onnx::GmflowAttention& attention,
                                                      const onnx::GmflowMlp& mlp, int scale, int height,
                                                      int width, std::string& error);

  // Two FP16 token tensors, in addition to what each version allocates.
  std::size_t scratch_bytes() const { return 2 * token_bytes_; }

  // in and out: [batch][height][width][128] FP16. The input already holds the positions and, at the quarter,
  // the warped features. in, out and scratch are distinct, aligned on 16 bytes. One instance per lane. The
  // launches can be captured in a CUDA graph.
  cudaError_t run(cudaStream_t stream, const void* in, void* out, void* scratch) const;

 protected:
  explicit GmflowTransformerNet(std::size_t token_bytes) : token_bytes_(token_bytes) {}

 private:
  // self and message: what the two attentions of a block leave, a token tensor each.
  virtual cudaError_t launch_blocks(cudaStream_t stream, const void* in, void* out, void* self,
                                    void* message) const = 0;

  std::size_t token_bytes_;
};

// The version of resident_transformer.cu, for a plan already checked, its launches cut for a card.
std::unique_ptr<GmflowTransformerNet> make_resident_transformer(const onnx::GmflowAttention& attention,
                                                                const onnx::GmflowMlp& mlp, int scale,
                                                                int height, int width,
                                                                const bands::Card& card, std::string& error);
// The version of an RTX 20, for a plan already checked.
std::unique_ptr<GmflowTransformerNet> make_layer_transformer(const onnx::GmflowAttention& attention,
                                                             const onnx::GmflowMlp& mlp, int scale,
                                                             int height, int width, std::string& error);

}  // namespace kirari::gpu::cuda
