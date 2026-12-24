// The attention layers of GMFlow's transformer (the flow of GMFSS Fortuna union's "pair" graph) as the native
// kernels do them (docs/engines.md): the weights, read by their names in the pair's ONNX by
// onnx/gmflow_attention_native.h, and the plan that chains the six blocks, which the backend runs to the
// letter and which tools/gmfss/gmflow_attention_emulate.py replays. Without std::expected, because nvcc reads
// this header in C++20.
#pragma once

#include <array>
#include <vector>

namespace kirari::onnx {

inline constexpr int kGmflowModel = 128;  // channels of a token, a single head
inline constexpr int kGmflowQkv = 3 * kGmflowModel;
inline constexpr int kGmflowBlocks = 6;
inline constexpr int kGmflowLayers = 2 * kGmflowBlocks;  // self then cross in each block

// An attention layer: q = x · Wq, k = t · Wk, v = t · Wv (without bias), softmax(q kᵀ · scale + mask) v by
// windows, then the merge, then the LayerNorm. In self-attention t = x and the layer returns x + LN (the
// residual); in cross-attention t is the other half of the batch as it entered the block, and the layer
// returns LN alone, the message the MLP reads with x. Weights stored [output][input] (PyTorch's Linear), from
// the ONNX MatMuls [input][output].
struct GmflowAttentionLayer {
  bool cross = false;
  bool shifted = false;      // windows shifted by half a window (Swin), mask between regions
  std::vector<float> qkv;    // [384][128]: the rows of q, then of k, then of v
  std::vector<float> merge;  // [128][128]
  std::vector<float> gamma;  // LayerNorm (norm1), 128 values
  std::vector<float> beta;
};

// An operation of the plan, on token tensors [batch][height][width][128] FP16.
// - kAttention: layer layer, q read in query, k and v in keys (in the other half of the batch if other_half:
//    the token of batch (b + batch/2) mod batch), out = query + LN if residual, LN otherwise.
// - kMlp: the fused MLP, out = query + LN2(MLP([query, message])); its weights are not read here, the
//    operation only says where the block closes.
enum class GmflowAttnOpKind : int { kAttention, kMlp };
struct GmflowAttnOp {
  GmflowAttnOpKind kind = GmflowAttnOpKind::kAttention;
  int layer = -1;
  int query = -1;
  int keys = -1;
  bool other_half = false;
  bool residual = false;
  int message = -1;
  int out = -1;
};

// The transformer, same weights at both scales: six blocks (self, cross, MLP). Tensor input is the input
// (features + position), output the output of the last block. The windows: splits × splits per image, 2 × 2
// at an eighth, 8 × 8 at a quarter; the shift of a shifted layer is half a window (rounded down) and the mask
// is mask between two different regions of the shifted image (three per axis).
struct GmflowAttention {
  float scale = 0.F;            // of q kᵀ: 1/√128
  float mask = 0.F;             // -100
  float epsilon = 0.F;          // of the norm1 LayerNorms
  std::array<int, 2> splits{};  // windows per side, at an eighth then at a quarter
  // About the mean of each channel of the tokens that enter a block, for the kernels that compare the tokens
  // in few bits; what is taken off all the keys changes no softmax.
  std::array<std::array<float, kGmflowModel>, kGmflowBlocks> centres{};
  std::vector<GmflowAttentionLayer> layers;  // kGmflowLayers: self of block b at 2b, cross at 2b + 1
  int tensors = 0;
  int input = 0;
  int output = -1;
  std::vector<GmflowAttnOp> ops;
};

}  // namespace kirari::onnx
