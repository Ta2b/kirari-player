// The MLP of the cross-attention layers of GMFlow's transformer (the flow of GMFSS Fortuna union's "pair"
// graph) as the native kernel does it (docs/engines.md): the weights of the six layers, read by
// onnx/gmflow_mlp.h in the pair's ONNX, and their uses at the transformer's two scales, which the backend
// runs to the letter and which tools/gmfss/gmflow_mlp_emulate.py replays. Without std::expected, because nvcc
// reads this header in C++20.
#pragma once

#include <string>
#include <vector>

namespace kirari::onnx {

inline constexpr int kGmflowMlpChannels = 128;  // the transformer's d: x and message, output
// The kernel's hidden slice: the hidden layer is a multiple of it.
inline constexpr int kGmflowMlpHiddenTile = 64;
inline constexpr int kGmflowMlpMaxHidden = 4096;

// A layer: out = x + LayerNorm(W2 · GELU(W1 · [x, message])), exact GELU (erf), without bias in both
// products. w1: [hidden][2 · channels], hidden output n then input k (x from 0 to channels - 1, then
// message), stored from the ONNX MatMul [2 · channels][hidden]; w2: [channels][hidden], from
// [hidden][channels]. gamma and beta: the LayerNorm's (norm2) scale and offset, channels values; epsilon: its
// own.
struct GmflowMlpLayer {
  std::vector<float> w1;
  std::vector<float> w2;
  std::vector<float> gamma;
  std::vector<float> beta;
  float epsilon = 1e-5F;
};

// A use of a layer in the graph: the scale (0: the eighth, 1: the quarter), the layer, and the ONNX names of
// its inputs (source: x, the residual; message: the output of norm1) and of its output (the residual's Add),
// which the emulation reads under ONNX Runtime.
struct GmflowMlpUse {
  int scale = 0;
  int layer = 0;
  std::string source;
  std::string message;
  std::string output;
};

// The MLP: the layers (the same weights at both scales) and their uses, in (scale, layer) order.
struct GmflowMlp {
  int channels = kGmflowMlpChannels;
  int hidden = 0;
  std::vector<GmflowMlpLayer> layers;
  std::vector<GmflowMlpUse> uses;
};

}  // namespace kirari::onnx
