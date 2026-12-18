// GMFlow's CNN backbone (the flow of GMFSS Fortuna union's "pair" graph) as the native kernels do it
// (docs/engines.md): the weights, read by their names in the pair's ONNX by onnx/gmflow_native.h, and the
// plan that chains them, tensors and a list of operations, which the backend runs to the letter and which
// tools/gmfss/gmflow_backbone_emulate.py replays. Without std::expected, because nvcc reads this header in
// C++20.
#pragma once

#include <array>
#include <vector>

namespace kirari::onnx {

// Weights of a square convolution, with edge kernel / 2, without groups or dilation: [cout][kernel²][cin],
// stored from the ONNX [cout][cin][ky][kx] (tap ky · kernel + kx). The bias has cout values, zero if the
// convolution has none.
struct GmflowConv {
  int kernel = 3;
  int cin = 0;
  int cout = 0;
  std::vector<float> weights;
  std::vector<float> bias;
};

// A tensor of the plan, two images (GMFlow's batch) stored one after the other. level 0: the input images,
// three FP16 planes each; 1, 2, 3: NHWC FP16 at half, a quarter and an eighth.
struct GmflowTensor {
  int level = 0;
  int channels = 0;
};

// A read: the tensor, and if it is the raw output of a convolution followed by an InstanceNorm, the latter's
// statistics (stats ≥ 0: (x - mean) / √(variance + ε) per image and per channel, then the Relu if relu).
struct GmflowRead {
  int tensor = -1;
  int stats = -1;
  bool relu = false;
};

// An operation of the plan.
// - kConv: convolution conv with stride stride reads in and writes out; stats ≥ 0: it adds to statistics
//    stats the sums Σx and Σx² per image and per channel of what it writes (after the FP16 rounding).
// - kBlockEnd: the end of a residual block, element by element: out = relu(skip + in), both read with their
//    normalizations.
enum class GmflowOpKind : int { kConv, kBlockEnd };
struct GmflowOp {
  GmflowOpKind kind = GmflowOpKind::kConv;
  int conv = -1;
  int stride = 1;
  GmflowRead in;
  GmflowRead skip;
  int out = -1;
  int stats = -1;
};

inline constexpr int kGmflowMaxChannels = 128;  // the statistics of a read fit in a block
inline constexpr int kGmflowStemTaps = 7 * 7 * 3;
inline constexpr int kGmflowStemK = 160;  // the 147 products of the 7 × 7 over three planes, by 16

// Normalization of the three FP16 input planes. The bench can fold the normalization into the 7 × 7's weights
// and bias (kFolded). Normalization at read time (kNormalizeF16) keeps the ONNX weights.
enum class GmflowStemInput { kFolded, kNormalizeF16 };

// The backbone: GMFlow's CNNEncoder (num_output_scales = 2). pad is the FP16 mean per plane, used as the edge
// value in kFolded. With original ONNX weights, the halo is zero. Normalization happens in the stem in
// kNormalizeF16.
struct GmflowBackbone {
  std::array<float, 3> pad{};
  float epsilon = 1e-5F;  // of the InstanceNorms, all without parameters
  std::vector<GmflowConv> convs;
  std::vector<GmflowTensor> tensors;
  std::vector<GmflowOp> ops;
  int stats = 0;     // number of InstanceNorms
  int image = 0;     // the input tensor
  int quarter = -1;  // the outputs, 128 features at a quarter (stride-1 trident) and at an eighth (stride 2)
  int eighth = -1;
  GmflowStemInput stem_input = GmflowStemInput::kFolded;
  std::array<float, 3> deviation{};  // FP16 deviations converted to float for the stem's division
};

}  // namespace kirari::onnx
