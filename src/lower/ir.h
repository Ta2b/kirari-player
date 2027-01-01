// Internal representation (IR) of a network: named tensors and operations.
//
// Common basis of the in-house Vulkan engine and of the CUDA backend's model readers. The operation set is
// limited to the networks the player runs (SPAN and the AnimeJaNai models, ArtCNN, TemporalFix, RIFE,
// DistilDRBA, GMFSS); any other operator is refused at import.
// The parameters ONNX passes as inputs (Reshape shapes, Slice bounds, Resize scales…) stay inputs: constant
// folding makes them constant.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace kirari::lower {

enum class DataType : std::uint8_t { F32, F16, I64, I8 };

using Dims = std::vector<std::int64_t>;

// Quantization parameters for DataType::I8 tensors (symmetric, zero_point = 0).
struct QuantSpec {
  float scale = 0.0F;
};

// A tensor's values in row order, over the logical ONNX shape (NCHW). F32 and F16 live in f, I64 and I8 in i.
// Imported F16 constants are representable in F16; computed values are not necessarily: the interpreter
// always computes in FP32 and only a Cast to F16 rounds.
struct Value {
  DataType type = DataType::F32;
  Dims dims;
  std::vector<float> f;
  std::vector<std::int64_t> i;
};

enum class TensorKind : std::uint8_t { Input, Constant, Activation };

// Memory layout of a tensor. Nchw: logical ONNX order, without padding. Nhwc16: channels last, their count
// rounded up to a multiple of 16.
enum class Layout : std::uint8_t { Nchw, Nhwc16 };

struct Tensor {
  std::string name;
  TensorKind kind = TensorKind::Activation;
  DataType type = DataType::F32;
  Dims dims;           // -1: dimension still unknown
  bool known = false;  // all dimensions are known
  Value value;         // constants only
  Layout layout = Layout::Nchw;
  QuantSpec quant;     // scale > 0 for quantized I8 tensors
};

using TensorId = std::uint32_t;
inline constexpr TensorId kNoTensor = std::numeric_limits<TensorId>::max();

enum class OpKind : std::uint8_t {
  Conv,
  ConvTranspose,
  Add,
  Sub,
  Mul,
  Div,
  Mod,
  Relu,
  LeakyRelu,
  PRelu,
  Sigmoid,
  Tanh,
  Clip,
  Cast,
  Identity,
  Concat,
  Split,
  Slice,
  Reshape,
  Transpose,
  Unsqueeze,
  Squeeze,
  Shape,
  Gather,
  DepthToSpace,
  SpaceToDepth,
  Pad,
  Resize,
  GridSample,
  ReduceMean,
  AveragePool,
  Reciprocal,
  Range,  // folded: its bounds come from the shapes, known before the build
  // TemporalFix (docs/temporalfix.md): its grids and weightings. Equal returns 0 or 1 in I64, which Where
  // reads as a condition; with shapes fixed, Equal, Where and ConstantOfShape fold.
  Abs,
  Equal,
  Where,
  Expand,
  ConstantOfShape,
  CumSum,
  ReduceSum,
  ReduceL2,
  // GMFSS (docs/interpolation.md): sign of the grids and repetition of the coordinate grids.
  Neg,
  Tile,
  // GMFlow, the transformer of GMFSS's "pair" graph: its position encodings (Sin, Cos, Pow), its
  // normalizations, its attention (MatMul, Softmax), its MLP (Erf), and the logic of its shifted windows
  // (comparisons on shapes, folded once the size is fixed; booleans in I64, 0 or 1).
  Pow,
  Sin,
  Cos,
  Erf,
  Greater,
  Less,
  GreaterOrEqual,
  And,
  Not,
  MatMul,
  Softmax,
  LayerNormalization,
  InstanceNormalization,
  // End of luma models wrapped in RGB (tools/upscale/wrap_luma_rgb.py, ArtCNN), fused by fuse_luma_chroma,
  // the only one to set its LumaChromaAttrs: a node of this name read from a file is refused.
  LumaChroma,
  // Native symmetric INT8 quantization (zero_point = 0) for Q/DQ models.
  QuantizeLinear,
  DequantizeLinear,
};
// The last OpKind value: the bound of reloaded artifacts (gpu/vulkan/backend/net/artifact.cpp).
inline constexpr OpKind kLastOpKind = OpKind::DequantizeLinear;

enum class AutoPad : std::uint8_t { NotSet, SameUpper, SameLower, Valid };

// Activation applied at the end of a convolution, after the bias and the residual.
enum class Activation : std::uint8_t { None, Relu, LeakyRelu, PRelu, Sigmoid, Tanh, Clip };

// DCR: depth, column, row (ONNX default). CRD: the order of PyTorch's pixel_shuffle and pixel_unshuffle.
enum class BlockMode : std::uint8_t { Dcr, Crd };

struct Epilogue {
  bool residual = false;  // adds the kConvResidual input
  Activation act = Activation::None;
  float alpha = 0.0F;  // LeakyRelu
  float lo = 0.0F;     // Clip
  float hi = 0.0F;     // Clip
  // SPAN's gate: the activated output multiplies (x + r), x the Conv's input at the same element (output of
  // x's shape) and r the kConvResidual input, which is then not added before the activation (residual stays
  // false).
  bool gate = false;
  // Fused DepthToSpace: the Conv directly writes the output of the DepthToSpace that read it, in blocks of
  // space × space pixels ordered by space_mode; 0: no rearrangement. The residual and the gate keep the shape
  // computed by the Conv (conv_result_dims).
  std::int64_t space = 0;
  BlockMode space_mode = BlockMode::Dcr;
};

// Shape computed by a Conv before its fused DepthToSpace: that of its output tensor without rearrangement.
inline Dims conv_result_dims(Dims out, const Epilogue& e) {
  if (e.space > 1 && out.size() == 4) {
    out[1] *= e.space * e.space;
    out[2] /= e.space;
    out[3] /= e.space;
  }
  return out;
}

// Inputs of a Conv: ONNX's three, then those the fusions add.
inline constexpr std::size_t kConvX = 0;
inline constexpr std::size_t kConvW = 1;
inline constexpr std::size_t kConvB = 2;
inline constexpr std::size_t kConvResidual = 3;
inline constexpr std::size_t kConvSlope = 4;  // PRelu slope, one per output channel
// A Conv that stands for two (join_last_convs): the weights of the outermost pixels of its output, a constant
// [kRimPlaces²][channels][CIN × kH × kW + 1], the last value of each line its bias. The place of an output
// pixel: rim_place of its row × kRimPlaces + rim_place of its column.
inline constexpr std::size_t kConvRim = 5;
inline constexpr std::int64_t kRimFirst = 2, kRimLast = 3, kRimPlaces = 4;
constexpr std::int64_t rim_place(std::int64_t at, std::int64_t count) {
  return at == 0 ? kRimFirst : at + 1 == count ? kRimLast : at % 2;
}

using Pair = std::array<std::int64_t, 2>;  // (height, width)
using Quad = std::array<std::int64_t, 4>;  // (top, left, bottom, right)

struct NoAttrs {};

struct ConvAttrs {
  Pair kernel{0, 0};  // 0: deduced from the weights
  Pair strides{1, 1};
  Pair dilations{1, 1};
  Quad pads{0, 0, 0, 0};
  AutoPad auto_pad = AutoPad::NotSet;
  std::int64_t group = 1;
  Epilogue epilogue;
  // Slope of the LeakyRelu that x goes through as the Conv reads it (fuse_input_activations), below 1; 1:
  // none. The residual and the gate read their tensors without it.
  float in_slope = 1.0F;
  // Symmetric INT8 quantization scales fused from Q/DQ nodes (0: floating-point).
  float in_scale = 0.0F;
  float out_scale = 0.0F;
};

struct ConvTransposeAttrs {
  Pair kernel{0, 0};
  Pair strides{1, 1};
  Pair dilations{1, 1};
  Quad pads{0, 0, 0, 0};
  Pair output_padding{0, 0};
  Dims output_shape;  // empty: deduced from the pads
  AutoPad auto_pad = AutoPad::NotSet;
  std::int64_t group = 1;
};

struct LeakyReluAttrs {
  float alpha = 0.01F;
};

struct AxisAttrs {  // Concat, Gather
  std::int64_t axis = 0;
};

struct SplitAttrs {
  std::int64_t axis = 0;
  std::int64_t num_outputs = 0;  // 0: absent
};

struct ReshapeAttrs {
  bool allowzero = false;
};

struct TransposeAttrs {
  Dims perm;  // empty: reversed order
};

struct ShapeAttrs {
  std::int64_t start = 0;
  std::int64_t end = std::numeric_limits<std::int64_t>::max();
};

struct CastAttrs {
  DataType to = DataType::F32;
  // ONNX BOOL, held in I64: any non-zero value becomes 1. Not kept in a Vulkan artifact: the engine refuses
  // an integer computed from anything but a comparison (net/params.cpp), whose values are already 0 or 1.
  bool boolean = false;
};

struct ModAttrs {
  bool fmod = false;
};

struct BlockAttrs {  // DepthToSpace, SpaceToDepth
  std::int64_t blocksize = 0;
  BlockMode mode = BlockMode::Dcr;
};

enum class PadMode : std::uint8_t { Constant, Reflect, Edge };

struct PadAttrs {
  PadMode mode = PadMode::Constant;
};

enum class ResizeMode : std::uint8_t { Nearest, Linear };
enum class CoordMode : std::uint8_t { HalfPixel, PytorchHalfPixel, AlignCorners, Asymmetric };
enum class NearestMode : std::uint8_t { RoundPreferFloor, RoundPreferCeil, Floor, Ceil };

struct ResizeAttrs {
  ResizeMode mode = ResizeMode::Nearest;
  CoordMode coord = CoordMode::HalfPixel;
  NearestMode nearest = NearestMode::RoundPreferFloor;
  Dims axes;  // empty: all axes
};

enum class GridMode : std::uint8_t { Bilinear, Nearest };
enum class GridPadding : std::uint8_t { Zeros, Border };

struct GridSampleAttrs {
  GridMode mode = GridMode::Bilinear;
  GridPadding padding = GridPadding::Zeros;
  bool align_corners = false;
  bool grid_nchw = false;  // [N, 2, H, W] grid: the Transpose that stored it as [N, H, W, 2], folded back
};

struct ReduceAttrs {
  bool keepdims = true;
  bool noop_with_empty_axes = false;
};

struct CumSumAttrs {
  bool exclusive = false;
  bool reverse = false;
};

struct FillAttrs {  // ConstantOfShape: a single element, 0.0 in F32 by default
  DataType type = DataType::F32;
  float f = 0.0F;
  std::int64_t i = 0;
};

struct NormAttrs {  // Softmax, LayerNormalization (axis), InstanceNormalization (epsilon only)
  std::int64_t axis = -1;
  float epsilon = 1e-5F;
  bool flattened = false;  // Softmax before opset 13: x[axis:] normalized as one block, not the axis alone
};

struct PoolAttrs {
  Pair kernel{0, 0};
  Pair strides{1, 1};
  Quad pads{0, 0, 0, 0};
  AutoPad auto_pad = AutoPad::NotSet;
  bool count_include_pad = false;
};

// LumaChroma: inputs R'G'B' [N, 3, H, W] and upscaled luma [N, 1, 2H, 2W], output [N, 3, 2H, 2W]. Each value
// is clamp(clamp(luma, lo, hi) + color, out_lo, out_hi), the color being R'G'B' − Y' (Y' = sum of the luma
// weights per component) upscaled bilinearly ×2, half-pixel coordinates clamped at the edge: the wrapper's
// Resize.
struct LumaChromaAttrs {
  std::array<float, 3> luma{};
  float lo = -std::numeric_limits<float>::infinity();  // Clip of the upscaled luma
  float hi = std::numeric_limits<float>::infinity();
  float out_lo = -std::numeric_limits<float>::infinity();  // Clip of the sum
  float out_hi = std::numeric_limits<float>::infinity();
};

using Attrs =
    std::variant<NoAttrs, ConvAttrs, ConvTransposeAttrs, LeakyReluAttrs, AxisAttrs, SplitAttrs, ReshapeAttrs,
                 TransposeAttrs, ShapeAttrs, CastAttrs, ModAttrs, BlockAttrs, PadAttrs, ResizeAttrs,
                 GridSampleAttrs, ReduceAttrs, PoolAttrs, CumSumAttrs, FillAttrs, NormAttrs, LumaChromaAttrs>;

struct Node {
  std::string name;
  OpKind op = OpKind::Identity;
  Attrs attrs;
  std::vector<TensorId> inputs;  // kNoTensor: optional input absent
  std::vector<TensorId> outputs;
};

// A graph whose nodes are always in topological order.
struct Graph {
  std::vector<Tensor> tensors;
  std::vector<Node> nodes;
  std::vector<TensorId> inputs;
  std::vector<TensorId> outputs;
  std::int64_t opset = 0;
};

}  // namespace kirari::lower
