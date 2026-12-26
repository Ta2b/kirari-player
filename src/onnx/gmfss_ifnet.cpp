// The four convolution chains of Fortuna Union's original IFNet. The derived model (gmfss_ifnet) keeps the
// warps, the accumulated flow and the masks; the pieces stop before the PixelShuffle.
#include <algorithm>
#include <cmath>
#include <format>
#include <ranges>
#include <string_view>
#include <utility>

#include "kernels/spec/gmfss.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fused.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

struct BlockShape {
  int reduce;
  int input;
  int first;
  int body;
};

constexpr BlockShape shape_of(int block, int first, int body) {
  return {kernels::gmfss_ifnet_reduce(block), kernels::gmfss_ifnet_inputs(block), first, body};
}
constexpr std::array<BlockShape, kernels::kGmfssIfnetBlocks> kShapes{
    {shape_of(0, 96, 192), shape_of(1, 64, 128), shape_of(2, 48, 96), shape_of(3, 32, 64)}};
constexpr int kTailChannels = kernels::kGmfssIfnetOutputs;
constexpr std::size_t kLayers = 11;

std::unexpected<Refusal> unsupported(std::string detail) {
  return refuse(RefusalCode::ModelMismatch, "native IFNet: " + std::move(detail));
}

bool inputs_match(const ir::Graph& graph, int height, int width) {
  const auto matches = [&](std::string_view name, const std::vector<std::int64_t>& dims) {
    const auto i = std::ranges::find(graph.inputs, name, &ir::ValueInfo::name);
    return i != graph.inputs.end() && i->elem_type == ir::kFloat16 && i->has_shape && i->dims == dims;
  };
  const std::vector<std::int64_t> image{1, 3, height, width};
  return graph.inputs.size() == 3 && matches("half0", image) && matches("half1", image) &&
         matches("time", {1, 1, 1, 1}) && graph.outputs.size() == 1 &&
         graph.outputs.front().elem_type == ir::kFloat16;
}

bool ordinary(const ir::Node* node, std::size_t inputs) {
  return node != nullptr && ir::is_default_domain(node->domain) && node->inputs.size() == inputs &&
         node->outputs.size() == 1;
}

bool int_attribute(const ir::Node& node, std::string_view attribute, std::int64_t expected) {
  const auto* value = node.attribute(attribute);
  return value == nullptr ? expected == 0 : value->i == expected;
}

bool linear_resize(const OnnxView& view, const ir::Node* node, float scale) {
  if (!ordinary(node, 3) || !node->inputs[1].empty() || !int_attribute(*node, "antialias", 0) ||
      node->attribute("axes") != nullptr)
    return false;
  const auto* mode = node->attribute("mode");
  const auto* coordinate = node->attribute("coordinate_transformation_mode");
  const auto* scales = view.constant(node->inputs[2]);
  return mode != nullptr && mode->s == "linear" && coordinate != nullptr && coordinate->s == "half_pixel" &&
         scales != nullptr && scales->floats == std::vector<float>{1.F, 1.F, scale, scale};
}

bool entry_matches(const OnnxView& view, const ir::Node& first, const std::string& prefix,
                   const BlockShape& shape) {
  const float scale = 1.F / static_cast<float>(shape.reduce);
  const auto* resize = view.node(prefix + "Resize", "Resize");
  if (!linear_resize(view, resize, scale)) return false;
  if (shape.input == 7) return first.inputs[0] == resize->outputs[0];
  const auto* concat = view.node(prefix + "Concat", "Concat");
  const auto* flow = view.node(prefix + "Resize_1", "Resize");
  if (!ordinary(concat, 2) || !linear_resize(view, flow, scale)) return false;
  const auto* unit_flow = view.node(prefix + "Mul", "Mul");
  const auto* scale_flow = view.producer(concat->inputs[1]);
  if (!ordinary(unit_flow, 2) || !ordinary(scale_flow, 2) || scale_flow->op_type != "Div") return false;
  return first.inputs[0] == concat->outputs[0] && concat->inputs[0] == resize->outputs[0] &&
         int_attribute(*concat, "axis", 1) && unit_flow->inputs[0] == flow->outputs[0] &&
         view.scalar(unit_flow->inputs[1]) == 1.F && scale_flow->inputs[0] == unit_flow->outputs[0] &&
         view.scalar(scale_flow->inputs[1]) == static_cast<float>(shape.reduce);
}

// The two shapes of PixelShuffle: [N,C/4,2,2,H,W] then [N,C/4,2H,2W]. The Gathers read the transposed
// convolution's shape and the small subgraphs only Div by 4 or Mul by 2.
bool shape_dim(const OnnxView& view, std::string_view expr, std::string_view tensor, std::int64_t axis) {
  const auto* gather = view.made_by(expr, "Gather");
  if (!ordinary(gather, 2) || !int_attribute(*gather, "axis", 0) || view.integer(gather->inputs[1]) != axis)
    return false;
  const auto* shape = view.made_by(gather->inputs[0], "Shape");
  return ordinary(shape, 1) && shape->inputs[0] == tensor && shape->attributes.empty();
}

bool scaled_dim(const OnnxView& view, std::string_view expr, std::string_view op, std::string_view tensor,
                std::int64_t axis, std::int64_t factor) {
  const auto* scaled = view.made_by(expr, op);
  return ordinary(scaled, 2) && shape_dim(view, scaled->inputs[0], tensor, axis) &&
         view.integer(scaled->inputs[1]) == factor;
}

bool shuffle_shapes(const OnnxView& view, const ir::Node& first, const ir::Node& second) {
  const auto* split = view.made_by(first.inputs[1], "Concat");
  const auto* joined = view.made_by(second.inputs[1], "Concat");
  if (!ordinary(split, 6) || !ordinary(joined, 4) || !int_attribute(*split, "axis", 0) ||
      !int_attribute(*joined, "axis", 0))
    return false;
  const std::vector<std::string>& from = split->inputs;
  const std::vector<std::string>& to = joined->inputs;
  const std::string& tensor = first.inputs[0];
  return shape_dim(view, from[0], tensor, 0) && scaled_dim(view, from[1], "Div", tensor, 1, 4) &&
         view.integer(from[2]) == 2 && view.integer(from[3]) == 2 && shape_dim(view, from[4], tensor, 2) &&
         shape_dim(view, from[5], tensor, 3) && view.base(to[0]) == view.base(from[0]) &&
         view.base(to[1]) == view.base(from[1]) && scaled_dim(view, to[2], "Mul", tensor, 2, 2) &&
         scaled_dim(view, to[3], "Mul", tensor, 3, 2);
}

bool tail_matches(const OnnxView& view, const ir::Node& tail, const std::string& prefix,
                  const BlockShape& shape) {
  const std::string shuffle = prefix + "lastconv/lastconv.1/";
  const auto* first = view.node(shuffle + "Reshape", "Reshape");
  const auto* permute = view.node(shuffle + "Transpose", "Transpose");
  const auto* second = view.node(shuffle + "Reshape_1", "Reshape");
  const auto* resize = view.node(prefix + (shape.input == 7 ? "Resize_1" : "Resize_2"), "Resize");
  if (!ordinary(first, 2) || !ordinary(permute, 1) || !ordinary(second, 2) ||
      !linear_resize(view, resize, static_cast<float>(shape.reduce)))
    return false;
  const auto* perm = permute->attribute("perm");
  return first->inputs[0] == tail.outputs[0] && permute->inputs[0] == first->outputs[0] &&
         second->inputs[0] == permute->outputs[0] && resize->inputs[0] == second->outputs[0] &&
         perm != nullptr && perm->ints == std::vector<std::int64_t>{0, 1, 4, 2, 5, 3} &&
         int_attribute(*first, "allowzero", 0) && int_attribute(*second, "allowzero", 0) &&
         shuffle_shapes(view, *first, *second);
}

bool finite(const std::vector<float>& values) {
  return std::ranges::all_of(values, [](float value) { return std::isfinite(value); });
}

bool fp16_params(const OnnxView& view, const ir::Node& node) {
  if (node.op_type == "Conv" || node.op_type == "ConvTranspose") {
    if (!ordinary(&node, 3) || !int_attribute(node, "group", 1)) return false;
    const auto* weight = view.constant(node.inputs[1]);
    const auto* bias = view.constant(node.inputs[2]);
    const int kernel = node.op_type == "ConvTranspose" ? 4 : 3;
    return weight != nullptr && weight->data_type == ir::kFloat16 && weight->dims.size() == 4 &&
           weight->dims[2] == kernel && weight->dims[3] == kernel && bias != nullptr &&
           bias->data_type == ir::kFloat16;
  }
  if (node.op_type == "Mul") {
    return ordinary(&node, 2) && std::ranges::any_of(node.inputs, [&](const std::string& in) {
             const auto* factor = view.constant(in);
             return factor != nullptr && factor->data_type == ir::kFloat16;
           });
  }
  return node.op_type == "LeakyRelu" || node.op_type == "Add";
}

bool layers_match(std::span<const RifeNativeLayer> layers, const BlockShape& shape) {
  if (layers.size() != kLayers || !rife_native_check(layers, shape.input, kTailChannels) ||
      layers[0].cout != shape.first || layers[1].cout != shape.body)
    return false;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const RifeNativeLayer& layer = layers[i];
    const bool last = i + 1 == layers.size();
    const bool residual = i >= 2 && !last;
    const auto channels = static_cast<std::size_t>(layer.cout);
    const int kernel = last ? 4 : 3;
    const auto weights =
        static_cast<std::size_t>(layer.cin) * channels * static_cast<std::size_t>(kernel * kernel);
    if (layer.kernel != kernel || layer.stride != (residual ? 1 : 2) ||
        (residual && layer.cout != shape.body) || layer.weights.size() != weights ||
        layer.bias.size() != channels || layer.slope.size() != (last ? 0 : channels) ||
        layer.scale.size() != (residual ? channels : 0) || !finite(layer.weights) || !finite(layer.bias) ||
        !finite(layer.scale) || !std::ranges::all_of(layer.slope, [](float s) { return s == 0.2F; }))
      return false;
  }
  return true;
}

// The piece of block, from its first convolution to its transposed one, once both and its body are checked.
std::expected<SplitPiece, Refusal> block_piece(const ir::Graph& graph, const OnnxView& view,
                                               std::size_t block, int height, int width) {
  const BlockShape& shape = kShapes[block];
  const std::string prefix = std::format("/ifnet/block{}/", block);
  const auto* first = view.node(prefix + "conv0/conv0.0/conv0.0.0/Conv", "Conv");
  const auto* tail = view.node(prefix + "lastconv/lastconv.0/ConvTranspose", "ConvTranspose");
  if (!ordinary(first, 3) || !ordinary(tail, 3) || !entry_matches(view, *first, prefix, shape) ||
      !tail_matches(view, *tail, prefix, shape))
    return unsupported(std::format("boundaries of block {}", block));
  const std::string conv = prefix + "conv";
  const std::string transpose = prefix + "lastconv/lastconv.0/";
  auto body = graph.nodes | std::views::filter([&](const ir::Node& node) {
                return node.name.starts_with(conv) || node.name.starts_with(transpose);
              });
  if (!std::ranges::all_of(body, [&](const ir::Node& node) { return fp16_params(view, node); }))
    return unsupported(std::format("non-FP16 operator or weights in block {}", block));

  const int h = height / shape.reduce, w = width / shape.reduce;
  return SplitPiece{.name = prefix,
                    .inputs = {{.name = first->inputs[0], .dims = {1, shape.input, h, w}}},
                    .outputs = {{.name = tail->outputs[0], .dims = {1, kTailChannels, h / 2, w / 2}}}};
}

std::expected<std::array<SplitPiece, kernels::kGmfssIfnetBlocks>, Refusal> pieces_of(const ir::Graph& graph,
                                                                                     const OnnxView& view,
                                                                                     int height, int width) {
  // Two stride-2 convolutions after a reduction by 8: a grid that is a multiple of 32 is needed.
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0)
    return refuse(RefusalCode::ShapeInvalid, "native IFNet: dimensions multiple of 32 expected");
  std::array<SplitPiece, kernels::kGmfssIfnetBlocks> pieces;
  for (std::size_t b = 0; b < pieces.size(); ++b) {
    auto piece = block_piece(graph, view, b, height, width);
    if (!piece) return std::unexpected(std::move(piece.error()));
    pieces[b] = std::move(*piece);
  }
  return pieces;
}

}  // namespace

std::expected<std::array<SplitPiece, kernels::kGmfssIfnetBlocks>, Refusal> gmfss_ifnet_pieces(
    std::span<const std::byte> graph, int height, int width) {
  auto model = ir::read_onnx(graph);
  if (!model) return std::unexpected(decoder_refusal(std::move(model.error())));
  return pieces_of(model->graph, OnnxView(*model), height, width);
}

std::expected<GmfssIfnetBlocks, Refusal> gmfss_ifnet_blocks(std::span<const std::byte> ifnet, int height,
                                                            int width) {
  auto model = ir::read_onnx(ifnet);
  if (!model) return std::unexpected(decoder_refusal(std::move(model.error())));
  const auto pieces = pieces_of(model->graph, OnnxView(*model), height, width);
  if (!pieces) return std::unexpected(pieces.error());
  if (!inputs_match(model->graph, height, width)) return unsupported("inputs/output of the derived IFNet");
  const auto cut = extract_subgraphs(ifnet, *pieces);
  if (!cut) return std::unexpected(cut.error());
  GmfssIfnetBlocks blocks;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    auto layers = rife_native_layers((*cut)[b]);
    if (!layers) return std::unexpected(std::move(layers.error()));
    if (!layers_match(*layers, kShapes[b])) return unsupported(std::format("layers of block {}", b));
    blocks[b] = std::move(*layers);
  }
  return blocks;
}

}  // namespace kirari::onnx
