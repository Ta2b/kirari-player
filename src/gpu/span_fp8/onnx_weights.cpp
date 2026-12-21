#include "gpu/span_fp8/onnx_weights.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/binary_file.h"
#include "core/utf8_path.h"
#include "kernels/ref/half.h"
#include "onnx/conv_weights.h"

namespace kirari::gpu::span_fp8 {
namespace {

using lower::onnx::Tensor;

// The player's SPAN models weigh a few megabytes in FP32; beyond that, it is not one.
constexpr std::uintmax_t kMaxOnnxBytes = std::uintmax_t{256} << 20U;

std::unexpected<Refusal> refuse(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::FormatUnsupported, std::move(detail)});
}

std::string shape_text(const std::vector<std::int64_t>& dims) {
  std::string out = "(";
  for (std::size_t i = 0; i < dims.size(); ++i) out += std::format("{}{}", i == 0 ? "" : ", ", dims[i]);
  return out + ")";
}

// The expected shape, and floating values in number: an integer initializer of the right shape has its values
// in ints, so krsc_padded and flat_padded would read floats out of bounds.
std::expected<void, Refusal> check_weight(const Tensor& w, const std::string& weight,
                                          const std::vector<std::int64_t>& shape) {
  if (w.dims != shape)
    return refuse(std::format("{}: {}, {} expected", weight, shape_text(w.dims), shape_text(shape)));
  std::size_t count = 1;
  for (const std::int64_t d : shape) count *= static_cast<std::size_t>(d);
  if ((w.data_type != lower::onnx::kFloat && w.data_type != lower::onnx::kFloat16) ||
      w.floats.size() != count)
    return refuse(std::format("{}: {} float values expected", weight, count));
  // The package stores the weights in FP16: an FP32 model is rounded there, and a weight beyond its range
  // would become infinite.
  for (const float v : w.floats)
    if (!std::isfinite(kernels::ref::half_to_float(kernels::ref::float_to_half(v))))
      return refuse(std::format("{}: weight {} outside the FP16 range", weight, v));
  return {};
}

// (output, input, row, column) -> (output, row, column, input) through the shared permutation
// (onnx/conv_weights.h), then in FP16, outputs padded with zeros up to out_to and inputs up to in_to (0: no
// padding). A 48-channel model stored in 64.
std::vector<std::uint16_t> krsc_padded(const Tensor& w, std::int64_t out_to, std::int64_t in_to) {
  const auto o = static_cast<std::size_t>(w.dims[0]), i = static_cast<std::size_t>(w.dims[1]);
  const auto taps = static_cast<std::size_t>(w.dims[2] * w.dims[3]);
  const std::vector<float> tap_major = kirari::onnx::conv_weights_tap_major(
      w.floats, static_cast<int>(o), static_cast<int>(i), static_cast<int>(taps));
  const std::size_t outs = std::max(o, static_cast<std::size_t>(out_to));
  const std::size_t padded = std::max(i, static_cast<std::size_t>(in_to));
  std::vector<std::uint16_t> out(outs * taps * padded, 0);
  for (std::size_t oo = 0; oo < o; ++oo)
    for (std::size_t t = 0; t < taps; ++t)
      for (std::size_t ii = 0; ii < i; ++ii)
        out[(oo * taps + t) * padded + ii] = kernels::ref::float_to_half(tap_major[(oo * taps + t) * i + ii]);
  return out;
}

// A 1×1 convolution: (output, input, 1, 1) -> (output, input), padded with zeros to out_to × in_to. group:
// the inputs come in groups of dims[1] / groups real channels (the Concat of conv_cat: four tensors of C
// channels), each group stored over in_to / groups places (column s·C + j goes to s·64 + j).
std::vector<std::uint16_t> flat_padded(const Tensor& w, std::size_t out_to, std::size_t in_to,
                                       std::size_t groups = 1) {
  const auto o = static_cast<std::size_t>(w.dims[0]), i = static_cast<std::size_t>(w.dims[1]);
  const std::size_t outs = std::max(o, out_to), ins = std::max(i, in_to);
  const std::size_t real_group = i / groups, padded_group = ins / groups;
  std::vector<std::uint16_t> out(outs * ins, 0);
  for (std::size_t oo = 0; oo < o; ++oo)
    for (std::size_t ii = 0; ii < i; ++ii)
      out[oo * ins + (ii / real_group) * padded_group + ii % real_group] =
          kernels::ref::float_to_half(w.floats[oo * i + ii]);
  return out;
}

std::vector<float> bias_padded(const std::vector<float>& bias, std::size_t to) {
  std::vector<float> out = bias;
  if (out.size() < to) out.resize(to, 0.0F);
  return out;
}

// The kernels compute with stride 1, without groups or dilation, with a symmetric halo.
bool compatible_conv(const lower::onnx::Node& node, int side) {
  if (node.op_type != "Conv" || !lower::onnx::is_default_domain(node.domain) || node.inputs.size() != 3)
    return false;
  const auto ints_or = [&](std::string_view name, const std::vector<std::int64_t>& expected) {
    const auto* at = node.attribute(name);
    return at == nullptr || (at->type == lower::onnx::AttributeType::Ints && at->ints == expected);
  };
  const auto* group = node.attribute("group");
  if (group != nullptr && (group->type != lower::onnx::AttributeType::Int || group->i != 1)) return false;
  if (!ints_or("strides", {1, 1}) || !ints_or("dilations", {1, 1}) || !ints_or("kernel_shape", {side, side}))
    return false;
  const auto* auto_pad = node.attribute("auto_pad");
  const auto* pads = node.attribute("pads");
  if (auto_pad != nullptr) {
    if (auto_pad->type != lower::onnx::AttributeType::String) return false;
    if (auto_pad->s == "SAME_UPPER" || auto_pad->s == "SAME_LOWER") return pads == nullptr;
    if (auto_pad->s == "VALID") return side == 1 && pads == nullptr;
    if (auto_pad->s != "NOTSET") return false;
  }
  const std::int64_t halo = side / 2;
  return (pads != nullptr || halo == 0) && ints_or("pads", {halo, halo, halo, halo});
}

using Producers = std::map<std::string, const lower::onnx::Node*>;
using Initializers = std::map<std::string, const Tensor*>;

const lower::onnx::Node* producer_of(const Producers& nodes, const std::string& output) {
  const auto it = nodes.find(output);
  return it != nodes.end() ? it->second : nullptr;
}

std::string through_identity(const Producers& nodes, std::string name) {
  for (int hops = 0; hops < 8; ++hops) {
    const auto* node = producer_of(nodes, name);
    if (node == nullptr || node->op_type != "Identity" || !lower::onnx::is_default_domain(node->domain) ||
        node->inputs.size() != 1)
      break;
    name = node->inputs[0];
  }
  return name;
}

bool matches_commutative(const Producers& nodes, const std::string& output, std::string_view operation,
                         const std::string& a, const std::string& b) {
  const auto* node = producer_of(nodes, output);
  if (node == nullptr || !lower::onnx::is_default_domain(node->domain) || node->op_type != operation ||
      node->inputs.size() != 2)
    return false;
  const std::string left = through_identity(nodes, node->inputs[0]);
  const std::string right = through_identity(nodes, node->inputs[1]);
  return (left == a && right == b) || (left == b && right == a);
}

// The names are still needed to identify the SPAN. The computation of each block is checked too: a dilated
// convolution can keep exactly the same weights, names and shapes.
std::expected<void, Refusal> check_body(const Producers& nodes, int blocks) {
  const auto unary = [&](const std::string& output, std::string_view operation, const std::string& input) {
    const auto* node = producer_of(nodes, output);
    return node != nullptr && lower::onnx::is_default_domain(node->domain) && node->op_type == operation &&
           node->inputs.size() == 1 && through_identity(nodes, node->inputs[0]) == input;
  };
  const auto conv = [&](const std::string& output, const std::string& base, const std::string& input,
                        int side) {
    const auto* node = producer_of(nodes, output);
    return node != nullptr && compatible_conv(*node, side) &&
           through_identity(nodes, node->inputs[0]) == input && node->inputs[1] == base + ".weight" &&
           node->inputs[2] == base + ".bias";
  };
  std::string x = "/conv_1/conv_1.1/eval_conv/Conv_output_0";
  if (!conv(x, "conv_1.1.eval_conv", "/conv_1/conv_1.0/Reshape_1_output_0", 3))
    return refuse("conv_1: unshuffle convolution at stride 1 and halo 1 expected");
  for (int k = 1; k <= blocks; ++k) {
    const std::string name = std::format("block_{}", k);
    const std::string prefix = "/" + name;
    const std::string c1 = prefix + "/c1_r/eval_conv/Conv_output_0", r1 = prefix + "/act1/Relu_output_0";
    const std::string c2 = prefix + "/c2_r/eval_conv/Conv_output_0", r2 = prefix + "/act1_1/Relu_output_0";
    const std::string c3 = prefix + "/c3_r/eval_conv/Conv_output_0", sum = prefix + "/Add_output_0";
    const std::string att = prefix + "/att_conv/Conv_output_0", gate = prefix + "/Tanh_output_0";
    const std::string out = prefix + "/Mul_output_0";
    if (!conv(c1, name + ".c1_r.eval_conv", x, 3) || !unary(r1, "Relu", c1) ||
        !conv(c2, name + ".c2_r.eval_conv", r1, 3) || !unary(r2, "Relu", c2) ||
        !conv(c3, name + ".c3_r.eval_conv", r2, 3) || !conv(att, name + ".att_conv", c3, 1) ||
        !unary(gate, "Tanh", att) || !matches_commutative(nodes, sum, "Add", x, c3) ||
        !matches_commutative(nodes, out, "Mul", sum, gate))
      return refuse(std::format("{}: computation different from the native SPAN block", name));
    x = out;
  }
  return {};
}

const lower::onnx::Node* operation_at(const Producers& nodes, const std::string& name,
                                      std::string_view operation, std::size_t count) {
  const auto* node = producer_of(nodes, through_identity(nodes, name));
  return node != nullptr && lower::onnx::is_default_domain(node->domain) && node->op_type == operation &&
                 node->inputs.size() == count
             ? node
             : nullptr;
}

std::optional<std::int64_t> integer_value(const Producers& nodes, const Initializers& initializers,
                                          const std::string& name, bool scalar) {
  const auto canonical = through_identity(nodes, name);
  const auto it = initializers.find(canonical);
  const auto* constant = it == initializers.end() ? operation_at(nodes, canonical, "Constant", 0) : nullptr;
  const auto* value = constant != nullptr ? constant->attribute("value") : nullptr;
  const auto* t =
      it != initializers.end() ? it->second
      : value != nullptr && value->type == lower::onnx::AttributeType::Tensor && value->tensors.size() == 1
          ? &value->tensors[0]
          : nullptr;
  if (t == nullptr || (t->data_type != lower::onnx::kInt32 && t->data_type != lower::onnx::kInt64) ||
      t->ints.size() != 1 || (scalar ? !t->dims.empty() : t->dims != std::vector<std::int64_t>{1}))
    return std::nullopt;
  return t->ints[0];
}

bool integer_attr(const lower::onnx::Node& node, std::string_view name, std::int64_t expected) {
  const auto* attr = node.attribute(name);
  return attr == nullptr || (attr->type == lower::onnx::AttributeType::Int && attr->i == expected);
}

// For even inputs, the native output is already 2H×2W. The export's two Slice nodes for odd sizes remove
// nothing here: [0:2*dim:1] on the spatial axes, in any order.
bool exact_output(const Producers& nodes, const Initializers& initializers, const std::string& input,
                  const std::string& output, const std::string& depth) {
  const auto integer = [&](const std::string& name, bool scalar) {
    return integer_value(nodes, initializers, name, scalar);
  };
  const auto matches_bound = [&](const std::string& end, std::int64_t axis) {
    const auto* unsqueeze = operation_at(nodes, end, "Unsqueeze", 2);
    if (unsqueeze == nullptr || integer(unsqueeze->inputs[1], false) != 0) return false;
    const auto* multiply = operation_at(nodes, unsqueeze->inputs[0], "Mul", 2);
    if (multiply == nullptr) return false;
    const bool scale_first = integer(multiply->inputs[0], true) == 2;
    if (!scale_first && integer(multiply->inputs[1], true) != 2) return false;
    const auto* gather = operation_at(nodes, multiply->inputs[scale_first ? 1 : 0], "Gather", 2);
    if (gather == nullptr || !integer_attr(*gather, "axis", 0) || integer(gather->inputs[1], true) != axis)
      return false;
    const auto* shape = operation_at(nodes, gather->inputs[0], "Shape", 1);
    return shape != nullptr && through_identity(nodes, shape->inputs[0]) == input &&
           integer_attr(*shape, "start", 0) && integer_attr(*shape, "end", 4);
  };
  std::string current = through_identity(nodes, output);
  for (int count = 0; current != depth && count < 2; ++count) {
    const auto* slice = operation_at(nodes, current, "Slice", 5);
    if (slice == nullptr || integer(slice->inputs[1], false) != 0 || integer(slice->inputs[4], false) != 1)
      return false;
    const auto axis = integer(slice->inputs[3], false);
    if (!axis || (*axis != 2 && *axis != 3) || !matches_bound(slice->inputs[2], *axis)) return false;
    current = through_identity(nodes, slice->inputs[0]);
  }
  return current == depth;
}

std::expected<void, Refusal> check_graph_body(const Producers& producer, int block_count) {
  std::vector<std::string> needed{"/conv_1/conv_1.1/eval_conv/Conv_output_0"};
  for (int k = 1; k <= block_count; ++k) {
    needed.push_back(std::format("/block_{}/act1/Relu_output_0", k));
    needed.push_back(std::format("/block_{}/act1_1/Relu_output_0", k));
    needed.push_back(std::format("/block_{}/Mul_output_0", k));
  }
  needed.emplace_back("/conv_1/conv_1.0/Reshape_1_output_0");
  for (const std::string& name : needed)
    if (!producer.contains(name))
      return refuse(std::format(
          "tensor {} missing from the graph: this SPAN does not have the shape the kernels assume", name));
  const auto* reshape = producer.at("/conv_1/conv_1.0/Reshape_1_output_0");
  const lower::onnx::Node* transpose = nullptr;
  if (reshape->op_type == "Reshape" && !reshape->inputs.empty())
    transpose = producer_of(producer, reshape->inputs[0]);
  const lower::onnx::Attribute* perm =
      transpose != nullptr && transpose->op_type == "Transpose" ? transpose->attribute("perm") : nullptr;
  if (perm == nullptr || perm->ints != std::vector<std::int64_t>{0, 1, 3, 5, 2, 4})
    return refuse("unshuffle: this SPAN does not have the channel order the kernels assume");
  return check_body(producer, block_count);
}

std::expected<const lower::onnx::Node*, Refusal> check_concat(const lower::onnx::Graph& graph,
                                                              const Producers& producer, int block_count) {
  // The order of the four inputs of conv_cat's Concat: the kernels write slice 0 from conv_1, slice 1 from
  // the output of the last block, slice 2 from that of block 1 and slice 3 from the first Relu of the last
  // block. An input read through Identity nodes.
  const auto cat_conv = std::ranges::find_if(graph.nodes, [](const lower::onnx::Node& node) {
    return node.op_type == "Conv" && std::ranges::find(node.inputs, "conv_cat.weight") != node.inputs.end();
  });
  if (cat_conv == graph.nodes.end() || !compatible_conv(*cat_conv, 1) ||
      cat_conv->inputs[1] != "conv_cat.weight" || cat_conv->inputs[2] != "conv_cat.bias" ||
      cat_conv->outputs.size() != 1)
    return refuse("conv_cat: the 1x1 convolution and its bias are expected");
  const std::string cat_input = through_identity(producer, cat_conv->inputs[0]);
  const auto* concat = producer_of(producer, cat_input);
  const auto* axis = concat != nullptr ? concat->attribute("axis") : nullptr;
  if (concat == nullptr || !lower::onnx::is_default_domain(concat->domain) || concat->op_type != "Concat" ||
      concat->inputs.size() != 4 || axis == nullptr || axis->type != lower::onnx::AttributeType::Int ||
      (axis->i != 1 && axis->i != -3))
    return refuse("conv_cat: a Concat of four tensors on the channel axis is expected");
  const std::array<std::string, 4> expected_order{
      "/conv_1/conv_1.1/eval_conv/Conv_output_0", std::format("/block_{}/Mul_output_0", block_count),
      "/block_1/Mul_output_0", std::format("/block_{}/act1/Relu_output_0", block_count)};
  for (std::size_t i = 0; i < expected_order.size(); ++i) {
    const std::string got = through_identity(producer, concat->inputs[i]);
    if (got != expected_order[i])
      return refuse(
          std::format("conv_cat Concat: input {} \"{}\", \"{}\" expected (order of the "
                      "kernels)",
                      i, got, expected_order[i]));
  }
  return &*cat_conv;
}

std::expected<void, Refusal> check_graph(const lower::onnx::Graph& graph, const Initializers& init,
                                         int block_count) {
  // The graph: the tensors the kernels quantize exist, and the unshuffle and DepthToSpace are those the
  // kernels assume (channel = c·4 + a·2 + b; DepthToSpace(4) in CRD mode).
  Producers producer;
  for (const lower::onnx::Node& node : graph.nodes)
    for (const std::string& out : node.outputs) producer[out] = &node;
  if (auto ok = check_graph_body(producer, block_count); !ok) return ok;
  auto cat_conv = check_concat(graph, producer, block_count);
  if (!cat_conv) return std::unexpected(std::move(cat_conv.error()));
  const auto depth_to_space = std::ranges::find(graph.nodes, "DepthToSpace", &lower::onnx::Node::op_type);
  if (depth_to_space == graph.nodes.end() || depth_to_space->inputs.size() != 1 ||
      depth_to_space->outputs.size() != 1 || !lower::onnx::is_default_domain(depth_to_space->domain))
    return refuse("DepthToSpace missing from the graph");
  const auto* pixel = producer_of(producer, through_identity(producer, depth_to_space->inputs[0]));
  if (pixel == nullptr || !compatible_conv(*pixel, 3) || pixel->inputs[1] != "to_pixel.eval_conv.weight" ||
      pixel->inputs[2] != "to_pixel.eval_conv.bias" ||
      through_identity(producer, pixel->inputs[0]) != (*cat_conv)->outputs[0])
    return refuse("to_pixel: convolution from conv_cat to DepthToSpace expected");
  const lower::onnx::Attribute* block_size = depth_to_space->attribute("blocksize");
  const lower::onnx::Attribute* mode = depth_to_space->attribute("mode");
  if (block_size == nullptr || block_size->i != 4 || mode == nullptr || mode->s != "CRD")
    return refuse("DepthToSpace: blocksize 4 in CRD mode expected");
  if (!exact_output(producer, init, graph.inputs.front().name, graph.outputs.front().name,
                    depth_to_space->outputs.front()))
    return refuse("SPAN output: a spatial crop at twice the input size is expected");
  return {};
}

std::expected<int, Refusal> count_blocks(const lower::onnx::Graph& graph) {
  std::set<int> blocks;
  for (const Tensor& tensor : graph.initializers) {
    if (!tensor.name.starts_with("block_")) continue;
    int number = 0;
    const char* begin = tensor.name.c_str() + 6;
    const char* last = tensor.name.c_str() + tensor.name.size();
    const auto [end, error] = std::from_chars(begin, last, number);
    if (error == std::errc{} && end != last && *end == '.') blocks.insert(number);
  }
  const int block_count = static_cast<int>(blocks.size());
  if (std::clamp(block_count, kMinBlocks, kBlocks) != block_count || *blocks.begin() != 1 ||
      *blocks.rbegin() != block_count)
    return refuse(std::format("{} blocks, {} to {} expected (from 1)", block_count, kMinBlocks, kBlocks));
  return block_count;
}

}  // namespace

std::expected<Package, Refusal> package_from_onnx(const lower::onnx::Model& model) {
  const lower::onnx::Graph& graph = model.graph;
  if (graph.inputs.size() != 1 || graph.outputs.size() != 1)
    return refuse("a SPAN has one input and one output");
  Initializers init;
  for (const Tensor& tensor : graph.initializers) init[tensor.name] = &tensor;

  const auto find = [&](const std::string& name) -> const Tensor* {
    const auto it = init.find(name);
    return it == init.end() ? nullptr : it->second;
  };
  const Tensor* first = find("conv_1.1.eval_conv.weight");
  if (first == nullptr)
    return refuse("not an AnimeJaNai \"unshuffle\" SPAN (conv_1.1.eval_conv.weight missing)");
  // 64 channels (b8f64) or 48 (b5f48, stored in 64 with zeros).
  const std::int64_t channels = first->dims.size() == 4 ? first->dims[0] : 0;
  if ((channels != kChannels && channels != 48) ||
      first->dims != std::vector<std::int64_t>{channels, kUnshuffled, 3, 3})
    return refuse(std::format("conv_1 of shape {}: only SPANs with 48 or {} channels are taken",
                              shape_text(first->dims), kChannels));
  auto count = count_blocks(graph);
  if (!count) return std::unexpected(std::move(count.error()));
  const int block_count = *count;

  // shape: the model's shape; out_to, in_to: that of the package (64 channels); groups: see flat_padded.
  const auto conv = [&](const std::string& weight, const std::string& bias,
                        const std::vector<std::int64_t>& shape, Conv& out, bool three_by_three,
                        std::int64_t out_to, std::int64_t in_to,
                        std::size_t groups = 1) -> std::expected<void, Refusal> {
    const Tensor* w = find(weight);
    const Tensor* b = find(bias);
    if (w == nullptr) return refuse(std::format("{}: missing, {} expected", weight, shape_text(shape)));
    if (auto ok = check_weight(*w, weight, shape); !ok) return ok;
    if (b == nullptr || b->floats.size() != static_cast<std::size_t>(shape[0]))
      return refuse(std::format("{}: bias missing or of the wrong size", bias));
    out.weights = three_by_three ? krsc_padded(*w, out_to, in_to)
                                 : flat_padded(*w, static_cast<std::size_t>(out_to),
                                               static_cast<std::size_t>(in_to), groups);
    out.bias = bias_padded(b->floats, static_cast<std::size_t>(std::max(out_to, shape[0])));
    return {};
  };

  Package package;
  package.scales.fill(1.0F);
  package.blocks.resize(static_cast<std::size_t>(block_count));
  package.real_channels = static_cast<int>(channels);
  const std::int64_t c = channels;
  if (auto ok = conv("conv_1.1.eval_conv.weight", "conv_1.1.eval_conv.bias", {c, kUnshuffled, 3, 3},
                     package.first, true, kChannels, kUnshuffledPadded);
      !ok)
    return std::unexpected(std::move(ok.error()));
  for (int k = 1; k <= block_count; ++k) {
    Block& block = package.blocks[static_cast<std::size_t>(k - 1)];
    constexpr std::array<const char*, 3> kNames{"c1_r", "c2_r", "c3_r"};
    for (std::size_t i = 0; i < kNames.size(); ++i) {
      const std::string base = std::format("block_{}.{}.eval_conv", k, kNames[i]);
      if (auto ok =
              conv(base + ".weight", base + ".bias", {c, c, 3, 3}, block.conv[i], true, kChannels, kChannels);
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
    const std::string att = std::format("block_{}.att_conv", k);
    if (auto ok =
            conv(att + ".weight", att + ".bias", {c, c, 1, 1}, block.attention, false, kChannels, kChannels);
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  if (auto ok = conv("conv_cat.weight", "conv_cat.bias", {c, 4 * c, 1, 1}, package.concat, false, kChannels,
                     kConcatChannels, 4);
      !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = conv("to_pixel.eval_conv.weight", "to_pixel.eval_conv.bias", {kPixelChannels, c, 3, 3},
                     package.pixel, true, kPixelChannels, kChannels);
      !ok)
    return std::unexpected(std::move(ok.error()));

  if (auto ok = check_graph(graph, init, block_count); !ok) return std::unexpected(std::move(ok.error()));
  return package;
}

std::expected<Package, Refusal> package_from_onnx_file(const std::filesystem::path& path) {
  const auto bytes = core::read_binary_file(path, kMaxOnnxBytes);
  if (!bytes) {
    const bool truncated = bytes.error().kind == core::BinaryReadError::Kind::Truncated;
    return std::unexpected(
        Refusal{RefusalCode::FileUnreadable,
                (truncated ? "SPAN model truncated: " : "SPAN model unreadable: ") + core::to_utf8(path)});
  }
  auto model = lower::onnx::read_onnx(*bytes);
  if (!model) return std::unexpected(std::move(model.error()));
  return package_from_onnx(*model);
}

}  // namespace kirari::gpu::span_fp8
