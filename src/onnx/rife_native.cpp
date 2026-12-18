#include "onnx/rife_native.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <utility>

#include "lower/onnx_model.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

std::unexpected<Refusal> unknown(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::FieldMissing, "RIFE natif : morceau non reconnu : " + std::move(detail)});
}

// The integers of an INTS attribute, or fallback if it is missing.
std::vector<std::int64_t> ints_of(const ir::Node& node, std::string_view name,
                                  const std::vector<std::int64_t>& fallback) {
  const ir::Attribute* found = node.attribute(name);
  return found != nullptr ? found->ints : fallback;
}

bool all_equal(const std::vector<std::int64_t>& values, std::int64_t want, std::size_t count) {
  return values.size() == count && std::ranges::all_of(values, [want](std::int64_t v) { return v == want; });
}

// Where the last layer stands: convolution alone, scaling, residual addition, activation.
enum class Stage : std::uint8_t { Conv, Scaled, Added, Activated };

struct Walk {
  std::map<std::string, const ir::Tensor*, std::less<>> constants;
  std::map<std::string, std::vector<const ir::Node*>, std::less<>> readers;
  std::vector<RifeNativeLayer> layers;
  std::vector<std::string> layer_input;  // the tensor read by each layer (the residual adds it)
  Stage stage = Stage::Activated;

  const ir::Tensor* constant(const std::string& name) const {
    const auto found = constants.find(name);
    return found != constants.end() ? found->second : nullptr;
  }
};

// Per-channel values of a constant applied to an N×C×H×W activation: a single repeated value (all its
// dimensions 1), or cout values of shape C×1×1 or 1×C×1×1. ONNX broadcasting lays a shape C (or 1×1×1×C)
// along the width, not the channels: refused, like any other. Empty if refused.
std::vector<float> per_channel(const ir::Tensor& tensor, int cout) {
  const std::vector<std::int64_t>& d = tensor.dims;
  if (d.size() > 4) return {};
  if (tensor.floats.size() == 1 && std::ranges::all_of(d, [](std::int64_t v) { return v == 1; }))
    return std::vector<float>(static_cast<std::size_t>(cout), tensor.floats[0]);
  const bool channels = (d.size() == 3 && d[0] == cout && d[1] == 1 && d[2] == 1) ||
                        (d.size() == 4 && d[0] == 1 && d[1] == cout && d[2] == 1 && d[3] == 1);
  if (channels && tensor.floats.size() == static_cast<std::size_t>(cout)) return tensor.floats;
  return {};
}

// The attributes of a 3 × 3 Conv (or 1 × 1, kernel 1) or of a 4 × 4 ConvTranspose that the kernels do: a
// single group, or as many as channels (per channel, groups), edge 1 (0 for 1 × 1), without dilation or
// auto_pad, stride 1 or 2 (2 for the transposed one, without output_padding or output_shape, which would make
// the edges ignored; 1 for 1 × 1). The stride, or 0.
int conv_stride(const ir::Node& node, bool transposed, int kernel, std::int64_t groups) {
  const ir::Attribute* group = node.attribute("group");
  const ir::Attribute* auto_pad = node.attribute("auto_pad");
  const std::int64_t g = group != nullptr ? group->i : 1;
  if ((g != 1 && (g != groups || transposed || kernel != 3)) ||
      (auto_pad != nullptr && auto_pad->s != "NOTSET"))
    return 0;
  const std::vector<std::int64_t> strides = ints_of(node, "strides", {1, 1});
  if (!all_equal(ints_of(node, "pads", {0, 0, 0, 0}), kernel == 1 ? 0 : 1, 4) ||
      !all_equal(ints_of(node, "dilations", {1, 1}), 1, 2) || strides.size() != 2 || strides[0] != strides[1])
    return 0;
  const auto stride = static_cast<int>(strides[0]);
  if (transposed)
    return stride == 2 && all_equal(ints_of(node, "output_padding", {0, 0}), 0, 2) &&
                   node.attribute("output_shape") == nullptr
               ? 2
               : 0;
  if (kernel == 1) return stride == 1 ? 1 : 0;
  return stride == 1 || stride == 2 ? stride : 0;
}

// The ONNX weights ([cout][cin][k][k], or [cin][cout][k][k] for the transposed one) stored [cout][k²][cin].
std::vector<float> reorder(const std::vector<float>& from, const RifeNativeLayer& layer) {
  const auto taps = static_cast<std::size_t>(layer.kernel) * static_cast<std::size_t>(layer.kernel);
  const auto cin = static_cast<std::size_t>(layer.cin);
  const auto cout = static_cast<std::size_t>(layer.cout);
  std::vector<float> out(from.size());
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t t = 0; t < taps; ++t) {
        const std::size_t at = layer.transposed ? (c * cout + o) * taps + t : (o * cin + c) * taps + t;
        out[(o * taps + t) * cin + c] = from[at];
      }
  return out;
}

// A 1 × 1 Conv (stored as 3 × 3, its only tap at the center) or a per-channel one (stored as a diagonal 3 ×
// 3), as a layer of [cout][9][cin]; otherwise the weights as they are.
std::vector<float> expand(const ir::Tensor& weight, const RifeNativeLayer& layer, bool depthwise) {
  const auto cin = static_cast<std::size_t>(layer.cin);
  const auto cout = static_cast<std::size_t>(layer.cout);
  if (!depthwise && weight.dims[2] == layer.kernel) return reorder(weight.floats, layer);
  std::vector<float> out(cout * 9 * cin, 0.0F);
  for (std::size_t o = 0; o < cout; ++o) {
    if (depthwise) {
      for (std::size_t t = 0; t < 9; ++t) out[(o * 9 + t) * cin + o] = weight.floats[o * 9 + t];
    } else {
      for (std::size_t c = 0; c < cin; ++c) out[(o * 9 + 4) * cin + c] = weight.floats[o * cin + c];
    }
  }
  return out;
}

// A 1 × 1 Conv that follows a convolution with nothing between them (the separable convolution: per channel
// then 1 × 1): folded into the previous layer, W'[o] = Σ_m P[o][m] W[m], b'[o] = Σ_m P[o][m] b[m] + c[o].
// Exact computation in reals; the kernels see a single 3 × 3 convolution.
std::expected<void, Refusal> fold_pointwise(Walk& walk, const ir::Node& node, const ir::Tensor& weight,
                                            const std::vector<float>& bias) {
  RifeNativeLayer& last = walk.layers.back();
  const auto mid = static_cast<std::size_t>(last.cout);
  const auto cout = static_cast<std::size_t>(weight.dims[0]);
  if (last.transposed || static_cast<std::size_t>(weight.dims[1]) != mid)
    return unknown(node.name + " : 1 × 1 qui ne suit pas une convolution 3 × 3");
  const std::size_t row = 9U * static_cast<std::size_t>(last.cin);
  std::vector<float> folded(cout * row);
  std::vector<float> folded_bias(cout);
  for (std::size_t o = 0; o < cout; ++o) {
    double b = bias[o];
    for (std::size_t m = 0; m < mid; ++m) b += static_cast<double>(weight.floats[o * mid + m]) * last.bias[m];
    folded_bias[o] = static_cast<float>(b);
    for (std::size_t i = 0; i < row; ++i) {
      double sum = 0.0;
      for (std::size_t m = 0; m < mid; ++m)
        sum += static_cast<double>(weight.floats[o * mid + m]) * last.weights[m * row + i];
      folded[o * row + i] = static_cast<float>(sum);
    }
  }
  last.cout = static_cast<int>(cout);
  last.weights = std::move(folded);
  last.bias = std::move(folded_bias);
  return {};  // stage stays Conv: the scale, the residual and the activation follow
}

// The bias of a convolution (cout values), or zeros without bias.
std::expected<std::vector<float>, Refusal> conv_bias(const Walk& walk, const ir::Node& node,
                                                     std::size_t cout) {
  if (node.inputs.size() < 3 || node.inputs[2].empty()) return std::vector<float>(cout, 0.0F);
  const ir::Tensor* b = walk.constant(node.inputs[2]);
  if (b == nullptr || b->floats.size() != cout) return unknown(node.name + " : biais");
  return b->floats;
}

// The shape of the weights: 1 × 1 (pointwise), per channel ([C][1][3][3], as many groups as channels), or
// full; the stride and the channels filled into layer. Returns the size of the kernel read (1, 3 or 4).
std::expected<int, Refusal> conv_shape(const ir::Node& node, const ir::Tensor* weight, RifeNativeLayer& layer,
                                       bool& depthwise) {
  if (weight == nullptr || weight->dims.size() != 4)
    return unknown(node.name + std::format(" : poids constants {0}×{0} attendus", layer.kernel));
  const std::vector<std::int64_t>& d = weight->dims;
  const bool pointwise = !layer.transposed && d[2] == 1 && d[3] == 1;
  const int kernel = pointwise ? 1 : layer.kernel;
  if (d[2] != kernel || d[3] != kernel)
    return unknown(node.name + std::format(" : poids constants {0}×{0} attendus", layer.kernel));
  // Per channel: one input per output, and as many groups as outputs (without group, a full one with one
  // input).
  const ir::Attribute* group = node.attribute("group");
  depthwise =
      !layer.transposed && !pointwise && d[1] == 1 && d[0] > 1 && group != nullptr && group->i == d[0];
  layer.stride = conv_stride(node, layer.transposed, kernel, depthwise ? d[0] : 1);
  if (layer.stride == 0) return unknown(node.name + " : groupes, bords, dilatation ou pas");
  layer.cout = static_cast<int>(layer.transposed ? d[1] : d[0]);
  layer.cin = static_cast<int>(depthwise || layer.transposed ? d[0] : d[1]);
  const std::size_t per_out = depthwise ? 1U : static_cast<std::size_t>(layer.transposed ? d[0] : d[1]);
  if (layer.cin < 1 || layer.cout < 1 ||
      weight->floats.size() !=
          per_out * static_cast<std::size_t>(layer.cout) * static_cast<std::size_t>(kernel * kernel))
    return unknown(node.name + " : taille des poids");
  return kernel;
}

std::expected<void, Refusal> add_conv(Walk& walk, const ir::Node& node, const std::string& input) {
  RifeNativeLayer layer;
  layer.transposed = node.op_type == "ConvTranspose";
  layer.kernel = layer.transposed ? 4 : 3;
  const ir::Tensor* weight = node.inputs.size() >= 2 ? walk.constant(node.inputs[1]) : nullptr;
  bool depthwise = false;
  const auto kernel = conv_shape(node, weight, layer, depthwise);
  if (!kernel) return std::unexpected(kernel.error());
  auto bias = conv_bias(walk, node, static_cast<std::size_t>(layer.cout));
  if (!bias) return std::unexpected(std::move(bias.error()));
  if (*kernel == 1 && walk.stage == Stage::Conv && !walk.layers.empty())
    return fold_pointwise(walk, node, *weight, *bias);
  layer.weights = expand(*weight, layer, depthwise);
  layer.bias = std::move(*bias);
  walk.layers.push_back(std::move(layer));
  walk.layer_input.push_back(input);
  walk.stage = Stage::Conv;
  return {};
}

// An activation after the convolution (or after its residual addition).
std::expected<void, Refusal> add_activation(Walk& walk, const ir::Node& node) {
  RifeNativeLayer& last = walk.layers.back();
  const bool after_add = walk.stage == Stage::Added;
  if (!(walk.stage == Stage::Conv || after_add)) return unknown(node.name + " : activation mal placée");
  if (node.op_type == "LeakyRelu") {
    const ir::Attribute* alpha = node.attribute("alpha");
    last.slope.assign(static_cast<std::size_t>(last.cout), alpha != nullptr ? alpha->f : 0.01F);
  } else if (node.op_type == "Relu") {
    last.slope.assign(static_cast<std::size_t>(last.cout), 0.0F);
  } else {  // PRelu
    const ir::Tensor* slope = node.inputs.size() == 2 ? walk.constant(node.inputs[1]) : nullptr;
    last.slope = slope != nullptr ? per_channel(*slope, last.cout) : std::vector<float>{};
    if (last.slope.empty()) return unknown(node.name + " : pente de PRelu");
  }
  walk.stage = Stage::Activated;
  return {};
}

// Mul by a per-channel constant (a ResConv's beta), then Add of the convolution's input.
std::expected<void, Refusal> add_residual_part(Walk& walk, const ir::Node& node, const std::string& current) {
  RifeNativeLayer& last = walk.layers.back();
  if (node.inputs.size() != 2) return unknown(node.name + " : deux entrées attendues");
  const std::string& other = node.inputs[0] == current ? node.inputs[1] : node.inputs[0];
  if (node.op_type == "Mul") {
    const ir::Tensor* factor = walk.constant(other);
    if (walk.stage != Stage::Conv || factor == nullptr) return unknown(node.name + " : Mul mal placé");
    last.scale = per_channel(*factor, last.cout);
    if (last.scale.empty()) return unknown(node.name + " : facteur du Mul");
    walk.stage = Stage::Scaled;
    return {};
  }
  if ((walk.stage != Stage::Conv && walk.stage != Stage::Scaled) || other != walk.layer_input.back() ||
      last.cin != last.cout)
    return unknown(node.name + " : Add qui n'est pas le résiduel de la convolution");
  if (last.scale.empty()) last.scale.assign(static_cast<std::size_t>(last.cout), 1.0F);
  walk.stage = Stage::Added;
  return {};
}

// The constants (initializers and Constant nodes) and the readers of each computed tensor.
void index_graph(const ir::Graph& graph, Walk& walk) {
  for (const ir::Tensor& t : graph.initializers) walk.constants.emplace(t.name, &t);
  for (const ir::Node& node : graph.nodes) {
    if (node.op_type == "Constant" && node.outputs.size() == 1) {
      const ir::Attribute* value = node.attribute("value");
      if (value != nullptr && value->tensors.size() == 1)
        walk.constants.emplace(node.outputs[0], &value->tensors[0]);
      continue;
    }
    for (const std::string& input : node.inputs) {
      if (!input.empty() && !walk.constants.contains(input)) walk.readers[input].push_back(&node);
    }
  }
}

// The node that follows current in the chain: its only reader, or the convolution of a ResConv whose addition
// is the other reader. Null otherwise.
const ir::Node* next_node(const Walk& walk, const std::string& current) {
  const auto found = walk.readers.find(current);
  if (found == walk.readers.end()) return nullptr;
  const std::vector<const ir::Node*>& next = found->second;
  if (next.size() == 1) return next[0];
  if (next.size() != 2) return nullptr;
  if (next[0]->op_type == "Conv" && next[1]->op_type == "Add") return next[0];
  if (next[1]->op_type == "Conv" && next[0]->op_type == "Add") return next[1];
  return nullptr;
}

std::expected<void, Refusal> step(Walk& walk, const ir::Node& node, const std::string& current) {
  const std::string& op = node.op_type;
  if (op == "Conv" || op == "ConvTranspose") {
    if (walk.stage == Stage::Scaled || walk.stage == Stage::Added)
      return unknown(node.name + " : résiduel sans activation");
    return add_conv(walk, node, current);
  }
  if (op == "Cast" || op == "Identity") return {};
  if (walk.layers.empty()) return unknown(node.name + " : " + op + " avant la première convolution");
  if (op == "LeakyRelu" || op == "Relu" || op == "PRelu") return add_activation(walk, node);
  if (op == "Mul" || op == "Add") return add_residual_part(walk, node, current);
  return unknown(node.name + " : opérateur " + op);
}

}  // namespace

std::expected<std::vector<RifeNativeLayer>, Refusal> rife_native_layers(std::span<const std::byte> piece) {
  auto model = ir::read_onnx(piece);
  if (!model) return std::unexpected(std::move(model.error()));
  const ir::Graph& graph = model->graph;
  Walk walk;
  index_graph(graph, walk);
  std::vector<std::string> inputs;
  for (const ir::ValueInfo& info : graph.inputs) {
    if (!walk.constants.contains(info.name)) inputs.push_back(info.name);
  }
  if (inputs.size() != 1 || graph.outputs.size() != 1) return unknown("une entrée et une sortie attendues");
  std::string current = inputs[0];
  for (std::size_t steps = 0; current != graph.outputs[0].name; ++steps) {
    const ir::Node* node = next_node(walk, current);
    if (node == nullptr || node->outputs.size() != 1 || steps > graph.nodes.size())
      return unknown("chaîne coupée ou embranchement après " + current);
    if (!ir::is_default_domain(node->domain)) return unknown(node->name + " : domaine");
    if (auto ok = step(walk, *node, current); !ok) return std::unexpected(std::move(ok.error()));
    current = node->outputs[0];
  }
  // A Mul not followed by its Add, or a residual without activation, at the end of the piece.
  if (walk.stage == Stage::Scaled || walk.stage == Stage::Added)
    return unknown("résiduel inachevé à la fin du morceau");
  return std::move(walk.layers);
}

std::expected<void, Refusal> rife_native_check(std::span<const RifeNativeLayer> layers, int in_channels,
                                               int out_channels) {
  if (layers.size() < 2) return unknown("au moins une convolution et la transposée");
  int channels = in_channels;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const RifeNativeLayer& layer = layers[i];
    const bool last = i + 1 == layers.size();
    if (layer.cin != channels)
      return unknown(std::format("couche {} : {} canaux d'entrée au lieu de {}", i, layer.cin, channels));
    if (layer.transposed != last)
      return unknown(std::format("couche {} : la transposée n'est qu'à la fin", i));
    if (last && (layer.cout != out_channels || !layer.slope.empty() || !layer.scale.empty()))
      return unknown(std::format("transposée à {} canaux sans activation attendue", out_channels));
    if (!layer.scale.empty() && layer.cin != layer.cout)
      return unknown(std::format("couche {} : résiduel", i));
    channels = layer.cout;
  }
  return {};
}

std::expected<void, Refusal> conv_chain_check(std::span<const RifeNativeLayer> layers, int in_channels,
                                              int out_channels) {
  if (layers.empty()) return unknown("au moins une convolution");
  int channels = in_channels;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const RifeNativeLayer& layer = layers[i];
    if (layer.cin != channels)
      return unknown(std::format("couche {} : {} canaux d'entrée au lieu de {}", i, layer.cin, channels));
    if (layer.transposed) return unknown(std::format("couche {} : transposée", i));
    if (!layer.scale.empty() && layer.cin != layer.cout)
      return unknown(std::format("couche {} : résiduel", i));
    channels = layer.cout;
  }
  if (channels != out_channels)
    return unknown(std::format("{} canaux de sortie au lieu de {}", channels, out_channels));
  return {};
}

}  // namespace kirari::onnx
