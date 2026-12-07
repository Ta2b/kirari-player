#include "onnx/onnx_conv_node.h"

#include <cstdint>
#include <string>

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

// Un attribut INTS : celui du nœud, ou absent (implicit : la valeur par défaut d'ONNX qu'il prendrait).
bool ints_are(const ir::Node& node, std::string_view name, const std::vector<std::int64_t>& want,
              const std::vector<std::int64_t>& implicit) {
  const ir::Attribute* a = onnx_attribute(node, name);
  return a != nullptr ? a->ints == want : implicit == want;
}

// Le nœud qui écrit tensor s'il fait op et ne lit que inputs entrées, sinon nul.
const ir::Node* made(const OnnxView& view, std::string_view tensor, std::string_view op, std::size_t inputs) {
  const ir::Node* n = view.producer(tensor);
  return n != nullptr && n->op_type == op && n->inputs.size() == inputs && n->outputs.size() == 1 ? n
                                                                                                  : nullptr;
}

}  // namespace

const char* onnx_conv_problem(const ir::Node& node, int kernel, int stride, int pad) {
  const std::int64_t k = kernel, s = stride, p = pad;
  if (const ir::Attribute* shape = onnx_attribute(node, "kernel_shape");
      shape != nullptr && shape->ints != std::vector{k, k})
    return "kernel_shape";
  if (!ints_are(node, "strides", {s, s}, {1, 1})) return "strides";
  if (!ints_are(node, "pads", {p, p, p, p}, {0, 0, 0, 0})) return "pads";
  if (!ints_are(node, "dilations", {1, 1}, {1, 1})) return "dilations";
  if (const ir::Attribute* group = onnx_attribute(node, "group"); group != nullptr && group->i != 1)
    return "group";
  if (const ir::Attribute* pad_mode = onnx_attribute(node, "auto_pad");
      pad_mode != nullptr && pad_mode->s != "NOTSET")
    return "auto_pad";
  if (node.op_type == "ConvTranspose") {
    if (!ints_are(node, "output_padding", {0, 0}, {0, 0})) return "output_padding";
    if (onnx_attribute(node, "output_shape") != nullptr) return "output_shape";
  }
  return nullptr;
}

std::vector<const ir::Node*> onnx_convs_of(const OnnxView& view, std::string_view weight,
                                           std::string_view bias, std::string_view op) {
  std::vector<const ir::Node*> convs = view.readers(weight);
  for (const ir::Node* n : convs) {
    if (n->op_type != op || n->inputs.size() != 3 || n->inputs[1] != weight || n->inputs[2] != bias ||
        n->outputs.size() != 1)
      return {};
  }
  return convs;
}

const ir::Node* onnx_sum_of(const OnnxView& view, std::string_view out, std::string_view skip) {
  const auto readers = view.readers(out);
  if (readers.size() != 1) return nullptr;
  const ir::Node* sum = readers[0];
  if (sum->op_type != "Add" || sum->inputs.size() != 2 || sum->outputs.size() != 1) return nullptr;
  const bool pair =
      (sum->inputs[0] == out && sum->inputs[1] == skip) || (sum->inputs[0] == skip && sum->inputs[1] == out);
  return pair ? sum : nullptr;
}

std::optional<OnnxPrelu> onnx_prelu(const OnnxView& view, std::string_view tensor) {
  const ir::Node* sub = made(view, tensor, "Sub", 2);
  if (sub == nullptr) return std::nullopt;
  const ir::Node* positive = made(view, sub->inputs[0], "Relu", 1);
  const ir::Node* mul = made(view, sub->inputs[1], "Mul", 2);
  if (positive == nullptr || mul == nullptr) return std::nullopt;
  // La pente d'un côté du Mul, Relu(Neg(x)) de l'autre, dans un ordre ou l'autre.
  for (int side = 0; side < 2; ++side) {
    const std::optional<float> slope = view.scalar(mul->inputs[static_cast<std::size_t>(side)]);
    const ir::Node* negative = made(view, mul->inputs[static_cast<std::size_t>(1 - side)], "Relu", 1);
    const ir::Node* neg = negative != nullptr ? made(view, negative->inputs[0], "Neg", 1) : nullptr;
    if (slope && neg != nullptr && neg->inputs[0] == positive->inputs[0])
      return OnnxPrelu{.slope = *slope, .input = positive->inputs[0]};
  }
  return std::nullopt;
}

}  // namespace kirari::onnx
