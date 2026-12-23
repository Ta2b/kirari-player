// What the RIFE, DistilDRBA and TemporalFix splits share: the graph's index by node name and by tensor, the
// reading of a text attribute, the name of a block node and the cut into pieces. Internal to onnx/.
#pragma once

#include <cstddef>
#include <expected>
#include <format>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "onnx/node_arity.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx::split {

// The graph indexed by node name and by produced tensor.
class Index {
 public:
  explicit Index(const OnnxGraph& graph) : graph_(graph) {
    for (const OnnxFullNode& node : graph.nodes) {
      by_name_.emplace(node.name, &node);
      for (const std::string& output : node.outputs) producer_.emplace(output, &node);
    }
  }
  // The node of this name, if it does this operator when one is given.
  const OnnxFullNode* named(const std::string& name, std::string_view op = {}) const {
    const auto found = by_name_.find(name);
    return found != by_name_.end() && (op.empty() || found->second->op_type == op) &&
                   has_arity(*found->second)
               ? found->second
               : nullptr;
  }
  const OnnxFullNode* producer(const std::string& tensor) const {
    const auto found = producer_.find(tensor);
    return found != producer_.end() ? found->second : nullptr;
  }
  // The tensor from before the Casts that produce it: tools/rife/convert_rife_fp16.py surrounds Resize and
  // GridSample with FP16 ↔ FP32 Casts, which the kernels do not have to redo. Bounded: the decoder accepts a
  // Cast that reads itself.
  const std::string& uncast(const std::string& tensor) const {
    const std::string* at = &tensor;
    for (int hops = 0; hops < 16; ++hops) {
      const OnnxFullNode* node = producer(*at);
      if (node == nullptr || node->op_type != "Cast" || node->inputs.empty()) break;
      at = &node->inputs[0];
    }
    return *at;
  }
  // The producer of the tensor, Casts skipped.
  const OnnxFullNode* source(const std::string& tensor) const { return producer(uncast(tensor)); }
  // The tensor and everything it depends on, step by step up to the graph's inputs.
  std::set<std::string, std::less<>> ancestors(const std::string& tensor) const {
    std::set<std::string, std::less<>> seen;
    std::vector<std::string> pending{tensor};
    while (!pending.empty()) {
      std::string current = std::move(pending.back());
      pending.pop_back();
      if (!seen.insert(current).second) continue;
      const OnnxFullNode* node = producer(current);
      if (node == nullptr) continue;
      for (const std::string& input : node->inputs) {
        if (!input.empty()) pending.push_back(input);
      }
    }
    return seen;
  }
  // The values of the constant tensor, empty if it is not one.
  const std::vector<double>& constant(const std::string& tensor) const {
    static const std::vector<double> none;
    const auto found = graph_.constants.find(tensor);
    return found != graph_.constants.end() ? found->second : none;
  }

 private:
  const OnnxGraph& graph_;
  std::map<std::string, const OnnxFullNode*, std::less<>> by_name_;
  std::map<std::string, const OnnxFullNode*, std::less<>> producer_;
};

inline bool text_is(const OnnxFullNode& node, std::string_view attribute, std::string_view value) {
  const OnnxAttribute* found = node.attribute(attribute);
  return found != nullptr && found->text && *found->text == value;
}

inline std::string block_name(int b, std::string_view tail) {
  return std::format("/block{}/{}", b, tail);
}

// The cuts made from one decoding of the model, as the pieces (name, model) of a split.
template <class Piece>
std::expected<std::vector<Piece>, Refusal> cut_pieces(std::span<const std::byte> model,
                                                      std::vector<SplitPiece> cuts) {
  auto models = extract_subgraphs(model, cuts);
  if (!models) return std::unexpected(std::move(models.error()));
  std::vector<Piece> pieces;
  pieces.reserve(cuts.size());
  for (std::size_t i = 0; i < cuts.size(); ++i)
    pieces.push_back({.name = std::move(cuts[i].name), .model = std::move((*models)[i])});
  return pieces;
}

}  // namespace kirari::onnx::split
