// GridSample grids in FP32 (passes.h, promote_grid_chains).
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Between the grid's sum and GridSample: nodes that move or convert, without computation.
bool carries(OpKind op) {
  switch (op) {
    case OpKind::Cast:
    case OpKind::Transpose:
    case OpKind::Concat:
    case OpKind::Reshape:
    case OpKind::Unsqueeze:
    case OpKind::Squeeze:
    case OpKind::Identity:
      return true;
    default:
      return false;
  }
}

class Chains {
 public:
  explicit Chains(Graph& graph)
      : graph_(graph), producers_(producers(graph)), seen_(graph.tensors.size(), false) {}

  // From a GridSample's grid upstream: the nodes that carry it, up to its sum.
  void carried(TensorId id) {
    if (!enter(id)) return;
    Node& node = graph_.nodes[producers_[id]];
    if (carries(node.op)) {
      promote(id);
      const std::size_t count = node.op == OpKind::Concat ? node.inputs.size() : 1;
      for (std::size_t k = 0; k < count; ++k) carried(node.inputs[k]);
    } else if (node.op == OpKind::Add || node.op == OpKind::Sub) {
      // The sum base + flow × step: this is what does not fit in float16.
      promote(id);
      for (const TensorId in : node.inputs) term(in);
    }
  }

  int promoted() const { return promoted_; }

  // A node only reads floats of a single type: in front of each input still in float16 of a node moved to
  // float (the flow in front of its product, a constant base), a Cast to float, exact.
  void cast_inputs() {
    std::vector<Node> nodes;
    nodes.reserve(graph_.nodes.size());
    for (Node& node : graph_.nodes) {
      const bool lifted = node.op != OpKind::Cast && !node.outputs.empty() && touched(node.outputs[0]);
      for (TensorId& in : node.inputs) {
        if (!lifted || in == kNoTensor || graph_.tensors[in].type != DataType::F16) continue;
        std::string name =
            graph_.tensors[in].name + "/grille32";  // before add_tensor, which moves the tensors
        const TensorId cast = add_tensor(graph_, Tensor{.name = name,
                                                        .kind = TensorKind::Activation,
                                                        .type = DataType::F32,
                                                        .dims = graph_.tensors[in].dims,
                                                        .known = graph_.tensors[in].known});
        nodes.push_back(Node{.name = std::move(name),
                             .op = OpKind::Cast,
                             .attrs = CastAttrs{.to = DataType::F32},
                             .inputs = {in},
                             .outputs = {cast}});
        in = cast;
      }
      nodes.push_back(std::move(node));
    }
    graph_.nodes = std::move(nodes);
  }

 private:
  bool enter(TensorId id) {
    if (id == kNoTensor || seen_[id] || producers_[id] == kNoNode) return false;
    seen_[id] = true;
    return graph_.tensors[id].type != DataType::I64;
  }

  // A term of the sum: the base, behind its Casts, or the product flow × step, whose factors keep their type
  // (the flow is float16 data, only a Cast that would round the step is lifted).
  void term(TensorId id) {
    if (!enter(id)) return;
    const Node& node = graph_.nodes[producers_[id]];
    if (node.op == OpKind::Cast) {
      promote(id);
      term(node.inputs[0]);
    } else if (node.op == OpKind::Mul) {
      promote(id);
      for (const TensorId in : node.inputs) {
        if (in != kNoTensor && producers_[in] != kNoNode && graph_.nodes[producers_[in]].op == OpKind::Cast)
          promote(in);
      }
    }
  }

  // The tensor moves to float; the Cast that wrote it in float16 no longer rounds it.
  void promote(TensorId id) {
    Tensor& tensor = graph_.tensors[id];
    if (tensor.type != DataType::F16 || tensor.kind != TensorKind::Activation) return;
    tensor.type = DataType::F32;
    touched_.push_back(id);
    Node& node = graph_.nodes[producers_[id]];
    if (node.op == OpKind::Cast) std::get<CastAttrs>(node.attrs).to = DataType::F32;
    ++promoted_;
  }

  bool touched(TensorId id) const { return std::ranges::find(touched_, id) != touched_.end(); }

  Graph& graph_;
  std::vector<TensorId> touched_;
  std::vector<std::size_t> producers_;
  std::vector<bool> seen_;
  int promoted_ = 0;
};

}  // namespace

int promote_grid_chains(Graph& graph) {
  Chains chains(graph);
  for (const Node& node : graph.nodes) {
    if (node.op == OpKind::GridSample && node.inputs.size() > 1) chains.carried(node.inputs[1]);
  }
  if (chains.promoted() > 0) chains.cast_inputs();
  return chains.promoted();
}

}  // namespace kirari::lower
