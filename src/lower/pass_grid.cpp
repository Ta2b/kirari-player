// Positions in FP32 (passes.h): the grids of the GridSamples (promote_grid_chains) and the sums of positions
// that a softmax weighs (promote_position_sums).
#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Nodes that move or convert values, without computation.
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

// The tensor moves to float; the Cast that wrote it in float16 no longer rounds it.
void to_float(Tensor& tensor, Node& producer) {
  tensor.type = DataType::F32;
  if (producer.op == OpKind::Cast) std::get<CastAttrs>(producer.attrs).to = DataType::F32;
}

// A Cast of id to type, which writes the tensor out.
Node cast_node(const Graph& graph, TensorId id, TensorId out, DataType type) {
  return Node{.name = graph.tensors[out].name,
              .op = OpKind::Cast,
              .attrs = CastAttrs{.to = type},
              .inputs = {id},
              .outputs = {out}};
}

// The same tensor in float, still without a producer.
TensorId float_twin(Graph& graph, TensorId id) {
  const Tensor& tensor = graph.tensors[id];
  Tensor twin{.name = tensor.name + "/f32",
              .kind = TensorKind::Activation,
              .type = DataType::F32,
              .dims = tensor.dims,
              .known = tensor.known};
  return add_tensor(graph, std::move(twin));
}

// A node only reads floats of a single type: in front of each input still in float16 of a node moved to
// float (the flow in front of its product, a constant base), a Cast to float, exact.
void cast_inputs(Graph& graph, std::vector<Node>& nodes, const std::vector<std::size_t>& lifted) {
  std::vector<bool> lift(nodes.size(), false);
  for (const std::size_t k : lifted) lift[k] = nodes[k].op != OpKind::Cast;
  std::vector<Node> out;
  out.reserve(nodes.size());
  // One Cast per float16 tensor, however many lifted nodes read it: written before its first reader.
  std::unordered_map<TensorId, TensorId> made;
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    Node& node = nodes[k];
    for (TensorId& in : node.inputs) {
      if (!lift[k] || in == kNoTensor || graph.tensors[in].type != DataType::F16) continue;
      const auto [found, fresh] = made.try_emplace(in, kNoTensor);
      if (fresh) {
        found->second = float_twin(graph, in);
        out.push_back(cast_node(graph, in, found->second, DataType::F32));
      }
      in = found->second;
    }
    out.push_back(std::move(node));
  }
  nodes = std::move(out);
}

// --- The grids of the GridSamples ---

class Chains {
 public:
  explicit Chains(Graph& graph)
      : graph_(graph),
        producers_(producers(graph)),
        readers_(consumers(graph)),
        seen_(graph.tensors.size(), false),
        marked_(graph.tensors.size(), false),
        visited_(graph.nodes.size(), false) {}

  // --- Marking the chains ---

  // From a GridSample's grid upstream: the nodes that carry it, up to its sum.
  void carried(TensorId id) {
    if (!enter(id)) return;
    const Node& node = graph_.nodes[producers_[id]];
    if (carries(node.op)) {
      mark(id);
      const std::size_t count = node.op == OpKind::Concat ? node.inputs.size() : 1;
      for (std::size_t k = 0; k < count; ++k) carried(node.inputs[k]);
    } else if (node.op == OpKind::Add || node.op == OpKind::Sub) {
      // The sum base + flow × step: this is what does not fit in float16.
      mark(id);
      for (const TensorId in : node.inputs) term(in);
    }
  }

  // --- Moving them to float ---

  // A marked tensor whose readers are all in the chain changes type in place. One that something else also
  // reads (a Conv that takes the flow, a graph output, a node whose output had to stay in float16) keeps its
  // float16 for them: the chain reads a float twin, written by a copy of its producer. Nodes are in
  // topological order, so going backwards decides each reader before the tensor it reads.
  int apply() {
    std::vector<bool> twinned(graph_.tensors.size(), false);
    int moved = 0;
    for (std::size_t n = graph_.nodes.size(); n-- > 0;) {
      const Node& node = graph_.nodes[n];
      if (node.outputs.size() != 1 || !marked_[node.outputs[0]]) continue;
      const TensorId id = node.outputs[0];
      twinned[id] = !only_chain_reads(id, twinned);
      ++moved;
    }
    if (moved == 0) return 0;

    std::vector<TensorId> twin(graph_.tensors.size(), kNoTensor);
    std::vector<Node> nodes;
    nodes.reserve(graph_.nodes.size());
    std::vector<std::size_t> lifted;  // positions in `nodes` of the nodes that now write float
    std::vector<std::size_t> casts;   // positions of the chain's Casts already to float (not lifted)
    for (std::size_t n = 0; n < graph_.nodes.size(); ++n) {
      Node& node = graph_.nodes[n];
      const bool chain = node.outputs.size() == 1 && marked_[node.outputs[0]];
      if (!chain) {
        if (visited_[n] && node.op == OpKind::Cast) casts.push_back(nodes.size());
        nodes.push_back(std::move(node));
        continue;
      }
      const TensorId id = node.outputs[0];
      if (!twinned[id]) {
        to_float(graph_.tensors[id], node);
        nodes.push_back(std::move(node));
        lifted.push_back(nodes.size() - 1);
        continue;
      }
      Tensor copy = graph_.tensors[id];
      copy.name += "/grid32";
      Node clone = node;
      clone.name = copy.name;
      to_float(copy, clone);
      twin[id] = add_tensor(graph_, std::move(copy));
      clone.outputs = {twin[id]};
      nodes.push_back(std::move(node));
      nodes.push_back(std::move(clone));
      lifted.push_back(nodes.size() - 1);
    }
    // The chain reads the twins, its Casts already to float included (otherwise they would still read the
    // float16 sum and the twin would be dead); GridSample reads its grid's twin.
    lifted.insert(lifted.end(), casts.begin(), casts.end());
    for (const std::size_t k : lifted) {
      for (TensorId& in : nodes[k].inputs) {
        if (in != kNoTensor && twin[in] != kNoTensor) in = twin[in];
      }
    }
    for (Node& node : nodes) {
      if (node.op == OpKind::GridSample && node.inputs.size() > 1 && node.inputs[1] != kNoTensor &&
          twin[node.inputs[1]] != kNoTensor)
        node.inputs[1] = twin[node.inputs[1]];
    }
    cast_inputs(graph_, nodes, lifted);
    graph_.nodes = std::move(nodes);
    return moved;
  }

 private:
  bool enter(TensorId id) {
    if (id == kNoTensor || seen_[id] || producers_[id] == kNoNode) return false;
    seen_[id] = true;
    const bool walk =
        graph_.tensors[id].type != DataType::I64 && graph_.nodes[producers_[id]].outputs.size() == 1;
    if (walk) visited_[producers_[id]] = true;
    return walk;
  }

  // A term of the sum: the base, behind its Casts, or the product flow × step. In the product, only the Cast
  // that rounds the step (computed from constants alone) is lifted: the flow is float16 data, it stays so,
  // and the product reads it through an exact Cast to float.
  void term(TensorId id) {
    if (!enter(id)) return;
    const Node& node = graph_.nodes[producers_[id]];
    if (node.op == OpKind::Cast) {
      mark(id);
      term(node.inputs[0]);
    } else if (node.op == OpKind::Mul) {
      mark(id);
      for (const TensorId in : node.inputs) {
        if (in == kNoTensor || seen_[in] || producers_[in] == kNoNode) continue;
        const Node& factor = graph_.nodes[producers_[in]];
        if (factor.op == OpKind::Cast && factor.outputs.size() == 1 && from_constants(factor.inputs[0])) {
          seen_[in] = true;
          visited_[producers_[in]] = true;
          mark(in);
        }
      }
    }
  }

  // Computed from constants only, without any graph input upstream.
  bool from_constants(TensorId id) {
    if (id == kNoTensor) return true;
    if (const auto known = constant_.find(id); known) return *known;
    bool constant = graph_.tensors[id].kind == TensorKind::Constant;
    if (!constant && graph_.tensors[id].kind == TensorKind::Activation && producers_[id] != kNoNode) {
      constant = true;
      for (const TensorId in : graph_.nodes[producers_[id]].inputs) constant = constant && from_constants(in);
    }
    constant_.store(id, constant);
    return constant;
  }

  void mark(TensorId id) {
    const Tensor& tensor = graph_.tensors[id];
    if (tensor.type == DataType::F16 && tensor.kind == TensorKind::Activation) marked_[id] = true;
  }

  // Every reader of id is a node of the chain that is not copied (moved in place, or a Cast already to float
  // in front of GridSample), or a GridSample that takes it as its grid only.
  bool only_chain_reads(TensorId id, const std::vector<bool>& twinned) const {
    if (is_graph_output(graph_, id)) return false;
    for (const std::size_t r : readers_[id]) {
      const Node& reader = graph_.nodes[r];
      if (reader.op == OpKind::GridSample) {
        if (reader.inputs.empty() || reader.inputs[0] == id) return false;
        continue;
      }
      if (!visited_[r] || reader.outputs.size() != 1) return false;
      const TensorId out = reader.outputs[0];
      if (marked_[out] ? twinned[out] : reader.op != OpKind::Cast) return false;
    }
    return true;
  }

  // Memo of from_constants, by tensor.
  class ConstantMemo {
   public:
    std::optional<bool> find(TensorId id) const {
      if (id >= known_.size() || !known_[id]) return std::nullopt;
      return value_[id];
    }
    void store(TensorId id, bool value) {
      if (id >= known_.size()) {
        known_.resize(id + 1, false);
        value_.resize(id + 1, false);
      }
      known_[id] = true;
      value_[id] = value;
    }

   private:
    std::vector<bool> known_;
    std::vector<bool> value_;
  };

  Graph& graph_;
  std::vector<std::size_t> producers_;
  std::vector<std::vector<std::size_t>> readers_;
  std::vector<bool> seen_;
  std::vector<bool> marked_;
  std::vector<bool> visited_;  // nodes reached from a grid, by index
  ConstantMemo constant_;
};

// --- The sums of positions ---

// The most weights of a sum that move to float with it: GMFlow's local matching has 81, one per neighbour.
// Its global one has every position of the image, 254 MiB more in float at 1080p, and gains nothing there.
constexpr std::int64_t kFloatWeights = 256;

}  // namespace

int promote_grid_chains(Graph& graph) {
  Chains chains(graph);
  for (const Node& node : graph.nodes) {
    if (node.op == OpKind::GridSample && node.inputs.size() > 1) chains.carried(node.inputs[1]);
  }
  return chains.apply();
}

int promote_position_sums(Graph& graph) {
  const std::vector<std::size_t> producer = producers(graph);
  const std::vector<std::vector<std::size_t>> readers = consumers(graph);
  // The node that computes id, upstream of those that only carry it. These, each read by the next alone, join
  // chain.
  const auto computed_by = [&](TensorId id, std::vector<std::size_t>& chain) {
    while (producer[id] != kNoNode && readers[id].size() == 1 && !is_graph_output(graph, id)) {
      const std::size_t n = producer[id];
      const Node& node = graph.nodes[n];
      if (!carries(node.op) || node.op == OpKind::Concat) return n;
      chain.push_back(n);
      id = node.inputs[0];
    }
    return kNoNode;
  };
  const auto half = [&](std::size_t n) {
    return graph.tensors[graph.nodes[n].outputs[0]].type == DataType::F16;
  };
  std::vector<std::size_t> lifted;
  std::unordered_map<TensorId, TensorId> rounded;  // a difference in float, what its readers keep in float16
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    if (graph.nodes[n].op != OpKind::Sub) continue;
    std::vector<std::size_t> chain;
    const std::size_t sum = computed_by(graph.nodes[n].inputs[0], chain);
    if (sum == kNoNode || graph.nodes[sum].op != OpKind::MatMul) continue;
    std::vector<std::size_t> behind;
    const std::size_t weights = computed_by(graph.nodes[sum].inputs[0], behind);
    if (weights == kNoNode || graph.nodes[weights].op != OpKind::Softmax) continue;
    chain.push_back(sum);
    if (graph.tensors[graph.nodes[weights].outputs[0]].dims.back() <= kFloatWeights) {
      chain.insert(chain.end(), behind.begin(), behind.end());
      chain.push_back(weights);
    }
    for (const std::size_t k : chain) {
      if (!half(k)) continue;
      to_float(graph.tensors[graph.nodes[k].outputs[0]], graph.nodes[k]);
      lifted.push_back(k);
    }
    if (!half(n)) continue;
    const TensorId kept = graph.nodes[n].outputs[0];
    const TensorId difference = float_twin(graph, kept);
    graph.nodes[n].outputs[0] = difference;
    rounded.emplace(difference, kept);
    lifted.push_back(n);
  }
  if (lifted.empty()) return 0;
  std::vector<Node> nodes = std::move(graph.nodes);
  cast_inputs(graph, nodes, lifted);
  graph.nodes.clear();
  for (Node& node : nodes) {
    const TensorId out = node.outputs[0];
    graph.nodes.push_back(std::move(node));
    if (const auto found = rounded.find(out); found != rounded.end())
      graph.nodes.push_back(cast_node(graph, out, found->second, DataType::F16));
  }
  return static_cast<int>(lifted.size());
}

}  // namespace kirari::lower
