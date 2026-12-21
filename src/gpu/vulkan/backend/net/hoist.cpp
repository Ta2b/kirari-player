// Reducing Resize moved up ahead of the copies that precede it; the contract is in hoist.h.
#include "gpu/vulkan/backend/net/hoist.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

using lower::Graph;
using lower::Node;
using lower::OpKind;
using lower::TensorId;

constexpr std::size_t kSizes = 3;  // "sizes" input of a Resize

// The kernels that write their output into its slice of a Concat (net/alias.cpp, slab_writer): an input that
// they alone produce does not need to be copied.
bool writes_in_place(OpKind op) {
  switch (op) {
    case OpKind::Conv:
    case OpKind::Relu:
    case OpKind::LeakyRelu:
    case OpKind::Sigmoid:
    case OpKind::Tanh:
    case OpKind::Clip:
    case OpKind::Reciprocal:
    case OpKind::Add:
    case OpKind::Sub:
    case OpKind::Mul:
    case OpKind::Div:
    case OpKind::PRelu:
    case OpKind::Resize:
    case OpKind::GridSample:
      return true;
    default:
      return false;
  }
}

class Hoister {
 public:
  explicit Hoister(Graph& graph) : g_(graph) {}

  int run() {
    int done = 0;
    while (step()) ++done;
    return done;
  }

 private:
  const lower::Tensor& tensor(TensorId id) const { return g_.tensors[id]; }
  const lower::Dims& dims(TensorId id) const { return g_.tensors[id].dims; }

  void refresh() {
    readers_ = lower::consumers(g_);
    maker_ = lower::producers(g_);
  }

  // The only reader of id, outside a graph output.
  std::optional<std::size_t> sole_reader(TensorId id) const {
    if (lower::is_graph_output(g_, id) || readers_[id].size() != 1) return std::nullopt;
    const Node& reader = g_.nodes[readers_[id][0]];
    if (std::ranges::count(reader.inputs, id) != 1) return std::nullopt;
    return readers_[id][0];
  }

  // Known rank-4 tensor, in Nchw, computed or given by the graph.
  bool plain4(TensorId id) const {
    const lower::Tensor& t = tensor(id);
    return t.known && t.kind != lower::TensorKind::Constant && t.layout == lower::Layout::Nchw &&
           t.dims.size() == 4 && t.type != lower::DataType::I64;
  }

  static std::optional<std::size_t> channel_axis(const Node& node, std::size_t rank) {
    std::int64_t axis = 0;
    if (const auto* a = std::get_if<lower::AxisAttrs>(&node.attrs)) {
      axis = a->axis;
    } else if (const auto* s = std::get_if<lower::SplitAttrs>(&node.attrs)) {
      axis = s->axis;
    } else {
      return std::nullopt;
    }
    const auto r = static_cast<std::int64_t>(rank);
    if (axis < -r || axis >= r) return std::nullopt;
    return static_cast<std::size_t>(axis < 0 ? axis + r : axis);
  }

  // Rank-4 Resize that reduces the image without touching batches or channels, input and output in Nchw.
  bool downscale(const Node& node) const {
    if (node.op != OpKind::Resize || node.inputs.empty() || node.outputs.size() != 1) return false;
    const TensorId in = node.inputs[0];
    const TensorId out = node.outputs[0];
    if (in == lower::kNoTensor || !plain4(in) || !plain4(out)) return false;
    const lower::Dims& x = dims(in);
    const lower::Dims& y = dims(out);
    if (x[0] != y[0] || x[1] != y[1] || y[2] > x[2] || y[3] > x[3] || y[2] * y[3] >= x[2] * x[3])
      return false;
    if (tensor(in).type != tensor(out).type) return false;
    const auto* attrs = std::get_if<lower::ResizeAttrs>(&node.attrs);
    if (attrs == nullptr) return false;
    // Explicit axes: H and W only; otherwise, scales of 1 on batch and channels.
    if (!attrs->axes.empty()) {
      return std::ranges::all_of(attrs->axes,
                                 [](std::int64_t a) { return a == 2 || a == 3 || a == -2 || a == -1; });
    }
    if (node.inputs.size() > 2 && node.inputs[2] != lower::kNoTensor &&
        !tensor(node.inputs[2]).value.f.empty()) {
      const std::vector<float>& scales = tensor(node.inputs[2]).value.f;
      return scales.size() == 4 && scales[0] == 1.0F && scales[1] == 1.0F;
    }
    return true;  // "sizes": batch and channels equal to the input's, checked above
  }

  // Same reduction, on the same axes, with the same parameters.
  bool same_resize(const Node& a, const Node& b) const {
    const auto* pa = std::get_if<lower::ResizeAttrs>(&a.attrs);
    const auto* pb = std::get_if<lower::ResizeAttrs>(&b.attrs);
    if (pa == nullptr || pb == nullptr || pa->mode != pb->mode || pa->coord != pb->coord ||
        pa->nearest != pb->nearest || pa->axes != pb->axes) {
      return false;
    }
    const lower::Dims& xa = dims(a.inputs[0]);
    const lower::Dims& xb = dims(b.inputs[0]);
    const lower::Dims& ya = dims(a.outputs[0]);
    const lower::Dims& yb = dims(b.outputs[0]);
    if (xa[2] != xb[2] || xa[3] != xb[3] || ya[2] != yb[2] || ya[3] != yb[3]) return false;
    const auto scales = [&](const Node& n) -> const std::vector<float>* {
      if (n.inputs.size() > 2 && n.inputs[2] != lower::kNoTensor && !tensor(n.inputs[2]).value.f.empty())
        return &tensor(n.inputs[2]).value.f;
      return nullptr;
    };
    const auto* sa = scales(a);
    const auto* sb = scales(b);
    return (sa == nullptr) == (sb == nullptr) && (sa == nullptr || *sa == *sb);
  }

  TensorId new_activation(const lower::Tensor& like, const std::string& name, lower::Dims shape) {
    lower::Tensor t;
    t.name = name;
    t.kind = lower::TensorKind::Activation;
    t.type = like.type;
    t.dims = std::move(shape);
    t.known = true;
    t.layout = lower::Layout::Nchw;
    return lower::add_tensor(g_, std::move(t));
  }

  TensorId new_ints(const std::string& name, lower::Dims values) {
    lower::Tensor t;
    t.name = name;
    t.kind = lower::TensorKind::Constant;
    t.type = lower::DataType::I64;
    t.dims = {static_cast<std::int64_t>(values.size())};
    t.known = true;
    t.value = lower::make_value(lower::DataType::I64, t.dims);
    t.value.i = std::move(values);
    return lower::add_tensor(g_, std::move(t));
  }

  // The Resize like applied to in, to out (whose dimensions are set): same parameters, and the requested
  // sizes, if the Resize gives some, follow the output.
  Node resized(const Node& like, TensorId in, TensorId out) {
    Node n = like;
    n.name = std::format("{}_hoisted{}", like.name, serial_++);
    n.inputs[0] = in;
    n.outputs = {out};
    if (n.inputs.size() > kSizes && n.inputs[kSizes] != lower::kNoTensor &&
        !tensor(n.inputs[kSizes]).value.i.empty()) {
      const auto* attrs = std::get_if<lower::ResizeAttrs>(&like.attrs);
      lower::Dims sizes;
      if (attrs != nullptr && !attrs->axes.empty()) {
        for (const std::int64_t a : attrs->axes) {
          const std::int64_t axis = a < 0 ? a + 4 : a;
          sizes.push_back(dims(out)[static_cast<std::size_t>(axis)]);
        }
      } else {
        sizes = dims(out);
      }
      n.inputs[kSizes] = new_ints(std::format("{}_sizes{}", like.name, serial_++), std::move(sizes));
    }
    return n;
  }

  // Replaces the erased nodes with add, stored in place of node at (index from before the rewrite).
  void splice(const std::vector<std::size_t>& erased, std::size_t at, std::vector<Node> add) {
    std::vector<Node> nodes;
    nodes.reserve(g_.nodes.size() + add.size());
    for (std::size_t k = 0; k < g_.nodes.size(); ++k) {
      if (k == at) {
        for (Node& n : add) nodes.push_back(std::move(n));
      }
      if (std::ranges::count(erased, k) == 0) nodes.push_back(std::move(g_.nodes[k]));
    }
    g_.nodes = std::move(nodes);
  }

  bool step() {
    refresh();
    for (std::size_t k = 0; k < g_.nodes.size(); ++k) {
      if (g_.nodes[k].op == OpKind::Resize && downscale(g_.nodes[k])) {
        if (through_concat(k) || through_reshape(k)) return true;
      } else if (g_.nodes[k].op == OpKind::Split && through_split(k)) {
        return true;
      }
    }
    return false;
  }

  // Resize(Concat(...)) → Concat(Resize(...)), if at least one input would have to be copied.
  bool through_concat(std::size_t r) {
    const Node resize = g_.nodes[r];
    const TensorId x = resize.inputs[0];
    if (maker_[x] == lower::kNoNode || sole_reader(x) != r) return false;
    const std::size_t c = maker_[x];
    const Node cat = g_.nodes[c];
    if (cat.op != OpKind::Concat || channel_axis(cat, 4) != std::optional<std::size_t>{1} ||
        cat.outputs.size() != 1) {
      return false;
    }
    bool copied = false;
    for (const TensorId in : cat.inputs) {
      if (in == lower::kNoTensor || !plain4(in) || tensor(in).type != tensor(x).type) return false;
      const bool in_place = maker_[in] != lower::kNoNode && writes_in_place(g_.nodes[maker_[in]].op) &&
                            sole_reader(in) == c && tensor(in).kind == lower::TensorKind::Activation;
      copied = copied || !in_place;
    }
    if (!copied) return false;
    std::vector<Node> add;
    Node merged = cat;
    merged.name = std::format("{}_hoisted{}", cat.name, serial_++);
    merged.inputs.clear();
    merged.outputs = {resize.outputs[0]};
    for (const TensorId in : cat.inputs) {
      lower::Dims shape = dims(resize.outputs[0]);
      shape[1] = dims(in)[1];
      const TensorId small =
          new_activation(tensor(in), std::format("{}_reduced{}", tensor(in).name, serial_++), shape);
      add.push_back(resized(resize, in, small));
      merged.inputs.push_back(small);
    }
    add.push_back(std::move(merged));
    splice({c, r}, c, std::move(add));
    return true;
  }

  // Resize(Reshape(y)) → Reshape(Resize(y)), y an output of a Split with batch > 1 (which through_split then
  // moves up) and the Reshape only groups batch and channels.
  bool through_reshape(std::size_t r) {
    const Node resize = g_.nodes[r];
    const TensorId x = resize.inputs[0];
    if (maker_[x] == lower::kNoNode || sole_reader(x) != r) return false;
    const std::size_t q = maker_[x];
    const Node shape_node = g_.nodes[q];
    if (shape_node.op != OpKind::Reshape || shape_node.inputs.empty()) return false;
    const TensorId y = shape_node.inputs[0];
    if (!plain4(y) || dims(y)[2] != dims(x)[2] || dims(y)[3] != dims(x)[3] || maker_[y] == lower::kNoNode ||
        tensor(y).type != tensor(x).type) {
      return false;
    }
    const Node& split = g_.nodes[maker_[y]];
    if (split.op != OpKind::Split || channel_axis(split, 4) != std::optional<std::size_t>{1} ||
        dims(split.inputs[0])[0] <= 1) {
      return false;
    }
    lower::Dims small_y = dims(y);
    small_y[2] = dims(resize.outputs[0])[2];
    small_y[3] = dims(resize.outputs[0])[3];
    const TensorId reduced =
        new_activation(tensor(y), std::format("{}_reduced{}", tensor(y).name, serial_++), small_y);
    Node reshape = shape_node;
    reshape.name = std::format("{}_hoisted{}", shape_node.name, serial_++);
    reshape.inputs = {
        reduced, new_ints(std::format("{}_shape{}", shape_node.name, serial_++), dims(resize.outputs[0]))};
    reshape.outputs = {resize.outputs[0]};
    std::vector<Node> add;
    add.push_back(resized(resize, y, reduced));
    add.push_back(std::move(reshape));
    splice({q, r}, q, std::move(add));
    return true;
  }

  // Resize of each output of a Split with batch > 1 → one Resize of its input, then the Split.
  bool through_split(std::size_t s) {
    const Node split = g_.nodes[s];
    if (channel_axis(split, 4) != std::optional<std::size_t>{1} || split.inputs.empty()) return false;
    const TensorId z = split.inputs[0];
    if (!plain4(z) || dims(z)[0] <= 1) return false;
    std::vector<std::size_t> resizes;
    for (const TensorId o : split.outputs) {
      const auto reader = sole_reader(o);
      if (!reader || g_.nodes[*reader].op != OpKind::Resize || g_.nodes[*reader].inputs[0] != o ||
          !downscale(g_.nodes[*reader]) || !plain4(o)) {
        return false;
      }
      if (!resizes.empty() && !same_resize(g_.nodes[resizes[0]], g_.nodes[*reader])) return false;
      resizes.push_back(*reader);
    }
    if (resizes.empty()) return false;
    const Node first = g_.nodes[resizes[0]];
    lower::Dims small = dims(z);
    small[2] = dims(first.outputs[0])[2];
    small[3] = dims(first.outputs[0])[3];
    const TensorId reduced =
        new_activation(tensor(z), std::format("{}_reduced{}", tensor(z).name, serial_++), small);
    Node divided = split;
    divided.name = std::format("{}_hoisted{}", split.name, serial_++);
    divided.inputs[0] = reduced;
    divided.outputs.clear();
    for (const std::size_t reader : resizes) divided.outputs.push_back(g_.nodes[reader].outputs[0]);
    std::vector<Node> add;
    add.push_back(resized(first, z, reduced));
    add.push_back(std::move(divided));
    std::vector<std::size_t> erased = resizes;
    erased.push_back(s);
    splice(erased, s, std::move(add));
    return true;
  }

  Graph& g_;
  std::vector<std::vector<std::size_t>> readers_;
  std::vector<std::size_t> maker_;
  int serial_ = 0;
};

}  // namespace

int hoist_downscales(lower::Graph& graph) {
  return Hoister(graph).run();
}

}  // namespace kirari::gpu::vk::net
