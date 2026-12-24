#include "onnx/gmflow_attention_native.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_attention_mask.h"
#include "onnx/gmflow_onnx_view.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;
using Node = ir::Node;

std::unexpected<Refusal> missing(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::ModelMismatch, "native GMFlow: attention not recognized: " + std::move(detail)});
}

// The means of the channels of the tokens that enter each block, where they reach 2 over four pairs of anime
// frames, to the nearest half (GmflowAttention::centres). The error of the flow with these fourteen is about
// that with all of them (docs/engines.md).
struct Centre {
  std::size_t block, channel;
  float mean;
};
constexpr std::array kCentres{Centre{0, 29, 3.F},    Centre{1, 73, 2.F},   Centre{1, 123, 2.5F},
                              Centre{2, 88, 2.F},    Centre{2, 113, 3.F},  Centre{3, 50, -2.F},
                              Centre{3, 88, 6.F},    Centre{3, 113, 3.F},  Centre{4, 24, -4.5F},
                              Centre{4, 41, 2.F},    Centre{4, 90, 4.F},   Centre{5, 86, 2.5F},
                              Centre{5, 102, -2.5F}, Centre{5, 117, -2.5F}};

constexpr std::string_view kLayers = "/flownet/transformer/layers.";
constexpr std::string_view kWeights = "gmfss.flownet.transformer.layers.";
constexpr int kD = kGmflowModel;

// One scale of the transformer: the suffix of its nodes (empty at an eighth, "_1" at a quarter), its windows
// per side, its shifts (the base of the tensors of the shift in height, axis 1, then in width, axis 2) and
// its mask.
struct Scale {
  std::string suffix;
  std::string top;
  int splits = 0;
  std::array<std::string, 2> shift;
  std::string mask;
};

// The constant integer of the second input of a two-input node.
std::optional<std::int64_t> operand(const OnnxView& g, const Node* n) {
  if (n == nullptr || n->inputs.size() != 2) return std::nullopt;
  return g.integer(n->inputs[1]);
}

bool ints_are(const OnnxView& g, std::string_view tensor, const std::vector<std::int64_t>& want) {
  const ir::Tensor* t = g.constant(g.base(tensor));
  return t != nullptr && t->ints == want;
}

std::expected<Scale, Refusal> read_scale(const OnnxView& g, int index, float& mask) {
  Scale s{.suffix = index == 0 ? "" : "_1",
          .top = index == 0 ? "/flownet/transformer/" : "/flownet/transformer_1/"};
  const Node* split_h = g.node(s.top + "Div", "Div");
  const Node* split_w = g.node(s.top + "Div_1", "Div");
  const auto sh = operand(g, split_h), sw = operand(g, split_w);
  if (!sh || !sw || *sh != *sw || *sh < 1 || *sh > 64)
    return missing(s.top + "Div: as many windows per side in height and width");
  s.splits = static_cast<int>(*sh);
  const std::array<std::string, 2> window{split_h->outputs[0], split_w->outputs[0]};
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const Node* half = g.node(s.top + (axis == 0 ? "Div_2" : "Div_3"), "Div");
    if (operand(g, half) != 2 || g.base(half->inputs[0]) != window[axis])
      return missing(s.top + "Div_2, Div_3: half-window shift");
    s.shift[axis] = half->outputs[0];
  }
  float value = 0.F;
  if (const char* why = gmflow_mask_problem(g, s.top, window, s.shift, value); why != nullptr)
    return missing(s.top + why);
  if (index == 1 && value != mask) return missing(s.top + ": mask different from the eighth's");
  mask = value;
  s.mask = g.node(s.top + "Where_1", "Where")->outputs[0];
  return s;
}

// A two-input Concat on axis axis (-1: 1 or 2, returned in axis).
bool concat_on(const Node* n, std::int64_t& axis) {
  const ir::Attribute* a = n != nullptr && n->op_type == "Concat" ? n->attribute("axis") : nullptr;
  if (a == nullptr || n->inputs.size() != 2) return false;
  if (axis == -1 && (a->i == 1 || a->i == 2)) axis = a->i;
  return a->i == axis;
}

// Two Slices of the same data on axis axis, the second from 0: those of a torch.roll or of chunk(2).
bool two_slices(const OnnxView& g, const Node* a, const Node* b, std::string_view data, std::int64_t axis) {
  return a != nullptr && b != nullptr && a->op_type == "Slice" && b->op_type == "Slice" &&
         a->inputs.size() == 4 && b->inputs.size() == 4 && a->inputs[0] == data && b->inputs[0] == data &&
         ints_are(g, a->inputs[3], {axis}) && ints_are(g, b->inputs[3], {axis}) &&
         ints_are(g, b->inputs[1], {0});
}

// tensor = Add(…) one of whose inputs is what (and the other 0 if zero).
bool sum_of(const OnnxView& g, std::string_view tensor, std::string_view what, bool zero) {
  const Node* add = g.made_by(tensor, "Add");
  if (add == nullptr || add->inputs.size() != 2) return false;
  const bool holds = g.base(add->inputs[0]) == what || g.base(add->inputs[1]) == what;
  return holds && (!zero || g.integer(add->inputs[0]) == 0 || g.integer(add->inputs[1]) == 0);
}

// A Swin shift: Concat on axis 1 or 2 of Slice(x, a, a + rest) and Slice(x, 0, 0 + a), a = the shift (to the
// left, before the attention) or the size minus the shift (to the right, after). Returns x and the axis.
const char* roll_problem(const OnnxView& g, const Scale& s, const Node& concat, bool right, std::string& data,
                         int& axis) {
  std::int64_t ax = -1;
  if (!concat_on(&concat, ax)) return "shift Concat";
  const Node* a = g.producer(concat.inputs[0]);
  const Node* b = g.producer(concat.inputs[1]);
  if (a == nullptr || !two_slices(g, a, b, a->inputs.empty() ? "" : a->inputs[0], ax))
    return "shift: two Slices of the same data on the Concat axis";
  const std::string& shift = s.shift[static_cast<std::size_t>(ax - 1)];
  const std::string_view start = g.base(a->inputs[1]);
  const Node* sub = g.made_by(a->inputs[1], "Sub");
  const bool start_ok =
      right ? sub != nullptr && sub->inputs.size() == 2 && g.base(sub->inputs[1]) == shift : start == shift;
  if (!start_ok || !sum_of(g, a->inputs[2], start, false) || !sum_of(g, b->inputs[2], start, true))
    return right ? "return shift (size minus the scale's shift)" : "shift (the scale's)";
  data = a->inputs[0];
  axis = static_cast<int>(ax);
  return nullptr;
}

// The Reshape that cuts into windows (split_feature: [b, s, h/s, s, w/s, c], splits at 1 and 3) or that
// gathers them (merge_splits: [b, s, s, h/s, w/s, c], splits at 1 and 2), just before the Transpose (0, 1, 3,
// 2, 4, 5).
bool windows_are(const OnnxView& g, const Scale& s, const Node& transpose, bool merge) {
  const Node* reshape = g.producer(transpose.inputs[0]);
  if (reshape == nullptr || reshape->op_type != "Reshape" || reshape->inputs.size() != 2) return false;
  const Node* shape = g.producer(reshape->inputs[1]);
  if (shape == nullptr || shape->op_type != "Concat" || shape->inputs.size() != 6) return false;
  const std::size_t second = merge ? 2 : 3;
  return g.integer(shape->inputs[1]) == s.splits && g.integer(shape->inputs[second]) == s.splits;
}

// The data path from tensor to from, going up through the Reshapes, the windows' Transposes (and that of kᵀ)
// and the shifts. Nothing else: neither bias nor other computation. windows: the window cuts crossed (merge:
// they are gatherings); rolls: the shifted axes (bit 1, bit 2); transposed: kᵀ crossed.
struct Path {
  int windows = 0;
  int rolls = 0;
  int transposed = 0;
};

const char* transpose_step(const OnnxView& g, const Scale& s, const Node& n, bool merge, Path& path) {
  const ir::Attribute* perm = n.attribute("perm");
  if (perm == nullptr) return "Transpose without perm";
  if (perm->ints == std::vector<std::int64_t>{0, 2, 1}) {
    ++path.transposed;
    return nullptr;
  }
  if (perm->ints != std::vector<std::int64_t>{0, 1, 3, 2, 4, 5} || !windows_are(g, s, n, merge))
    return "windows (Transpose and Reshape of split_feature or merge_splits, the scale's windows)";
  ++path.windows;
  return nullptr;
}

const char* trace(const OnnxView& g, const Scale& s, std::string tensor, std::string_view from, bool merge,
                  Path& path) {
  for (int hops = 0; hops < 32; ++hops) {
    if (tensor == from) return nullptr;
    const Node* n = g.producer(tensor);
    if (n == nullptr || n->inputs.empty()) return "path interrupted";
    if (n->op_type == "Concat") {
      int axis = 0;
      if (const char* why = roll_problem(g, s, *n, merge, tensor, axis); why != nullptr) return why;
      if ((path.rolls & (1 << axis)) != 0) return "shifted twice on the same axis";
      path.rolls |= 1 << axis;
      continue;
    }
    if (n->op_type == "Transpose") {
      if (const char* why = transpose_step(g, s, *n, merge, path); why != nullptr) return why;
    } else if (n->op_type != "Reshape") {
      return "unexpected operation between the projection and the attention";
    }
    tensor = n->inputs[0];
  }
  return "path too long";
}

// A 128 → 128 projection without bias: MatMul name that reads input (empty: anything, returned in input),
// weights [128][128] [input][output] added to rows as [output][input].
const char* projection(const OnnxView& g, const std::string& name, std::string& input, std::string& output,
                       std::vector<float>& rows) {
  const Node* n = g.node(name, "MatMul");
  if (n == nullptr || n->inputs.size() != 2 || n->outputs.size() != 1) return "MatMul missing";
  if (!input.empty() && n->inputs[0] != input) return "does not read the expected tensor";
  const ir::Tensor* w = g.constant(n->inputs[1]);
  if (w == nullptr || w->dims != std::vector<std::int64_t>{kD, kD} ||
      w->floats.size() != static_cast<std::size_t>(kD) * kD)
    return "constant 128 × 128 weights expected";
  for (std::size_t o = 0; o < kD; ++o)
    for (std::size_t i = 0; i < kD; ++i) rows.push_back(w->floats[i * kD + o]);
  input = n->inputs[0];
  output = n->outputs[0];
  return nullptr;
}

// The factor of the scores: Div(q kᵀ, Pow(d, 0.5)), d read in the shape of q (axis 2). Then the mask, if any:
// Add(scores, mask of the scale repeated by Expand and Tile). Returns shifted.
const char* scores_problem(const OnnxView& g, const Scale& s, const Node& softmax, const Node& scores,
                           const std::string& q, bool& shifted) {
  const ir::Attribute* axis = softmax.attribute("axis");
  if (softmax.inputs.size() != 1 || (axis != nullptr && axis->i != -1 && axis->i != 2))
    return "Softmax outside the last axis";
  const Node* div = g.producer(softmax.inputs[0]);
  shifted = div != nullptr && div->op_type == "Add";
  if (shifted) {
    const Node* tile = div->inputs.size() == 2 ? g.made_by(div->inputs[1], "Tile") : nullptr;
    const Node* expand = tile != nullptr ? g.made_by(tile->inputs[0], "Expand") : nullptr;
    if (expand == nullptr || expand->inputs[0] != s.mask) return "mask of the shifted windows";
    div = g.producer(div->inputs[0]);
  }
  if (div == nullptr || div->op_type != "Div" || div->inputs.size() != 2 ||
      div->inputs[0] != scores.outputs[0])
    return "scores divided by √d";
  const Node* pow = g.made_by(div->inputs[1], "Pow");
  const Node* gather =
      pow != nullptr && pow->inputs.size() == 2 ? g.made_by(pow->inputs[0], "Gather") : nullptr;
  const Node* shape =
      gather != nullptr && gather->inputs.size() == 2 ? g.made_by(gather->inputs[0], "Shape") : nullptr;
  if (shape == nullptr || g.scalar(pow->inputs[1]) != 0.5F || g.integer(gather->inputs[1]) != 2 ||
      shape->inputs[0] != q)
    return "√d factor (Pow 0.5 of the channels of q)";
  return nullptr;
}

// The norm1 LayerNorm that reads the merge: axis -1, statistics in f32 (stash_type 1, like the kernel), ε,
// scale and offset of 128 by their names.
const char* norm_problem(const OnnxView& g, const Node* ln, const std::string& merged,
                         const std::string& weights, GmflowAttentionLayer& layer, float& epsilon) {
  if (ln == nullptr || ln->inputs.size() != 3 || ln->outputs.empty() || ln->inputs[0] != merged ||
      ln->inputs[1] != weights + "norm1.weight" || ln->inputs[2] != weights + "norm1.bias")
    return "norm1: LayerNormalization of the fusion, weights by their names";
  const ir::Attribute* axis = ln->attribute("axis");
  const ir::Attribute* stash = ln->attribute("stash_type");
  const ir::Attribute* eps = ln->attribute("epsilon");
  const ir::Tensor* gamma = g.constant(ln->inputs[1]);
  const ir::Tensor* beta = g.constant(ln->inputs[2]);
  if ((axis != nullptr && axis->i != -1) || (stash != nullptr && stash->i != 1) || gamma == nullptr ||
      beta == nullptr || gamma->floats.size() != kD || beta->floats.size() != kD)
    return "norm1: axis -1, statistics in f32, 128 channels";
  const float e = eps != nullptr ? eps->f : 1e-5F;
  if (!(e > 0.F) || (epsilon != 0.F && e != epsilon)) return "norm1: ε different from the other layers";
  epsilon = e;
  layer.gamma = gamma->floats;
  layer.beta = beta->floats;
  return nullptr;
}

struct Reading {
  const OnnxView& g;
  float scale = 0.F;
  float epsilon = 0.F;
};

// The names of a layer: module (the Linears and LayerNorms, suffixed per scale), core (the attention),
// weights.
struct Names {
  std::string module;
  std::string core;
  std::string weights;
  std::string suffix;
};

Names names_of(const Scale& s, int block, bool cross) {
  const std::string_view kind = cross ? "cross_attn_ffn" : "self_attn";
  return {.module = std::format("{}{}/{}/", kLayers, block, kind),
          .core = std::format("{}{}/{}{}/", kLayers, block, kind, s.suffix),
          .weights = std::format("{}{}.{}.", kWeights, block, kind),
          .suffix = s.suffix};
}

// The core of a layer: scores, Softmax, mix, paths from q, k, v and toward the merge.
const char* core_problem(Reading& r, const Scale& s, const Names& n, const std::array<std::string, 3>& qkv,
                         std::string& merged_input, GmflowAttentionLayer& layer) {
  const Node* scores = r.g.node(n.core + "MatMul", "MatMul");
  const Node* softmax = r.g.node(n.core + "Softmax", "Softmax");
  const Node* mix = r.g.node(n.core + "MatMul_1", "MatMul");
  if (scores == nullptr || softmax == nullptr || mix == nullptr || scores->inputs.size() != 2 ||
      mix->inputs.size() != 2 || mix->inputs[0] != softmax->outputs[0])
    return "MatMul, Softmax, MatMul_1 of the attention";
  if (const char* why = scores_problem(r.g, s, *softmax, *scores, qkv[0], layer.shifted); why != nullptr)
    return why;
  const int rolls = layer.shifted ? 0b110 : 0;
  const std::array<std::pair<std::string, std::string>, 3> paths{
      {{scores->inputs[0], qkv[0]}, {scores->inputs[1], qkv[1]}, {mix->inputs[1], qkv[2]}}};
  for (std::size_t i = 0; i < paths.size(); ++i) {
    Path path;
    if (const char* why = trace(r.g, s, paths[i].first, paths[i].second, false, path); why != nullptr)
      return why;
    if (path.windows != 1 || path.rolls != rolls || path.transposed != (i == 1 ? 1 : 0))
      return "q, k, v: one split into windows, kᵀ, shifted if the layer is";
  }
  Path back;
  if (const char* why = trace(r.g, s, merged_input, mix->outputs[0], true, back); why != nullptr) return why;
  if (back.windows != 1 || back.rolls != rolls || back.transposed != 0)
    return "attention output: windows gathered, shift undone";
  return nullptr;
}

// A layer: q reads src, k and v read target. Returns the output (self: src + LN; cross: LN, which the MLP
// reads).
std::expected<std::string, Refusal> read_layer(Reading& r, const Scale& s, int block, bool cross,
                                               const std::string& src, const std::string& target,
                                               GmflowAttentionLayer& layer) {
  const Names n = names_of(s, block, cross);
  layer.cross = cross;
  std::array<std::string, 3> out;
  constexpr std::array<std::string_view, 3> kProj{"q_proj", "k_proj", "v_proj"};
  for (std::size_t i = 0; i < 3; ++i) {
    const std::string name = std::format("{}{}{}/MatMul", n.module, kProj[i], n.suffix);
    std::string input = i == 0 ? src : target;
    if (const char* why = projection(r.g, name, input, out[i], layer.qkv); why != nullptr)
      return missing(name + ": " + why);
  }
  const std::string merge = n.module + "merge" + n.suffix + "/MatMul";
  std::string merge_in, merged;
  if (const char* why = projection(r.g, merge, merge_in, merged, layer.merge); why != nullptr)
    return missing(merge + ": " + why);
  if (const char* why = core_problem(r, s, n, out, merge_in, layer); why != nullptr)
    return missing(n.core + ": " + why);
  const Node* ln = r.g.node(n.module + "norm1" + n.suffix + "/LayerNormalization", "LayerNormalization");
  if (const char* why = norm_problem(r.g, ln, merged, n.weights, layer, r.epsilon); why != nullptr)
    return missing(n.module + why);
  std::vector<const Node*> readers;
  for (const Node* reader : r.g.readers(ln->outputs[0])) {
    if (reader->op_type != "Shape") readers.push_back(reader);
  }
  const Node* next = readers.size() == 1 ? readers[0] : nullptr;
  const ir::Attribute* axis = next != nullptr ? next->attribute("axis") : nullptr;
  const std::vector<std::string> pair{src, ln->outputs[0]};
  if (!cross && (next == nullptr || next->op_type != "Add" || next->inputs != pair))
    return missing(n.module + ": residual Add(source, norm1) expected");
  if (cross && (next == nullptr || next->op_type != "Concat" || next->inputs != pair || axis == nullptr ||
                (axis->i != -1 && axis->i != 2)))
    return missing(n.module + ": MLP Concat(source, message) expected");
  return cross ? ln->outputs[0] : next->outputs[0];
}

// The block's output: Add(source, norm2) of the cross's MLP (norm2 reads the MLP).
std::string block_output(const OnnxView& g, const Scale& s, int block, const std::string& source) {
  const Names n = names_of(s, block, true);
  const Node* ln = g.node(n.module + "norm2" + n.suffix + "/LayerNormalization", "LayerNormalization");
  if (ln == nullptr || ln->outputs.empty()) return {};
  for (const Node* reader : g.readers(ln->outputs[0])) {
    if (reader->op_type == "Add" && reader->inputs == std::vector<std::string>{source, ln->outputs[0]})
      return reader->outputs[0];
  }
  return {};
}

// Half of the batch of chunk(2): (batch + 1) / 2, the batch read in the shape of x (axis 0); times: 1 or 2.
bool half_batch(const OnnxView& g, std::string_view tensor, const std::string& x, std::int64_t times) {
  const Node* mul = g.made_by(tensor, "Mul");
  const Node* div = mul != nullptr && mul->inputs.size() == 2 ? g.made_by(mul->inputs[0], "Div") : nullptr;
  const Node* add = div != nullptr && div->inputs.size() == 2 ? g.made_by(div->inputs[0], "Add") : nullptr;
  const Node* gather =
      add != nullptr && add->inputs.size() == 2 ? g.made_by(add->inputs[0], "Gather") : nullptr;
  const Node* shape =
      gather != nullptr && gather->inputs.size() == 2 ? g.made_by(gather->inputs[0], "Shape") : nullptr;
  return shape != nullptr && shape->inputs[0] == x && ints_are(g, gather->inputs[1], {0}) &&
         ints_are(g, add->inputs[1], {1}) && g.integer(div->inputs[1]) == 2 &&
         g.integer(mul->inputs[1]) == times;
}

// The target of the block's cross-attention: the two halves of x's batch swapped. In the first block,
// Concat(f1, f0) when x = Concat(f0, f1); then Concat(Slice(x, m, 2m), Slice(x, 0, m)), m = half of the
// batch.
bool swapped(const OnnxView& g, const std::string& target, const std::string& x, int block) {
  const Node* concat = g.producer(target);
  std::int64_t axis = 0;
  if (!concat_on(concat, axis)) return false;
  if (block == 0) {
    const Node* first = g.producer(x);
    return concat_on(first, axis) && first->inputs[0] == concat->inputs[1] &&
           first->inputs[1] == concat->inputs[0];
  }
  const Node* upper = g.producer(concat->inputs[0]);
  const Node* lower = g.producer(concat->inputs[1]);
  return two_slices(g, upper, lower, x, 0) && upper->inputs[1] == lower->inputs[2] &&
         half_batch(g, upper->inputs[1], x, 1) && half_batch(g, upper->inputs[2], x, 2);
}

bool same_layer(const GmflowAttentionLayer& a, const GmflowAttentionLayer& b) {
  return a.cross == b.cross && a.shifted == b.shifted && a.qkv == b.qkv && a.merge == b.merge &&
         a.gamma == b.gamma && a.beta == b.beta;
}

// The six blocks of a scale; at a quarter, the same layers as at an eighth.
std::expected<void, Refusal> read_blocks(Reading& r, const Scale& s,
                                         std::vector<GmflowAttentionLayer>& layers) {
  const Node* input = r.g.node(s.top + "Concat_8", "Concat");
  if (input == nullptr) return missing(s.top + "Concat_8: the transformer input");
  std::string x = input->outputs[0];
  for (int b = 0; b < kGmflowBlocks; ++b) {
    std::array<GmflowAttentionLayer, 2> read;
    auto self = read_layer(r, s, b, false, x, x, read[0]);
    if (!self) return std::unexpected(std::move(self.error()));
    const Node* k =
        r.g.node(std::format("{}{}/cross_attn_ffn/k_proj{}/MatMul", kLayers, b, s.suffix), "MatMul");
    if (k == nullptr || k->inputs.empty() || !swapped(r.g, k->inputs[0], x, b))
      return missing(
          std::format("block {}: the cross does not read the other half of the batch at the block input", b));
    auto cross = read_layer(r, s, b, true, *self, k->inputs[0], read[1]);
    if (!cross) return std::unexpected(std::move(cross.error()));
    if (read[0].shifted != read[1].shifted) return missing(std::format("block {}: different shifts", b));
    for (std::size_t i = 0; i < 2; ++i) {
      const std::size_t at = 2 * static_cast<std::size_t>(b) + i;
      if (s.suffix.empty()) {
        layers.push_back(std::move(read[i]));
      } else if (!same_layer(layers[at], read[i])) {
        return missing(std::format("layer {}: weights or shift different from one scale to the other", at));
      }
    }
    x = block_output(r.g, s, b, *self);
    if (x.empty()) return missing(std::format("block {}: output Add(source, norm2) expected", b));
  }
  return {};
}

// The plan: input 0; then per block the self's output, the cross's message, the block's output.
void build_plan(GmflowAttention& a) {
  int x = a.input;
  a.tensors = 1;
  for (int b = 0; b < kGmflowBlocks; ++b) {
    const int s = a.tensors++, m = a.tensors++, next = a.tensors++;
    a.ops.push_back({.layer = 2 * b, .query = x, .keys = x, .residual = true, .out = s});
    a.ops.push_back({.layer = 2 * b + 1, .query = s, .keys = x, .other_half = true, .out = m});
    a.ops.push_back({.kind = GmflowAttnOpKind::kMlp, .query = s, .message = m, .out = next});
    x = next;
  }
  a.output = x;
}

}  // namespace

std::expected<GmflowAttention, Refusal> gmflow_attention(std::span<const std::byte> pair) {
  auto parsed = ir::read_onnx(pair);
  if (!parsed) return std::unexpected(Refusal{RefusalCode::ModelUnreadable, parsed.error().detail});
  const OnnxView view(*parsed);
  Reading reading{.g = view};
  GmflowAttention a;
  for (int index = 0; index < 2; ++index) {
    auto scale = read_scale(view, index, a.mask);
    if (!scale) return std::unexpected(std::move(scale.error()));
    a.splits[static_cast<std::size_t>(index)] = scale->splits;
    if (auto ok = read_blocks(reading, *scale, a.layers); !ok) return std::unexpected(std::move(ok.error()));
  }
  a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD)));
  a.epsilon = reading.epsilon;
  for (const Centre& c : kCentres) a.centres[c.block][c.channel] = c.mean;
  build_plan(a);
  if (auto ok = gmflow_attention_check(a); !ok) return std::unexpected(std::move(ok.error()));
  return a;
}

}  // namespace kirari::onnx
