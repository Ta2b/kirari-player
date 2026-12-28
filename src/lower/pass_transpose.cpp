// Stride-s ConvTranspose rewritten as a stride-1 Conv followed by DepthToSpace.
//
// Each phase (ry, rx) of the output, oy = s × m + ry, only reads the taps ky = ry + pt − s × dy of input iy =
// m + dy: a Conv on the input, with a kernel covering the offsets dy, whose s² × cout channels store the
// phases in DCR order, gives all its values. A Conv can go through cooperative matrices, the ConvTranspose
// cannot. A DepthToSpace that is the output's single reader (the PixelShuffle that follows the last layer of
// RIFE's blocks) fuses into the first: the Conv's channels are stored for a single DepthToSpace of block s ×
// b.
#include <algorithm>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Input offsets read by a phase along an axis: [lo, hi], or nothing if a tap goes beyond the bound of 3
// offsets (the computation cost would explode).
struct Offsets {
  std::int64_t lo = 0;
  std::int64_t hi = 0;
};

// Offsets read by phase r alone: nothing if it reads none.
std::optional<Offsets> phase_offsets(std::int64_t s, std::int64_t k, std::int64_t pad, std::int64_t r) {
  Offsets o{.lo = std::numeric_limits<std::int64_t>::max(), .hi = std::numeric_limits<std::int64_t>::min()};
  for (std::int64_t kk = 0; kk < k; ++kk) {
    if ((r + pad - kk) % s != 0) continue;
    const std::int64_t d = (r + pad - kk) / s;
    o.lo = std::min(o.lo, d);
    o.hi = std::max(o.hi, d);
  }
  if (o.lo > o.hi) return std::nullopt;
  return o;
}

std::optional<Offsets> offsets(std::int64_t s, std::int64_t k, std::int64_t pad) {
  Offsets o{.lo = std::numeric_limits<std::int64_t>::max(), .hi = std::numeric_limits<std::int64_t>::min()};
  for (std::int64_t r = 0; r < s; ++r) {
    if (const auto one = phase_offsets(s, k, pad, r)) {
      o.lo = std::min(o.lo, one->lo);
      o.hi = std::max(o.hi, one->hi);
    }
  }
  if (o.lo > o.hi || o.lo < -1 || o.hi > 1) return std::nullopt;
  return o;
}

// The DepthToSpace that alone reads id, if there is one.
std::optional<std::size_t> sole_depth_to_space(const Graph& graph, TensorId id) {
  if (is_graph_output(graph, id)) return std::nullopt;
  const auto readers = consumers(graph)[id];
  if (readers.size() != 1 || graph.nodes[readers[0]].op != OpKind::DepthToSpace) return std::nullopt;
  return readers[0];
}

// Tiles of 16 channels, those of the cooperative matrices: a phase of cout channels takes ceil(cout / 16) of
// them, the single Conv ceil(s² × cout / 16). Few channels (RIFE's encoder, 4 per phase) would leave each
// phase in an almost empty tile: the single Conv does less computation there, in one dispatch, without a
// separate Concat or DepthToSpace.
std::int64_t tiles(std::int64_t channels) {
  return (channels + 15) / 16;
}

TensorId add_named(Graph& graph, Tensor tensor) {
  while (find_tensor(graph, tensor.name)) tensor.name += '_';
  return add_tensor(graph, std::move(tensor));
}

// One Conv per phase (ry, rx), without zero taps: kernel of the phase's offsets only, cout channels; then a
// Concat in DCR order and a DepthToSpace of block s to the ConvTranspose's output. False, nothing touched, if
// a phase reads nothing, if its pads would be negative or if the computation saved, counted in tiles of 16
// channels, does not reach 40%.
bool rewrite_phases(Graph& graph, std::size_t index, std::int64_t max_channels, const Offsets& uy,
                    const Offsets& ux) {
  const Node& node = graph.nodes[index];
  const auto& a = std::get<ConvTransposeAttrs>(node.attrs);
  const std::int64_t s = a.strides[0];
  const Tensor& x = graph.tensors[node.inputs[0]];
  const Tensor& w = graph.tensors[node.inputs[1]];
  const Tensor& t = graph.tensors[node.outputs[0]];
  const std::int64_t cin = w.dims[0];
  const std::int64_t cout = w.dims[1];
  const std::int64_t kh = w.dims[2];
  const std::int64_t kw = w.dims[3];
  const Quad& p = a.pads;
  if (cout > max_channels) return false;
  std::vector<Offsets> py;
  std::vector<Offsets> px;
  std::int64_t taps = 0;
  for (std::int64_t r = 0; r < s; ++r) {
    const auto y = phase_offsets(s, kh, p[0], r);
    const auto xx = phase_offsets(s, kw, p[1], r);
    if (!y || !xx || y->lo > 0 || y->hi < 0 || xx->lo > 0 || xx->hi < 0) return false;
    py.push_back(*y);
    px.push_back(*xx);
  }
  for (std::int64_t ry = 0; ry < s; ++ry) {
    for (std::int64_t rx = 0; rx < s; ++rx) {
      taps += (py[static_cast<std::size_t>(ry)].hi - py[static_cast<std::size_t>(ry)].lo + 1) *
              (px[static_cast<std::size_t>(rx)].hi - px[static_cast<std::size_t>(rx)].lo + 1);
    }
  }
  // In tiles of 16 channels (tiles): few channels per phase would leave them almost empty.
  const std::int64_t whole = (uy.hi - uy.lo + 1) * (ux.hi - ux.lo + 1) * tiles(s * s * cout);
  if (taps * tiles(cout) * 10 > whole * 6) return false;

  // Copies: add_named grows graph.tensors, references would not hold.
  const bool has_bias = node.inputs.size() > 2 && node.inputs[2] != kNoTensor;
  const std::vector<float> bias = has_bias ? graph.tensors[node.inputs[2]].value.f : std::vector<float>{};
  const std::vector<float> weights = w.value.f;
  const Dims xd = x.dims;
  const std::string base = node.name;
  const DataType type = t.type;
  const DataType wtype = w.value.type;
  const TensorId x_id = node.inputs[0];
  const TensorId out = node.outputs[0];
  const Dims phase_dims{xd[0], cout, xd[2], xd[3]};
  std::vector<Node> made;
  std::vector<TensorId> parts;
  for (std::int64_t ry = 0; ry < s; ++ry) {
    for (std::int64_t rx = 0; rx < s; ++rx) {
      const Offsets& oy = py[static_cast<std::size_t>(ry)];
      const Offsets& ox = px[static_cast<std::size_t>(rx)];
      const std::int64_t ky_n = oy.hi - oy.lo + 1;
      const std::int64_t kx_n = ox.hi - ox.lo + 1;
      Value wv = make_value(wtype, Dims{cout, cin, ky_n, kx_n});
      Value bv = make_value(wtype, Dims{cout});
      for (std::int64_t co = 0; co < cout; ++co) {
        if (has_bias) bv.f[static_cast<std::size_t>(co)] = bias[static_cast<std::size_t>(co)];
        for (std::int64_t dy = oy.lo; dy <= oy.hi; ++dy) {
          const std::int64_t yy = ry + p[0] - (s * dy);
          if (yy < 0 || yy >= kh) continue;
          for (std::int64_t dx = ox.lo; dx <= ox.hi; ++dx) {
            const std::int64_t xx = rx + p[1] - (s * dx);
            if (xx < 0 || xx >= kw) continue;
            for (std::int64_t ci = 0; ci < cin; ++ci) {
              const auto to =
                  static_cast<std::size_t>((((co * cin + ci) * ky_n) + (dy - oy.lo)) * kx_n + (dx - ox.lo));
              const auto from = static_cast<std::size_t>((((ci * cout + co) * kh) + yy) * kw + xx);
              wv.f[to] = weights[from];
            }
          }
        }
      }
      const std::string tag = base + "_phase" + std::to_string((ry * s) + rx);
      const TensorId w_id = add_named(graph, Tensor{.name = tag + "_w",
                                                    .kind = TensorKind::Constant,
                                                    .type = wv.type,
                                                    .dims = wv.dims,
                                                    .known = true,
                                                    .value = std::move(wv)});
      const TensorId b_id = add_named(graph, Tensor{.name = tag + "_b",
                                                    .kind = TensorKind::Constant,
                                                    .type = bv.type,
                                                    .dims = bv.dims,
                                                    .known = true,
                                                    .value = std::move(bv)});
      const TensorId y_id = add_named(
          graph,
          Tensor{
              .name = tag, .kind = TensorKind::Activation, .type = type, .dims = phase_dims, .known = true});
      made.push_back(Node{.name = tag,
                          .op = OpKind::Conv,
                          .attrs = ConvAttrs{.kernel = {ky_n, kx_n}, .pads = {-oy.lo, -ox.lo, oy.hi, ox.hi}},
                          .inputs = {x_id, w_id, b_id},
                          .outputs = {y_id}});
      parts.push_back(y_id);
    }
  }
  const TensorId mid = add_named(graph, Tensor{.name = base + "_phases",
                                               .kind = TensorKind::Activation,
                                               .type = type,
                                               .dims = Dims{xd[0], s * s * cout, xd[2], xd[3]},
                                               .known = true});
  made.push_back(Node{.name = base + "_concat",
                      .op = OpKind::Concat,
                      .attrs = AxisAttrs{.axis = 1},
                      .inputs = parts,
                      .outputs = {mid}});
  made.push_back(Node{.name = base + "_d2s",
                      .op = OpKind::DepthToSpace,
                      .attrs = BlockAttrs{.blocksize = s, .mode = BlockMode::Dcr},
                      .inputs = {mid},
                      .outputs = {out}});
  graph.nodes[index] = std::move(made.front());
  graph.nodes.insert(graph.nodes.begin() + static_cast<std::ptrdiff_t>(index) + 1,
                     std::make_move_iterator(made.begin() + 1), std::make_move_iterator(made.end()));
  return true;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool rewrite(Graph& graph, std::size_t index, std::int64_t max_channels, bool phases) {
  const Node& node = graph.nodes[index];
  const auto* a = std::get_if<ConvTransposeAttrs>(&node.attrs);
  if (node.op != OpKind::ConvTranspose || a == nullptr || a->group != 1 || a->auto_pad != AutoPad::NotSet ||
      !a->output_shape.empty() || a->output_padding != Pair{0, 0} || a->dilations != Pair{1, 1}) {
    return false;
  }
  const std::int64_t s = a->strides[0];
  if (s < 2 || a->strides[1] != s || node.inputs.size() < 2) return false;
  const Tensor& x = graph.tensors[node.inputs[0]];
  const Tensor& w = graph.tensors[node.inputs[1]];
  const Tensor& t = graph.tensors[node.outputs[0]];
  const bool has_bias = node.inputs.size() > 2 && node.inputs[2] != kNoTensor;
  if (w.kind != TensorKind::Constant || w.dims.size() != 4 || x.dims.size() != 4 || t.dims.size() != 4 ||
      !x.known || !t.known || w.value.type == DataType::I64) {
    return false;
  }
  if (has_bias && graph.tensors[node.inputs[2]].kind != TensorKind::Constant) return false;
  const std::int64_t cin = w.dims[0];
  const std::int64_t cout = w.dims[1];
  const std::int64_t kh = w.dims[2];
  const std::int64_t kw = w.dims[3];
  const Quad& p = a->pads;
  if (x.dims[1] != cin || t.dims != Dims{x.dims[0], cout, x.dims[2] * s, x.dims[3] * s}) return false;
  const auto oy = offsets(s, kh, p[0]);
  const auto ox = offsets(s, kw, p[1]);
  if (!oy || !ox) return false;
  if (phases && rewrite_phases(graph, index, max_channels, *oy, *ox)) return true;

  // The next DepthToSpace, fused: total block s × b, channels stored for it.
  std::int64_t b = 1;
  BlockMode mode = BlockMode::Dcr;
  const auto next = sole_depth_to_space(graph, node.outputs[0]);
  if (next) {
    const auto* d = std::get_if<BlockAttrs>(&graph.nodes[*next].attrs);
    if (d == nullptr || d->blocksize < 2 || cout % (d->blocksize * d->blocksize) != 0) return false;
    b = d->blocksize;
    mode = d->mode;
  }
  const std::int64_t channels = s * s * cout;
  if (channels > max_channels) return false;
  const std::int64_t c2 = cout / (b * b);
  const std::int64_t big = s * b;
  const std::int64_t ky_n = oy->hi - oy->lo + 1;
  const std::int64_t kx_n = ox->hi - ox->lo + 1;

  Value wv = make_value(w.value.type, Dims{channels, cin, ky_n, kx_n});
  Value bv = make_value(w.value.type, Dims{channels});
  const Value* bias = has_bias ? &graph.tensors[node.inputs[2]].value : nullptr;
  for (std::int64_t ry = 0; ry < s; ++ry) {
    for (std::int64_t rx = 0; rx < s; ++rx) {
      for (std::int64_t i = 0; i < b; ++i) {
        for (std::int64_t j = 0; j < b; ++j) {
          for (std::int64_t c = 0; c < c2; ++c) {
            // Channel co of the ConvTranspose read by the DepthToSpace at (i, j, c); channel of the Conv that
            // the fused DepthToSpace reads, DCR of block s × b, for the same output.
            const std::int64_t co =
                mode == BlockMode::Dcr ? ((i * b + j) * c2) + c : (c * b * b) + (i * b) + j;
            const std::int64_t ch = ((((ry * b) + i) * big) + (rx * b) + j) * c2 + c;
            if (bias != nullptr) bv.f[static_cast<std::size_t>(ch)] = bias->f[static_cast<std::size_t>(co)];
            for (std::int64_t dy = oy->lo; dy <= oy->hi; ++dy) {
              const std::int64_t y = ry + p[0] - (s * dy);
              if (y < 0 || y >= kh) continue;
              for (std::int64_t dx = ox->lo; dx <= ox->hi; ++dx) {
                const std::int64_t xx = rx + p[1] - (s * dx);
                if (xx < 0 || xx >= kw) continue;
                for (std::int64_t ci = 0; ci < cin; ++ci) {
                  const std::size_t to = static_cast<std::size_t>(
                      (((ch * cin + ci) * ky_n) + (dy - oy->lo)) * kx_n + (dx - ox->lo));
                  const std::size_t from = static_cast<std::size_t>((((ci * cout + co) * kh) + y) * kw + xx);
                  wv.f[to] = w.value.f[from];
                }
              }
            }
          }
        }
      }
    }
  }

  const std::string base = node.name;
  const DataType type = t.type;
  const Dims conv_dims{x.dims[0], channels, x.dims[2], x.dims[3]};
  const TensorId final_out = next ? graph.nodes[*next].outputs[0] : node.outputs[0];
  const TensorId x_id = node.inputs[0];
  const TensorId w_id = add_named(graph, Tensor{.name = base + "_conv_w",
                                                .kind = TensorKind::Constant,
                                                .type = wv.type,
                                                .dims = wv.dims,
                                                .known = true,
                                                .value = std::move(wv)});
  const TensorId b_id = add_named(graph, Tensor{.name = base + "_conv_b",
                                                .kind = TensorKind::Constant,
                                                .type = bv.type,
                                                .dims = bv.dims,
                                                .known = true,
                                                .value = std::move(bv)});
  const TensorId mid = add_named(graph, Tensor{.name = base + "_phases",
                                               .kind = TensorKind::Activation,
                                               .type = type,
                                               .dims = conv_dims,
                                               .known = true});

  Node& conv = graph.nodes[index];
  conv.op = OpKind::Conv;
  conv.attrs = ConvAttrs{.kernel = {ky_n, kx_n}, .pads = {-oy->lo, -ox->lo, oy->hi, ox->hi}};
  conv.inputs = {x_id, w_id, b_id};
  conv.outputs = {mid};
  Node shuffle{.name = base + "_d2s",
               .op = OpKind::DepthToSpace,
               .attrs = BlockAttrs{.blocksize = big, .mode = BlockMode::Dcr},
               .inputs = {mid},
               .outputs = {final_out}};
  if (next) {
    graph.nodes[*next] = std::move(shuffle);  // in its place: the topological order holds
  } else {
    graph.nodes.insert(graph.nodes.begin() + static_cast<std::ptrdiff_t>(index) + 1, std::move(shuffle));
  }
  return true;
}

// The pixels of a node's first input, 0 outside [N, C, H, W].
std::int64_t input_pixels(const Graph& graph, std::size_t index) {
  const Node& node = graph.nodes[index];
  if (node.inputs.empty()) return 0;
  const Dims& d = graph.tensors[node.inputs[0]].dims;
  return d.size() == 4 ? d[2] * d[3] : 0;
}

// The ConvTranspose that one kernel computes as a single Conv with its DepthToSpace (transposes_as_convs,
// whole).
bool enlarges_whole(const Graph& graph, const Node& node) {
  const auto* a = std::get_if<ConvTransposeAttrs>(&node.attrs);
  if (node.op != OpKind::ConvTranspose || a == nullptr || node.inputs.size() < 2) return false;
  const Dims& w = graph.tensors[node.inputs[1]].dims;
  if (w.size() != 4 || w[0] % 16 != 0 || w[1] % 16 != 0 || w[2] != 4 || w[3] != 4 ||
      a->strides != Pair{2, 2} || a->pads != Quad{1, 1, 1, 1})
    return false;
  return std::ranges::none_of(consumers(graph)[node.outputs[0]], [&](std::size_t reader) {
    const OpKind op = graph.nodes[reader].op;
    return op == OpKind::DepthToSpace || op == OpKind::SpaceToDepth;
  });
}

}  // namespace

int transposes_as_convs(Graph& graph, std::int64_t max_channels, bool phases, std::int64_t phases_min_pixels,
                        bool whole) {
  int rewritten = 0;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const bool single = whole && enlarges_whole(graph, graph.nodes[n]);
    const std::int64_t channels = single ? std::numeric_limits<std::int64_t>::max() : max_channels;
    if (rewrite(graph, n, channels, phases && !single && input_pixels(graph, n) >= phases_min_pixels))
      ++rewritten;
  }
  return rewritten;
}

}  // namespace kirari::lower
