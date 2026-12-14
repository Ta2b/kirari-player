// Disposition NHWC à canaux alignés sur 16, et enchaînement des passes.
#include <algorithm>
#include <format>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/log.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Canaux en dessous desquels un tenseur reste en Nchw : rangés par 16, le flot (2), une image
// (3) ou un masque (1) liraient et écriraient 5 à 16 fois leurs octets utiles.
constexpr std::int64_t kNhwcMinChannels = 8;

// Activation interne de rang 4 et flottante, d'au moins kNhwcMinChannels canaux : seule
// candidate à Nhwc16.
bool internal_image(const Graph& graph, TensorId id) {
  if (id == kNoTensor) return false;
  const Tensor& t = graph.tensors[id];
  return t.kind == TensorKind::Activation && t.known && t.dims.size() == 4 && t.type != DataType::I64 &&
         t.dims[1] >= kNhwcMinChannels && !is_graph_output(graph, id);
}

// Les opérations qui lisent toute entrée image en Nhwc16 quelle qu'en soit la forme.
bool layout_free(OpKind op) {
  switch (op) {
    case OpKind::Conv:
    case OpKind::ConvTranspose:
    case OpKind::Relu:
    case OpKind::LeakyRelu:
    case OpKind::Sigmoid:
    case OpKind::Tanh:
    case OpKind::Clip:
    case OpKind::Reciprocal:
    case OpKind::FakeQuantInt8:
    case OpKind::Cast:
    case OpKind::Identity:
    case OpKind::Concat:
    case OpKind::Split:
    case OpKind::Slice:
    case OpKind::Pad:
    case OpKind::Resize:
    case OpKind::DepthToSpace:
    case OpKind::SpaceToDepth:
    case OpKind::AveragePool:
      return true;
    default:
      return false;
  }
}

// Le nœud sait-il lire ou écrire ce tenseur en NHWC ? Les opérations qui
// réinterprètent les axes (Reshape, Transpose, Gather…) ne le savent pas.
bool accepts_nhwc(const Graph& graph, const Node& node, TensorId id) {
  if (layout_free(node.op)) return true;
  switch (node.op) {
    case OpKind::Add:
    case OpKind::Sub:
    case OpKind::Mul:
    case OpKind::Div:
    case OpKind::PRelu:  // un opérande diffusé reste en Nchw
      return graph.tensors[id].dims == graph.tensors[node.outputs[0]].dims;
    case OpKind::GridSample:  // la grille [N, H, W, 2] n'a pas de canaux ; [N, 2, H, W] en a deux
      return id != node.inputs[1] || std::get<GridSampleAttrs>(node.attrs).grid_nchw;
    default:
      return false;
  }
}

// Activations internes d'images d'un nœud, couplées : une seule disposition pour toutes.
// Une convolution relit son entrée par son propre noyau : elle peut changer de
// disposition, seuls sa sortie et son résiduel (lu élément par élément) sont couplés.
std::vector<TensorId> coupled(const Graph& graph, const Node& node) {
  std::vector<TensorId> candidates;
  if (node.op == OpKind::Conv) {
    candidates.push_back(node.outputs[0]);
    if (node.inputs.size() > kConvResidual) candidates.push_back(node.inputs[kConvResidual]);
  } else if (node.op == OpKind::GridSample) {
    // La grille est lue par position, dans sa propre disposition : seules l'image et la sortie
    // sont couplées.
    candidates = {node.inputs[0], node.outputs[0]};
  } else if (node.op != OpKind::ConvTranspose) {
    candidates = node.inputs;
    candidates.insert(candidates.end(), node.outputs.begin(), node.outputs.end());
  }
  std::vector<TensorId> ids;
  for (const TensorId id : candidates) {
    if (internal_image(graph, id) && accepts_nhwc(graph, node, id)) ids.push_back(id);
  }
  return ids;
}

// Au-delà, la copie coûte plus que ce que la Conv y gagne. Depuis la copie par paquets de huit canaux
// (net_unary.comp, flat_copy 2), mesurée sur DistilDRBA en 1080p (RTX 4070 Ti, banc [.drba_fused_banc]) :
// bloc 2, 109 canaux en 480 × 272, copie 0,128 ms pour une tête 0,416 → 0,084 ms ; bloc 1,
// copie 0,022 ms pour 0,168 → 0,065 ms (passe 2,68 → 2,41 ms). Avant elle, une copie élément par élément
// (0,39 ms au bloc 2) perdait au-delà de 4 Mio.
constexpr std::uint64_t kNhwcCopyMaxBytes = std::uint64_t{64} << 20U;

// Entrée du graphe que seules des Conv lisent, et seulement comme image (kConvX), assez petite pour que sa
// copie Nhwc16, qui leur ouvre les variantes rapides, se paie.
bool conv_only_input(const Graph& graph, std::span<const std::size_t> readers, TensorId id,
                     std::uint64_t max_bytes = kNhwcCopyMaxBytes) {
  const Tensor& t = graph.tensors[id];
  if (!t.known || t.dims.size() != 4 || t.type == DataType::I64 || t.dims[1] < kNhwcMinChannels ||
      is_graph_output(graph, id) || readers.empty() || storage_bytes(t) > max_bytes)
    return false;
  return std::ranges::all_of(readers, [&](std::size_t r) {
    const Node& node = graph.nodes[r];
    if (node.op != OpKind::Conv || node.inputs[kConvX] != id) return false;
    return std::ranges::count(node.inputs, id) == 1;
  });
}

}  // namespace

int inputs_as_nhwc(Graph& graph, std::int64_t min_channels) {
  const std::vector<std::vector<std::size_t>> readers = consumers(graph);
  std::vector<std::pair<std::size_t, TensorId>> copies;
  for (const TensorId id : graph.inputs) {
    if (!conv_only_input(graph, readers[id], id) || graph.tensors[id].dims[1] < min_channels) continue;
    copies.emplace_back(*std::ranges::min_element(readers[id]), id);
  }
  // Chaque insertion décale les nœuds qui suivent : du dernier premier lecteur au premier.
  std::ranges::sort(copies, std::greater{});
  for (const auto& [first, id] : copies) {
    Tensor copy = graph.tensors[id];
    copy.name += "/nhwc16";
    copy.kind = TensorKind::Activation;
    const TensorId inner = add_tensor(graph, std::move(copy));
    replace_uses(graph, id, inner);
    // Juste avant le premier lecteur : la copie ne vit pas plus longtemps que nécessaire.
    graph.nodes.insert(
        graph.nodes.begin() + static_cast<std::ptrdiff_t>(first),
        Node{.name = graph.tensors[inner].name, .op = OpKind::Identity, .inputs = {id}, .outputs = {inner}});
  }
  return static_cast<int>(copies.size());
}

int inputs_as_nhwc_external(Graph& graph, std::int64_t min_channels) {
  const std::vector<std::vector<std::size_t>> readers = consumers(graph);
  int count = 0;
  for (const TensorId id : graph.inputs) {
    if (!conv_only_input(graph, readers[id], id, std::numeric_limits<std::uint64_t>::max()) ||
        graph.tensors[id].dims[1] < min_channels)
      continue;
    graph.tensors[id].layout = Layout::Nhwc16;
    ++count;
  }
  return count;
}

int outputs_as_nhwc_external(Graph& graph, std::int64_t min_channels) {
  const std::vector<std::size_t> producer = producers(graph);
  int count = 0;
  for (const TensorId id : graph.outputs) {
    Tensor& t = graph.tensors[id];
    if (!t.known || t.dims.size() != 4 || t.type == DataType::I64 || t.dims[1] < kNhwcMinChannels ||
        t.dims[1] < min_channels || producer[id] == kNoNode || is_graph_input(graph, id))
      continue;
    const Node& node = graph.nodes[producer[id]];
    const bool concat = node.op == OpKind::Concat && std::ranges::all_of(node.inputs, [&](TensorId in) {
                          return graph.tensors[in].layout == Layout::Nhwc16;
                        });
    if (node.op != OpKind::Conv && !concat) continue;
    t.layout = Layout::Nhwc16;
    ++count;
  }
  return count;
}

int assign_layout(Graph& graph) {
  std::vector<bool> nhwc(graph.tensors.size(), false);
  for (TensorId id = 0; id < graph.tensors.size(); ++id) nhwc[id] = internal_image(graph, id);
  // Un tenseur qu'un de ses nœuds ne sait pas ranger en NHWC reste en Nchw.
  for (const Node& node : graph.nodes) {
    for (const auto* list : {&node.inputs, &node.outputs}) {
      for (const TensorId id : *list) {
        if (id != kNoTensor && !accepts_nhwc(graph, node, id)) nhwc[id] = false;
      }
    }
  }
  // Point fixe : si une activation couplée d'un nœud reste en Nchw, toutes le restent.
  for (bool changed = true; changed;) {
    changed = false;
    for (const Node& node : graph.nodes) {
      const std::vector<TensorId> ids = coupled(graph, node);
      const bool any_nchw = std::ranges::any_of(ids, [&](TensorId id) { return !nhwc[id]; });
      for (const TensorId id : ids) {
        if (any_nchw && nhwc[id]) {
          nhwc[id] = false;
          changed = true;
        }
      }
    }
  }
  int count = 0;
  for (TensorId id = 0; id < graph.tensors.size(); ++id) {
    graph.tensors[id].layout = nhwc[id] ? Layout::Nhwc16 : Layout::Nchw;
    count += nhwc[id] ? 1 : 0;
  }
  return count;
}

std::expected<PassStats, Refusal> optimize(Graph& graph, const OptimizeOptions& options) {
  for (const Tensor& tensor : graph.tensors) {
    if (!tensor.known) {
      return std::unexpected(Refusal{RefusalCode::ShapeInvalid,
                                     std::format("{} : forme inconnue, infer_shapes d'abord", tensor.name)});
    }
  }
  PassStats stats;
  auto folded = fold_constants(graph);
  if (!folded) return std::unexpected(folded.error());
  stats.folded = *folded;
  stats.dead = eliminate_dead_code(graph);
  stats.identities = eliminate_identities(graph);
  stats.gathers = gathers_as_slices(graph);
  stats.tiles = tiles_as_expands(graph);
  stats.ranks = squeeze_unit_batch(graph);
  if (stats.ranks > 0) stats.dead += eliminate_dead_code(graph);
  stats.pixel_shuffles = fuse_pixel_shuffles(graph);
  stats.grid_transposes = fold_grid_transposes(graph);
  if (options.transpose_conv_channels > 0)
    stats.transposes = transposes_as_convs(graph, options.transpose_conv_channels, options.transpose_phases,
                                           options.transpose_phases_min_pixels);
  stats.space_pairs = cancel_space_pairs(graph);
  stats.bias = fuse_conv_bias(graph);
  stats.quants = fuse_int8_quant(graph);
  stats.residuals = fuse_residuals(graph);
  stats.activations = fuse_activations(graph);
  stats.gates = fuse_gates(graph);
  stats.spaces = fuse_spaces(graph);
  stats.luma_chroma = fuse_luma_chroma(graph);
  stats.dead += eliminate_dead_code(graph);
  if (options.input_nhwc && !options.input_nhwc_external)
    stats.input_copies = inputs_as_nhwc(graph, options.input_nhwc_min_channels);
  stats.nhwc = assign_layout(graph);
  if (options.input_nhwc_external)
    stats.nhwc += inputs_as_nhwc_external(graph, options.input_nhwc_min_channels);
  if (options.output_nhwc_external) stats.nhwc += outputs_as_nhwc_external(graph);
  if (auto ok = validate(graph); !ok) return std::unexpected(ok.error());
  make_logger()->debug(
      "passes : {} pliés, {} morts, {} sans effet, {} réarrangements, {} biais, {} arrondis INT8, {} "
      "résiduels, "
      "{} activations, {} portes, {} DepthToSpace fondus, {} fins luma et couleur, {} grilles repliées, {} "
      "ConvTranspose en Conv, {} paires DepthToSpace et SpaceToDepth annulées, {} entrées copiées en NHWC16, "
      "{} tenseurs NHWC16 ; {} nœuds restants",
      stats.folded, stats.dead, stats.identities, stats.pixel_shuffles, stats.bias, stats.quants,
      stats.residuals, stats.activations, stats.gates, stats.spaces, stats.luma_chroma, stats.grid_transposes,
      stats.transposes, stats.space_pairs, stats.input_copies, stats.nhwc, graph.nodes.size());
  return stats;
}

}  // namespace kirari::lower
