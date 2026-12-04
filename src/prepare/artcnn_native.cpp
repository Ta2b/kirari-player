// Sections : Lecture du graphe ; Calcul du processeur.
#include "prepare/artcnn_native.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <utility>

#include "lower/onnx_model.h"

// --- Lecture du graphe ---

namespace kirari::prepare {
namespace {

namespace onnx = lower::onnx;

std::unexpected<Refusal> unknown(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::FieldMissing, "ArtCNN natif : graphe non reconnu : " + std::move(detail)});
}

const onnx::Attribute* attribute(const onnx::Node& node, std::string_view name) {
  const auto found = std::ranges::find(node.attributes, name, &onnx::Attribute::name);
  return found == node.attributes.end() ? nullptr : &*found;
}

// Un attribut INTS absent ou dont chaque valeur vaut want.
bool ints_are(const onnx::Node& node, std::string_view name, std::int64_t want) {
  const onnx::Attribute* found = attribute(node, name);
  return found == nullptr || std::ranges::all_of(found->ints, [want](std::int64_t v) { return v == want; });
}

bool string_is(const onnx::Node& node, std::string_view name, std::string_view want, bool absent_ok) {
  const onnx::Attribute* found = attribute(node, name);
  return found == nullptr ? absent_ok : found->s == want;
}

bool int_is(const onnx::Node& node, std::string_view name, std::int64_t want, bool absent_ok) {
  const onnx::Attribute* found = attribute(node, name);
  return found == nullptr ? absent_ok : found->i == want;
}

// Les nœuds dans l'ordre du fichier, pris un à un : chacun doit être celui que l'enveloppe et le réseau
// écrivent, et lire ce que le précédent attendu a rendu.
struct Reader {
  const onnx::Graph& graph;
  std::map<std::string, const onnx::Tensor*, std::less<>> constants;
  std::size_t next = 0;

  explicit Reader(const onnx::Graph& g) : graph(g) {
    for (const onnx::Tensor& t : g.initializers) constants.emplace(t.name, &t);
  }
  const onnx::Tensor* constant(std::string_view name) const {
    const auto found = constants.find(name);
    return found != constants.end() ? found->second : nullptr;
  }
  // Le nœud suivant : l'opérateur op, une sortie, et inputs[0] == from.
  std::expected<const onnx::Node*, Refusal> take(std::string_view op, std::string_view from) {
    if (next >= graph.nodes.size()) return unknown(std::format("{} manquant après {}", op, from));
    const onnx::Node& node = graph.nodes[next++];
    if (node.op_type != op || !onnx::is_default_domain(node.domain) || node.outputs.size() != 1 ||
        node.inputs.empty() || node.inputs[0] != from)
      return unknown(std::format("{} attendu sur {}, {} « {} » trouvé", op, from, node.op_type, node.name));
    return &node;
  }
  // Une constante à une seule valeur (Clip).
  std::expected<float, Refusal> scalar(const onnx::Node& node, std::size_t input) const {
    const onnx::Tensor* t = input < node.inputs.size() ? constant(node.inputs[input]) : nullptr;
    if (t == nullptr || t->floats.size() != 1) return unknown(node.name + " : borne constante attendue");
    return t->floats[0];
  }
};

// Pas 1 et bord 1 (pads explicites ou auto_pad SAME), sans groupes ni dilatation.
bool same_3x3(const onnx::Node& node) {
  const onnx::Attribute* pad = attribute(node, "auto_pad");
  const bool same = pad != nullptr && (pad->s == "SAME_UPPER" || pad->s == "SAME_LOWER");
  const bool explicit_pads = (pad == nullptr || pad->s == "NOTSET") && attribute(node, "pads") != nullptr &&
                             ints_are(node, "pads", 1);
  return (same || explicit_pads) && int_is(node, "group", 1, true) && ints_are(node, "strides", 1) &&
         ints_are(node, "dilations", 1) && ints_are(node, "kernel_shape", 3);
}

// Une Conv 3 × 3 (same_3x3) à poids constants : ses poids rangés [cout][9][cin], son biais (zéros sans
// biais).
std::expected<RifeNativeLayer, Refusal> conv3(const Reader& r, const onnx::Node& node) {
  const onnx::Tensor* w = node.inputs.size() >= 2 ? r.constant(node.inputs[1]) : nullptr;
  if (w == nullptr || w->dims.size() != 4 || w->dims[2] != 3 || w->dims[3] != 3)
    return unknown(node.name + " : poids constants 3×3 attendus");
  if (!same_3x3(node)) return unknown(node.name + " : bords, pas, groupes ou dilatation");
  RifeNativeLayer layer;
  layer.cout = static_cast<int>(w->dims[0]);
  layer.cin = static_cast<int>(w->dims[1]);
  const auto cout = static_cast<std::size_t>(layer.cout), cin = static_cast<std::size_t>(layer.cin);
  if (layer.cout < 1 || layer.cin < 1 || w->floats.size() != cout * cin * 9)
    return unknown(node.name + " : taille des poids");
  layer.weights.resize(w->floats.size());
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t t = 0; t < 9; ++t)
        layer.weights[(o * 9 + t) * cin + c] = w->floats[(o * cin + c) * 9 + t];
  layer.bias.assign(cout, 0.F);
  if (node.inputs.size() >= 3 && !node.inputs[2].empty()) {
    const onnx::Tensor* b = r.constant(node.inputs[2]);
    if (b == nullptr || b->floats.size() != cout) return unknown(node.name + " : biais");
    layer.bias = b->floats;
  }
  return layer;
}

// Un Concat de trois fois from sur les canaux.
std::expected<std::string, Refusal> triple(Reader& r, const std::string& from) {
  auto node = r.take("Concat", from);
  if (!node) return std::unexpected(std::move(node.error()));
  const auto& in = (*node)->inputs;
  if (in.size() != 3 || in[1] != from || in[2] != from || !int_is(**node, "axis", 1, false))
    return unknown((*node)->name + " : trois fois la même composante attendues");
  return (*node)->outputs[0];
}

// La luma : Conv 1 × 1 de rgb, trois composantes vers une, sans biais. Rend Y'.
std::expected<std::string, Refusal> luma(Reader& r, ArtcnnNative& net, const std::string& rgb) {
  auto node = r.take("Conv", rgb);
  if (!node) return std::unexpected(std::move(node.error()));
  const auto& in = (*node)->inputs;
  const onnx::Tensor* w = in.size() >= 2 ? r.constant(in[1]) : nullptr;
  const bool biased = in.size() >= 3 && !in[2].empty();
  if (w == nullptr || w->floats.size() != 3 || w->dims != std::vector<std::int64_t>{1, 3, 1, 1} || biased ||
      !int_is(**node, "group", 1, true) || !ints_are(**node, "pads", 0) || !ints_are(**node, "strides", 1))
    return unknown((*node)->name + " : luma 1×1 de trois composantes attendue");
  std::ranges::copy(w->floats, net.luma.begin());
  return (*node)->outputs[0];
}

// La couleur agrandie : Resize ×2 de from, bilinéaire demi-pixel.
std::expected<std::string, Refusal> resized(Reader& r, const std::string& from) {
  auto node = r.take("Resize", from);
  if (!node) return std::unexpected(std::move(node.error()));
  const auto& in = (*node)->inputs;
  const onnx::Tensor* scales = in.size() == 3 && in[1].empty() ? r.constant(in[2]) : nullptr;
  if (scales == nullptr || scales->floats != std::vector<float>{1.F, 1.F, 2.F, 2.F} ||
      !string_is(**node, "mode", "linear", false) ||
      !string_is(**node, "coordinate_transformation_mode", "half_pixel", false) ||
      !int_is(**node, "antialias", 0, true) || !int_is(**node, "exclude_outside", 0, true))
    return unknown((*node)->name + " : couleur agrandie ×2 en bilinéaire demi-pixel attendue");
  return (*node)->outputs[0];
}

// L'enveloppe d'entrée : Cast vers FLOAT, luma, puis la couleur rgb − Y'³ agrandie. Rend Y' et la couleur
// agrandie.
std::expected<std::pair<std::string, std::string>, Refusal> wrapper_in(Reader& r, ArtcnnNative& net) {
  auto cast = r.take("Cast", net.input);
  if (!cast) return std::unexpected(std::move(cast.error()));
  if (!int_is(**cast, "to", onnx::kFloat, false))
    return unknown((*cast)->name + " : Cast vers FLOAT attendu");
  const std::string rgb = (*cast)->outputs[0];
  auto y = luma(r, net, rgb);
  if (!y) return std::unexpected(std::move(y.error()));
  auto y3 = triple(r, *y);
  if (!y3) return std::unexpected(std::move(y3.error()));
  auto sub = r.take("Sub", rgb);
  if (!sub) return std::unexpected(std::move(sub.error()));
  if ((*sub)->inputs.size() != 2 || (*sub)->inputs[1] != *y3) return unknown((*sub)->name + " : rgb − luma");
  auto chroma = resized(r, (*sub)->outputs[0]);
  if (!chroma) return std::unexpected(std::move(chroma.error()));
  return std::pair{*y, *chroma};
}

// 1 → C, C → C cinq fois, C → 4.
std::expected<void, Refusal> check_channels(ArtcnnNative& net) {
  net.channels = net.layers[0].cout;
  for (int i = 0; i < ArtcnnNative::kLayers; ++i) {
    const RifeNativeLayer& l = net.layers[static_cast<std::size_t>(i)];
    const int cin = i == 0 ? 1 : net.channels, cout = i + 1 == ArtcnnNative::kLayers ? 4 : net.channels;
    if (l.cin != cin || l.cout != cout)
      return unknown(
          std::format("convolution {} : {} → {} canaux au lieu de {} → {}", i, l.cin, l.cout, cin, cout));
  }
  return {};
}

// La luma agrandie : DepthToSpace DCR ×2 des quatre phases, puis Clip à bornes constantes.
std::expected<std::string, Refusal> upscaled_luma(Reader& r, ArtcnnNative& net, const std::string& from) {
  auto d2s = r.take("DepthToSpace", from);
  if (!d2s) return std::unexpected(std::move(d2s.error()));
  if (!int_is(**d2s, "blocksize", 2, false) || !string_is(**d2s, "mode", "DCR", true))
    return unknown((*d2s)->name + " : DepthToSpace DCR ×2 attendu");
  auto clip = r.take("Clip", (*d2s)->outputs[0]);
  if (!clip) return std::unexpected(std::move(clip.error()));
  auto low = r.scalar(**clip, 1), high = r.scalar(**clip, 2);
  if (!low || !high || !(*low < *high)) return unknown((*clip)->name + " : bornes de la luma");
  net.low = *low;
  net.high = *high;
  return (*clip)->outputs[0];
}

// Le réseau d'Artoriuz, de y à la luma agrandie bornée.
std::expected<std::string, Refusal> body(Reader& r, ArtcnnNative& net, const std::string& y) {
  std::string current = y, first;
  for (int i = 0; i < ArtcnnNative::kLayers; ++i) {
    auto node = r.take("Conv", current);
    if (!node) return std::unexpected(std::move(node.error()));
    auto layer = conv3(r, **node);
    if (!layer) return std::unexpected(std::move(layer.error()));
    current = (*node)->outputs[0];
    if (i == 0) first = current;
    if (i >= 1 && i <= 4) {
      auto relu = r.take("Relu", current);
      if (!relu) return std::unexpected(std::move(relu.error()));
      layer->slope.assign(static_cast<std::size_t>(layer->cout), 0.F);
      current = (*relu)->outputs[0];
    }
    if (i == 5) {
      auto add = r.take("Add", current);
      if (!add) return std::unexpected(std::move(add.error()));
      if ((*add)->inputs.size() != 2 || (*add)->inputs[1] != first)
        return unknown((*add)->name + " : résiduel de la première convolution attendu");
      current = (*add)->outputs[0];
    }
    net.layers.push_back(std::move(*layer));
  }
  if (auto ok = check_channels(net); !ok) return std::unexpected(std::move(ok.error()));
  return upscaled_luma(r, net, current);
}

// L'enveloppe de sortie : Y' agrandie ×3, + couleur, Clip [0, 1], Cast vers FLOAT16, la sortie du graphe.
std::expected<void, Refusal> wrapper_out(Reader& r, const ArtcnnNative& net, const std::string& y_up,
                                         const std::string& chroma_up) {
  auto y3 = triple(r, y_up);
  if (!y3) return std::unexpected(std::move(y3.error()));
  if (r.next >= r.graph.nodes.size()) return unknown("Add manquant");
  const onnx::Node& add = r.graph.nodes[r.next];
  const bool pair = add.inputs.size() == 2 && ((add.inputs[0] == chroma_up && add.inputs[1] == *y3) ||
                                               (add.inputs[1] == chroma_up && add.inputs[0] == *y3));
  auto taken = r.take("Add", add.inputs.empty() ? std::string_view{} : std::string_view(add.inputs[0]));
  if (!taken || !pair) return unknown(add.name + " : couleur + luma agrandies attendues");
  auto clip = r.take("Clip", add.outputs[0]);
  if (!clip) return std::unexpected(std::move(clip.error()));
  const auto low = r.scalar(**clip, 1), high = r.scalar(**clip, 2);
  if (!low || !high || *low != 0.F || *high != 1.F) return unknown((*clip)->name + " : Clip [0, 1] attendu");
  auto cast = r.take("Cast", (*clip)->outputs[0]);
  if (!cast) return std::unexpected(std::move(cast.error()));
  if (!int_is(**cast, "to", onnx::kFloat16, false) || (*cast)->outputs[0] != net.output ||
      r.next != r.graph.nodes.size())
    return unknown((*cast)->name + " : Cast FLOAT16 vers la sortie, en dernier, attendu");
  return {};
}

}  // namespace

std::expected<ArtcnnNative, Refusal> artcnn_native(std::span<const std::byte> onnx_bytes) {
  auto model = onnx::read_onnx(onnx_bytes);
  if (!model) return std::unexpected(std::move(model.error()));
  const onnx::Graph& graph = model->graph;
  Reader r(graph);
  ArtcnnNative net;
  std::vector<const onnx::ValueInfo*> inputs;
  for (const onnx::ValueInfo& info : graph.inputs)
    if (r.constant(info.name) == nullptr) inputs.push_back(&info);
  if (inputs.size() != 1 || graph.outputs.size() != 1 || inputs[0]->elem_type != onnx::kFloat16 ||
      graph.outputs[0].elem_type != onnx::kFloat16)
    return unknown("une entrée et une sortie FLOAT16 attendues");
  net.input = inputs[0]->name;
  net.output = graph.outputs[0].name;
  auto in = wrapper_in(r, net);
  if (!in) return std::unexpected(std::move(in.error()));
  auto y_up = body(r, net, in->first);
  if (!y_up) return std::unexpected(std::move(y_up.error()));
  if (auto out = wrapper_out(r, net, *y_up, in->second); !out) return std::unexpected(std::move(out.error()));
  return net;
}

// --- Calcul du processeur ---

namespace {

std::size_t at_of(int c, int y, int x, int h, int w) {
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(h) + static_cast<std::size_t>(y)) *
             static_cast<std::size_t>(w) +
         static_cast<std::size_t>(x);
}

// Conv 3 × 3 de bord 1 (zéros) : in [cin][h][w] vers [cout][h][w], résiduel puis activation compris.
std::vector<float> conv(const RifeNativeLayer& l, const std::vector<float>& in, int h, int w,
                        const std::vector<float>* skip) {
  std::vector<float> out(static_cast<std::size_t>(l.cout) * static_cast<std::size_t>(h) *
                         static_cast<std::size_t>(w));
  for (int o = 0; o < l.cout; ++o)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float sum = l.bias[static_cast<std::size_t>(o)];
        for (int t = 0; t < 9; ++t) {
          const int sy = y + t / 3 - 1, sx = x + t % 3 - 1;
          if (sy < 0 || sy >= h || sx < 0 || sx >= w) continue;
          const float* taps = l.weights.data() + at_of(o, 0, t, 1, 9) * static_cast<std::size_t>(l.cin);
          for (int c = 0; c < l.cin; ++c) sum += taps[c] * in[at_of(c, sy, sx, h, w)];
        }
        const std::size_t to = at_of(o, y, x, h, w);
        if (skip != nullptr) sum += (*skip)[to];
        if (!l.slope.empty() && sum < 0.F) sum *= l.slope[static_cast<std::size_t>(o)];
        out[to] = sum;
      }
  return out;
}

// Bilinéaire demi-pixel ×2, coordonnée bornée au bord : la sortie o prend 3/4 du point o / 2 et 1/4 de son
// voisin (au-dessus pour o pair, au-dessous pour o impair), borné à [0, n − 1].
int neighbour(int o, int n) {
  return std::clamp(o % 2 == 0 ? o / 2 - 1 : o / 2 + 1, 0, n - 1);
}

}  // namespace

std::vector<float> artcnn_forward(const ArtcnnNative& net, std::span<const float> rgb, int height,
                                  int width) {
  std::vector<float> chroma(at_of(3, 0, 0, height, width)), y(at_of(1, 0, 0, height, width));
  for (int i = 0; i < height; ++i)
    for (int j = 0; j < width; ++j) {
      const float r = rgb[at_of(0, i, j, height, width)], g = rgb[at_of(1, i, j, height, width)],
                  b = rgb[at_of(2, i, j, height, width)];
      const float lum = net.luma[0] * r + net.luma[1] * g + net.luma[2] * b;
      y[at_of(0, i, j, height, width)] = lum;
      chroma[at_of(0, i, j, height, width)] = r - lum;
      chroma[at_of(1, i, j, height, width)] = g - lum;
      chroma[at_of(2, i, j, height, width)] = b - lum;
    }
  const std::vector<float> first = conv(net.layers[0], y, height, width, nullptr);
  std::vector<float> x = first;
  for (std::size_t i = 1; i < net.layers.size(); ++i)
    x = conv(net.layers[i], x, height, width, i == 5 ? &first : nullptr);
  const int h2 = 2 * height, w2 = 2 * width;
  std::vector<float> out(at_of(3, 0, 0, h2, w2));
  for (int oy = 0; oy < h2; ++oy)
    for (int ox = 0; ox < w2; ++ox) {
      const int y0 = oy / 2, y1 = neighbour(oy, height), x0 = ox / 2, x1 = neighbour(ox, width);
      // DepthToSpace DCR : la phase (oy % 2, ox % 2) est le canal 2 · (oy % 2) + ox % 2.
      const float up_luma =
          std::clamp(x[at_of(2 * (oy % 2) + ox % 2, y0, x0, height, width)], net.low, net.high);
      for (int c = 0; c < 3; ++c) {
        const auto v = [&](int yy, int xx) { return chroma[at_of(c, yy, xx, height, width)]; };
        const float up =
            0.75F * (0.75F * v(y0, x0) + 0.25F * v(y0, x1)) + 0.25F * (0.75F * v(y1, x0) + 0.25F * v(y1, x1));
        out[at_of(c, oy, ox, h2, w2)] = std::clamp(up + up_luma, 0.F, 1.F);
      }
    }
  return out;
}

}  // namespace kirari::prepare
