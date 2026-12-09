#include "onnx/gmfss_pair_native.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/onnx_conv_node.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

std::unexpected<Refusal> missing(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::FieldMissing, "GMFSS natif : paire non reconnue : " + std::move(detail)});
}

// Une convolution lue : ses poids rangés, et ses nœuds dans le graphe (le FeatureNet passe deux fois).
struct Read {
  GmfssGridConv conv;
  std::vector<const ir::Node*> nodes;
};

// La convolution 3 × 3 « gmfss.<name> » de pas stride, bord 1 : ses nœuds, chacun aux attributs attendus ;
// poids ONNX [cout][cin][3][3] rangés [cout][9][cin], et biais.
std::expected<Read, Refusal> read_conv(const OnnxView& view, std::string_view name, int stride) {
  const std::string weight_name = std::format("gmfss.{}.weight", name);
  const std::string bias_name = std::format("gmfss.{}.bias", name);
  const ir::Tensor* weight = view.constant(weight_name);
  const ir::Tensor* bias = view.constant(bias_name);
  if (weight == nullptr || bias == nullptr) return missing(std::format("poids ou biais de {}", name));
  Read read{.nodes = onnx_convs_of(view, weight_name, bias_name, "Conv")};
  if (read.nodes.empty()) return missing(std::format("{} : Conv attendue", name));
  for (const ir::Node* node : read.nodes) {
    if (const char* why = onnx_conv_problem(*node, 3, stride, 1); why != nullptr)
      return missing(std::format("{} : {} hors de la 3×3 de pas {} attendue", name, why, stride));
  }
  const std::vector<std::int64_t>& d = weight->dims;
  if (d.size() != 4 || d[2] != 3 || d[3] != 3) return missing(std::format("{} : poids 3×3 attendus", name));
  GmfssGridConv& conv = read.conv;
  conv = {.cin = static_cast<int>(d[1]), .cout = static_cast<int>(d[0]), .stride = stride};
  const auto cin = static_cast<std::size_t>(conv.cin);
  const auto cout = static_cast<std::size_t>(conv.cout);
  const std::vector<float>& from = weight->floats;
  if (from.size() != cin * cout * 9 || bias->floats.size() != cout)
    return missing(std::format("{} : taille des poids ou du biais", name));
  conv.weights.resize(from.size());
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t t = 0; t < 9; ++t) conv.weights[(o * 9 + t) * cin + c] = from[(o * cin + c) * 9 + t];
  conv.bias = bias->floats;
  return read;
}

// Les tenseurs qu'écrivent les nœuds d'une convolution.
std::vector<std::string_view> outputs(const Read& read) {
  std::vector<std::string_view> out;
  out.reserve(read.nodes.size());
  for (const ir::Node* node : read.nodes) out.emplace_back(node->outputs[0]);
  return out;
}

// La pente du PReLU devant chaque nœud de la convolution, la même partout ; chaque PReLU lit un tenseur de
// from (vide : n'importe lequel).
std::expected<float, Refusal> slope_before(const OnnxView& view, const Read& read, std::string_view name,
                                           const std::vector<std::string_view>& from) {
  std::optional<float> slope;
  for (const ir::Node* node : read.nodes) {
    const auto prelu = onnx_prelu(view, node->inputs[0]);
    if (!prelu || (slope && *slope != prelu->slope) ||
        (!from.empty() && std::ranges::find(from, prelu->input) == from.end()))
      return missing(std::format("{} : PReLU attendu devant la convolution, sur le tenseur précédent", name));
    slope = prelu->slope;
  }
  if (!slope) return missing(std::format("{} : convolution sans nœud", name));
  return *slope;
}

// Le tenseur nouveau de level, aux canaux de la convolution (rembourrés à 16, ou à 8 pour une petite sortie).
int add_tensor(GmfssGrid& grid, int level, int channels) {
  grid.tensors.push_back({.level = level, .channels = channels});
  return static_cast<int>(grid.tensors.size()) - 1;
}

int padded(int channels) {
  return channels <= 8 ? 8 : (channels + 15) / 16 * 16;
}

// FeatureNet : trois blocs PReLU, convolution de pas 2, PReLU, convolution. Le second PReLU passe en sortie
// de la première convolution, le premier à la lecture.
std::expected<GmfssGrid, Refusal> features(const OnnxView& view) {
  GmfssGrid grid;
  add_tensor(grid, kGmfssFullLevel, 16);
  constexpr std::array<int, kGmfssFeatureLevels> kChannels{64, 128, 192};
  for (int level = 0; level < kGmfssFeatureLevels; ++level)
    add_tensor(grid, level, kChannels[static_cast<std::size_t>(level)]);
  int from = kGmfssFeatureImage;
  std::vector<std::string_view> previous;  // l'image : n'importe quel tenseur
  for (int b = 1; b <= kGmfssFeatureLevels; ++b) {
    const std::string name1 = std::format("feat_ext.block{}.1", b);
    const std::string name3 = std::format("feat_ext.block{}.3", b);
    auto first = read_conv(view, name1, 2);
    if (!first) return std::unexpected(std::move(first.error()));
    auto second = read_conv(view, name3, 1);
    if (!second) return std::unexpected(std::move(second.error()));
    auto s0 = slope_before(view, *first, name1, previous);
    if (!s0) return std::unexpected(std::move(s0.error()));
    auto s2 = slope_before(view, *second, name3, outputs(*first));
    if (!s2) return std::unexpected(std::move(s2.error()));
    previous = outputs(*second);
    first->conv.in_slope = *s0;
    first->conv.out_slope = *s2;
    const int temp = add_tensor(grid, b - 1, padded(first->conv.cout));
    grid.steps.push_back({.conv = std::move(first->conv), .from = from, .to = temp});
    grid.steps.push_back({.conv = std::move(second->conv), .from = temp, .to = b});
    from = b;
  }
  return grid;
}

// MetricNet : metric_in, trois résiduels (PReLU, convolution, plus l'entrée du bloc), PReLU et metric_out. La
// queue tanh × 10 est celle du noyau qui écrit la métrique dans les mouvements.
std::expected<GmfssGrid, Refusal> metric(const OnnxView& view) {
  GmfssGrid grid;
  add_tensor(grid, 0, 16);
  const int out = add_tensor(grid, 0, 8);
  auto head = read_conv(view, "metricnet.metric_in", 1);
  if (!head) return std::unexpected(std::move(head.error()));
  int from = add_tensor(grid, 0, padded(head->conv.cout));
  std::vector<std::string_view> previous = outputs(*head);
  grid.steps.push_back({.conv = std::move(head->conv), .from = kGmfssMetricInput, .to = from});
  for (int i = 1; i <= 3; ++i) {
    const std::string name = std::format("metricnet.metric_net{}.1", i);
    auto conv = read_conv(view, name, 1);
    if (!conv) return std::unexpected(std::move(conv.error()));
    auto slope = slope_before(view, *conv, name, previous);
    if (!slope) return std::unexpected(std::move(slope.error()));
    // Le résiduel : chaque sortie de la convolution s'ajoute au tenseur que son PReLU lisait.
    std::vector<std::string_view> sums;
    for (const ir::Node* node : conv->nodes) {
      const auto prelu = onnx_prelu(view, node->inputs[0]);
      if (!prelu) return missing(name + " : PReLU attendu devant la convolution");
      const ir::Node* sum = onnx_sum_of(view, node->outputs[0], prelu->input);
      if (sum == nullptr) return missing(name + " : somme avec l'entrée du bloc attendue");
      sums.emplace_back(sum->outputs[0]);
    }
    previous = std::move(sums);
    conv->conv.in_slope = *slope;
    const int to = add_tensor(grid, 0, padded(conv->conv.cout));
    grid.steps.push_back({.conv = std::move(conv->conv), .from = from, .skip = from, .to = to});
    from = to;
  }
  auto last = read_conv(view, "metricnet.metric_out.1", 1);
  if (!last) return std::unexpected(std::move(last.error()));
  auto slope = slope_before(view, *last, "metricnet.metric_out.1", previous);
  if (!slope) return std::unexpected(std::move(slope.error()));
  if (last->conv.cout != 2) return missing("metric_out : deux sorties attendues");
  last->conv.in_slope = *slope;
  grid.steps.push_back({.conv = std::move(last->conv), .from = from, .to = out});
  return grid;
}

int level_after(int level, int stride) {
  if (stride == 1) return level;
  return level == kGmfssFullLevel ? 0 : level + 1;
}

std::expected<void, Refusal> check_step(const GmfssGrid& grid, const GmfssGridStep& step, bool image) {
  const GmfssGridTensor& in = grid.tensors[static_cast<std::size_t>(step.from)];
  const GmfssGridTensor& out = grid.tensors[static_cast<std::size_t>(step.to)];
  const GmfssGridConv& conv = step.conv;
  if (conv.transposed || step.shuffle || (conv.stride != 1 && conv.stride != 2))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "3 × 3 de pas 1 ou 2 attendue"});
  if (image && (conv.stride != 2 || conv.cin > 3))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "l'image : 3 canaux, pas 2"});
  if ((conv.cin + 15) / 16 * 16 != in.channels)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "canaux d'entrée"});
  if (level_after(in.level, conv.stride) != out.level)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "taille de sortie"});
  if (conv.cout > out.channels || out.channels > (conv.cout + 15) / 16 * 16 || out.channels % 8 != 0)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "canaux de sortie"});
  if (step.skip >= 0) {
    const GmfssGridTensor& skip = grid.tensors[static_cast<std::size_t>(step.skip)];
    if (skip.level != out.level || skip.channels != out.channels)
      return std::unexpected(Refusal{RefusalCode::FieldMissing, "résiduel"});
  }
  if (conv.weights.size() != static_cast<std::size_t>(conv.cout) * static_cast<std::size_t>(conv.cin) * 9U ||
      conv.bias.size() != static_cast<std::size_t>(conv.cout))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "poids"});
  return {};
}

// Un réseau dont le tenseur 0 est l'entrée (image : trois plans) et les tenseurs 1 à outputs les sorties.
std::expected<void, Refusal> check_net(const GmfssGrid& grid, std::string_view what, int outputs,
                                       bool image) {
  const auto count = static_cast<int>(grid.tensors.size());
  if (count <= outputs || grid.steps.empty()) return missing(std::format("{} : réseau vide", what));
  std::vector<bool> written(grid.tensors.size(), false);
  written[0] = true;
  for (std::size_t s = 0; s < grid.steps.size(); ++s) {
    const GmfssGridStep& step = grid.steps[s];
    const auto bad = [&](std::string_view why) {
      return missing(std::format("{}, convolution {} : {}", what, s, why));
    };
    if (step.from < 0 || step.from >= count || step.to < 1 || step.to >= count || step.skip >= count ||
        step.to == step.from || step.to == step.skip)
      return bad("tenseurs");
    if (!written[static_cast<std::size_t>(step.from)] ||
        (step.skip >= 0 && !written[static_cast<std::size_t>(step.skip)]))
      return bad("lit un tenseur pas encore écrit");
    if (step.skip == 0) return bad("l'entrée n'est pas un résiduel");
    const bool reads_image = image && step.from == 0;
    if (auto ok = check_step(grid, step, reads_image); !ok) return bad(ok.error().detail);
    written[static_cast<std::size_t>(step.to)] = true;
  }
  for (int i = 1; i <= outputs; ++i) {
    if (!written[static_cast<std::size_t>(i)])
      return missing(std::format("{} : sortie {} pas écrite", what, i));
  }
  return {};
}

}  // namespace

std::expected<GmfssPairNets, Refusal> gmfss_pair_nets(std::span<const std::byte> pair) {
  auto parsed = ir::read_onnx(pair);
  if (!parsed) return std::unexpected(Refusal{RefusalCode::ModelUnreadable, parsed.error().detail});
  const OnnxView view(*parsed);
  auto feature_net = features(view);
  if (!feature_net) return std::unexpected(std::move(feature_net.error()));
  auto metric_net = metric(view);
  if (!metric_net) return std::unexpected(std::move(metric_net.error()));
  GmfssPairNets nets{.features = std::move(*feature_net), .metric = std::move(*metric_net)};
  if (auto ok = gmfss_pair_check(nets); !ok) return std::unexpected(std::move(ok.error()));
  return nets;
}

std::expected<void, Refusal> gmfss_pair_check(const GmfssPairNets& nets) {
  const auto image = nets.features.tensors.empty() ? GmfssGridTensor{} : nets.features.tensors.front();
  if (image.level != kGmfssFullLevel || image.channels != 16) return missing("FeatureNet : l'image d'entrée");
  if (auto ok = check_net(nets.features, "FeatureNet", kGmfssFeatureLevels, true); !ok) return ok;
  for (int level = 0; level < kGmfssFeatureLevels; ++level) {
    if (nets.features.tensors[static_cast<std::size_t>(level) + 1].level != level)
      return missing(std::format("FeatureNet : sortie {} hors de son niveau", level + 1));
  }
  const auto input = nets.metric.tensors.empty() ? GmfssGridTensor{} : nets.metric.tensors.front();
  if (input.level != 0 || input.channels != 16) return missing("MetricNet : l'entrée");
  if (auto ok = check_net(nets.metric, "MetricNet", kGmfssMetricOutput, false); !ok) return ok;
  const GmfssGridTensor& out = nets.metric.tensors[kGmfssMetricOutput];
  if (out.level != 0 || out.channels != 8) return missing("MetricNet : la sortie, 8 canaux attendus");
  return {};
}

}  // namespace kirari::onnx
