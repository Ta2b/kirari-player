// Ce que l'autotuner trouve sans rien chronométrer (tune/autotune.h) : son cache texte, les rangs d'une
// table pré-réglée et le candidat par défaut, chacun vérifié contre le noyau direct avant d'être repris.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <fstream>
#include <sstream>
#include <string_view>
#include <utility>

#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"

namespace kirari::gpu::vk::net {

// --- Cache texte ---

namespace {

// Les colonnes d'une ligne séparées par des tabulations.
std::vector<std::string_view> columns(std::string_view line) {
  std::vector<std::string_view> out;
  for (std::size_t from = 0;;) {
    const std::size_t tab = line.find('\t', from);
    out.push_back(line.substr(from, tab == std::string_view::npos ? tab : tab - from));
    if (tab == std::string_view::npos) return out;
    from = tab + 1;
  }
}

}  // namespace

void Autotuner::read_cache(std::map<std::string, Remembered>& into) const {
  if (cache_file_.empty()) return;
  std::ifstream in(cache_file_);
  std::string line;
  while (std::getline(in, line)) {
    const std::vector<std::string_view> cells = columns(line);
    if (cells.size() < 3) continue;  // ligne abîmée : ignorée, elle se remesurera
    auto tuning = tuning_of(cells[2]);
    if (!tuning) continue;
    // Quatrième colonne, la version du pilote ; absente des caches plus anciens : revérifiée. Cinquième et
    // sixième, l'abaissement et les rangs d'une couche mesurée ; absents d'un cache plus ancien.
    Remembered entry{.choice = {.variant = std::string(cells[1]), .tuning = std::move(*tuning)},
                     .driver = cells.size() > 3 ? std::string(cells[3]) : std::string()};
    if (cells.size() > 5) {
      std::uint32_t lowering = 0;
      const auto [ptr, ec] = std::from_chars(cells[4].data(), cells[4].data() + cells[4].size(), lowering);
      if (ec == std::errc{} && ptr == cells[4].data() + cells[4].size()) {
        entry.lowering = lowering;
        entry.ranking = std::string(cells[5]);
      }
    }
    into.try_emplace(std::string(cells[0]), std::move(entry));
  }
}

std::expected<void, Refusal> Autotuner::save() const {
  if (cache_file_.empty()) return {};
  // Des choix tranchés pendant ou après une perte de l'appareil (mesures refusées) ne se gardent pas.
  if (context_.lost()) return {};
  // Par write_file : nom de travail propre à cet écrivain, puis renommage.
  // Les mesures qu'un autre processus (le lecteur, un export) a écrites depuis la lecture sont
  // gardées : les nôtres priment, les siennes s'ajoutent.
  std::map<std::string, Remembered> merged = cache_;
  read_cache(merged);
  std::ostringstream text;
  for (const auto& [key, entry] : merged) {
    text << key << '\t' << entry.choice.variant << '\t' << tuning_text(entry.choice) << '\t' << entry.driver;
    if (entry.lowering != 0) text << '\t' << entry.lowering << '\t' << entry.ranking;
    text << '\n';
  }
  const std::string bytes = text.str();
  return write_file(cache_file_, std::as_bytes(std::span(bytes)));
}

// --- Choix repris sans mesure ---

std::optional<KernelChoice> Autotuner::from_cache(const lower::Graph& graph, std::size_t node,
                                                  const std::string& key,
                                                  std::span<const KernelChoice> candidates) {
  const auto found = cache_.find(key);
  if (found == cache_.end() || !std::ranges::contains(candidates, found->second.choice)) return std::nullopt;
  Remembered& entry = found->second;
  if (entry.driver != profile_.driver_build) {
    // Tranché sous une autre version du pilote : sa sortie, pas son temps, se revérifie. Un choix à
    // précision réduite ne vaut que par son gain de temps (kPrecisionTie), que rien ne garantit sous un autre
    // pilote (A45-01) : il ne se reprend pas. Un choix qui ne s'exécute plus (pilote changé, limite
    // dépassée) est discordant.
    if (low_precision(entry.choice)) return std::nullopt;
    const auto same = options_.verify ? agrees_with_direct(graph, node, entry.choice, candidates) : true;
    if (!same || !*same) {
      note_rejected(graph, node, entry.choice, same);
      return std::nullopt;
    }
    ++reverified_;
    entry.driver = profile_.driver_build;
  }
  ++cached_;
  if (low_precision(entry.choice)) reduced_.push_back({.node = node, .variant = entry.choice.variant});
  return entry.choice;
}

std::optional<KernelChoice> Autotuner::from_ranks(const lower::Graph& graph, std::size_t node,
                                                  std::span<const KernelChoice> ranks,
                                                  std::span<const KernelChoice> candidates, bool low) {
  for (const KernelChoice& choice : ranks) {
    if (!low && low_precision(choice)) continue;
    const auto same = options_.verify ? agrees_with_direct(graph, node, choice, candidates) : true;
    if (!same || !*same) {
      note_rejected(graph, node, choice, same);
      continue;
    }
    ++cached_;
    ++reverified_;
    if (low_precision(choice)) reduced_.push_back({.node = node, .variant = choice.variant});
    return choice;
  }
  return std::nullopt;
}

namespace {

// Les canaux d'entrée d'un groupe d'une Conv (0 : pas une Conv), et si elle est 1 × 1.
std::pair<std::uint32_t, bool> conv_input(const lower::Graph& graph, std::size_t node) {
  const lower::Node& n = graph.nodes[node];
  const auto* conv = std::get_if<lower::ConvAttrs>(&n.attrs);
  const lower::Dims& in = graph.tensors[n.inputs[0]].dims;
  const lower::Dims* weights = n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
  const bool pointwise = weights != nullptr && weights->size() == 4 && (*weights)[2] * (*weights)[3] == 1;
  const std::uint32_t channels = conv != nullptr && in.size() == 4 && conv->group > 0
                                     ? static_cast<std::uint32_t>(in[1] / conv->group)
                                     : 0;
  return {channels, pointwise};
}

// Les canaux de sortie d'une Conv avant un DepthToSpace fondu (dernière couche de SPAN et d'ArtCNN), ceux de
// la sortie sinon.
std::uint32_t conv_outputs(const lower::Graph& graph, std::size_t node) {
  const lower::Node& n = graph.nodes[node];
  const lower::Dims& out = graph.tensors[n.outputs[0]].dims;
  const lower::Dims* weights =
      n.op == lower::OpKind::Conv && n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
  if (weights != nullptr && weights->size() == 4)
    return static_cast<std::uint32_t>(std::max<std::int64_t>(0, (*weights)[0]));
  return out.size() == 4 ? static_cast<std::uint32_t>(std::max<std::int64_t>(0, out[1])) : 0U;
}

}  // namespace

std::uint32_t Autotuner::input_channels(const lower::Graph& graph, std::size_t node) {
  // Une 1 × 1 ne compte pas ses canaux : un pixel par invocation y reste devant pour le direct
  // (tune/deduced.cpp).
  const auto [channels, pointwise] = conv_input(graph, node);
  return pointwise ? 0 : channels;
}

std::uint32_t Autotuner::pointwise_channels(const lower::Graph& graph, std::size_t node) {
  const auto [channels, pointwise] = conv_input(graph, node);
  return pointwise ? channels : 0;
}

std::uint32_t Autotuner::conv_stride(const lower::Graph& graph, std::size_t node) {
  const auto* conv = std::get_if<lower::ConvAttrs>(&graph.nodes[node].attrs);
  if (conv == nullptr || conv->strides.empty()) return 1;
  return static_cast<std::uint32_t>(std::max<std::int64_t>(1, std::ranges::max(conv->strides)));
}

KernelChoice Autotuner::default_choice(const lower::Graph& graph, std::size_t node,
                                       std::span<const KernelChoice> candidates) {
  ++defaulted_;
  // Les pixels de sortie de la couche : la règle sans matrices et cN_wino à 64 canaux sur une petite grille
  // (tune/deduced.h).
  const lower::Dims& out = graph.tensors[graph.nodes[node].outputs[0]].dims;
  const std::uint64_t pixels =
      out.size() == 4 ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, out[0] * out[2] * out[3])) : 0;
  const std::uint32_t channels = input_channels(graph, node);
  const KernelChoice& deduced =
      deduced_choice(profile_.target, candidates, pixels, channels, conv_outputs(graph, node),
                     pointwise_channels(graph, node), conv_stride(graph, node));
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  // Ce qu'un essai de l'abaissement prend à sa place d'abord (tune/deduced.h), puis le choix déduit. Sans
  // noyau direct, rien pour le vérifier : le premier, que la porte de bout en bout juge ensuite.
  const Target tried = trial_target();
  const KernelChoice& trial = trial_choice(tried, deduced, candidates, pixels);
  const std::size_t tries = &trial == &deduced ? 1 : 2;
  const std::array<const KernelChoice*, 2> order{&trial, &deduced};
  for (std::size_t i = 0; i < tries; ++i) {
    const KernelChoice* first = order[i];
    if (options_.verify && first->variant != "direct" && direct != candidates.end()) {
      const auto same = agrees_with_direct(graph, node, *first, candidates);
      if (!same || !*same) {
        note_rejected(graph, node, *first, same);
        continue;
      }
    }
    if (low_precision(*first)) reduced_.push_back({.node = node, .variant = first->variant});
    return *first;
  }
  decisions_.push_back(
      std::format("nœud {} ({}) : direct, choix déduit refusé", node, graph.nodes[node].name));
  return *direct;
}

Target lowering_trial_target(Target target, const TunerOptions& options) {
  if (options.strict && options.verify) target.wino_cn = false;
  return target;
}

void Autotuner::note_rejected(const lower::Graph& graph, std::size_t node, const KernelChoice& choice,
                              const std::expected<bool, Refusal>& same) {
  ++rejected_;
  decisions_.push_back(std::format(
      "nœud {} ({}) : {} {} refusé, {}", node, graph.nodes[node].name, choice.variant, tuning_text(choice),
      same ? std::string("sortie discordante du noyau direct") : same.error().detail));
}

}  // namespace kirari::gpu::vk::net
