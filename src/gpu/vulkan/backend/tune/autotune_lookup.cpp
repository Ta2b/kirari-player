// What the autotuner finds without timing anything (tune/autotune.h): its text cache, the ranks of a preset
// table and the default candidate, each checked against the direct kernel before being reused.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <fstream>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "lower/graph.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// --- Text cache ---

namespace {

// The columns of a line, separated by tabs.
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
    if (cells.size() < 3) continue;  // damaged line: ignored, it will be measured again
    auto tuning = tuning_of(cells[2]);
    if (!tuning) continue;
    // Fourth column, the driver version; missing from older caches: checked again. Fifth and sixth, the
    // lowering and the ranks of a measured layer; missing from an older cache.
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
  // Choices decided during or after a device loss (refused measurements) are not kept.
  if (context_.lost()) return {};
  // Through write_file: a work name specific to this writer, then rename. The measurements that another
  // process (the player, an export) wrote since the read are kept: ours take precedence, theirs are added.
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

// --- Choices reused without measurement ---

std::optional<KernelChoice> Autotuner::from_cache(const lower::Graph& graph, std::size_t node,
                                                  const std::string& key,
                                                  std::span<const KernelChoice> candidates) {
  const auto found = cache_.find(key);
  if (found == cache_.end() || !std::ranges::contains(candidates, found->second.choice)) return std::nullopt;
  Remembered& entry = found->second;
  if (entry.driver != profile_.driver_build) {
    // Decided under another driver version: its output, not its time, is checked again. A reduced precision
    // choice is only worth its time gain (kPrecisionTie), which nothing guarantees under another driver: it
    // is not reused. A choice that no longer runs (driver changed, limit exceeded) mismatches.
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
  if (announced_precision(entry.choice)) reduced_.push_back({.node = node, .variant = entry.choice.variant});
  return entry.choice;
}

std::optional<KernelChoice> Autotuner::from_ranks(const lower::Graph& graph, std::size_t node,
                                                  std::span<const KernelChoice> ranks,
                                                  std::span<const KernelChoice> candidates,
                                                  const PresetTable& table, std::uint64_t signature) {
  for (const KernelChoice& choice : ranks) {
    const auto same = options_.verify ? agrees_with_direct(graph, node, choice, candidates) : true;
    if (!same || !*same) {
      note_rejected(graph, node, choice, same);
      continue;
    }
    ++cached_;
    ++reverified_;
    if (announced_precision(choice)) {
      ReducedChoice reduced{.node = node, .variant = choice.variant};
      // The table's relative times: the gain the reference card measured, said as such (gain_from_table).
      if (const auto gain = table_gain(table, signature, choice, announced_precision)) {
        reduced.chosen_us = gain->chosen;
        reduced.full_precision_us = gain->exact;
        reduced.from_table = true;
      }
      reduced_.push_back(std::move(reduced));
    }
    return choice;
  }
  return std::nullopt;
}

namespace {

// The input channels of a group of a Conv (0: not a Conv), and whether it is 1 × 1.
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

// The output channels of a Conv before a fused DepthToSpace (last layer of SPAN and ArtCNN), those of the
// output otherwise.
std::uint32_t conv_outputs(const lower::Graph& graph, std::size_t node) {
  const lower::Node& n = graph.nodes[node];
  const lower::Dims& out = graph.tensors[n.outputs[0]].dims;
  const lower::Dims* weights =
      n.op == lower::OpKind::Conv && n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
  if (weights != nullptr && weights->size() == 4)
    return static_cast<std::uint32_t>(std::max<std::int64_t>(0, (*weights)[0]));
  return out.size() == 4 ? static_cast<std::uint32_t>(std::max<std::int64_t>(0, out[1])) : 0U;
}

// The output pixels that a pixel of a Conv fills: the block of its fused DepthToSpace (1 without one).
std::uint32_t conv_spread(const lower::Graph& graph, std::size_t node) {
  const auto* conv = std::get_if<lower::ConvAttrs>(&graph.nodes[node].attrs);
  const std::int64_t block = conv != nullptr ? std::max<std::int64_t>(1, conv->epilogue.space) : 1;
  return static_cast<std::uint32_t>(block * block);
}

}  // namespace

std::uint32_t Autotuner::input_channels(const lower::Graph& graph, std::size_t node) {
  // A 1 × 1 does not count its channels: one pixel per invocation stays first there for the direct kernel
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

std::uint64_t Autotuner::conv_products(const lower::Graph& graph, std::size_t node) {
  const lower::Node& n = graph.nodes[node];
  const lower::Tensor* w = n.op == lower::OpKind::Conv ? constant_input(graph, n, lower::kConvW) : nullptr;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  if (w == nullptr || attrs == nullptr) return 0;
  const lower::Dims& out = graph.tensors[n.outputs[0]].dims;
  if (out.size() != 4) return 0;
  const lower::Dims result = lower::conv_result_dims(out, attrs->epilogue);
  return static_cast<std::uint64_t>(std::max<std::int64_t>(0, result[0] * result[2] * result[3])) *
         lower::element_count(w->dims);
}

std::uint64_t Autotuner::output_pixels(const lower::Graph& graph, std::size_t node) {
  const lower::Dims& out = graph.tensors[graph.nodes[node].outputs[0]].dims;
  return out.size() == 4 ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, out[0] * out[2] * out[3]))
                         : 0;
}

// The rule is the same on a card that no table records, float16 sums included: on the reference card, float
// sums double SPAN (Autotuner::choose). The layer check, the gate and the notice judge them here too.
std::vector<KernelChoice> Autotuner::default_order(const lower::Graph& graph, std::size_t node,
                                                   std::span<const KernelChoice> candidates) const {
  // The rule without matrices and cN_wino at 64 channels depend on the grid (tune/deduced.h).
  const std::uint64_t pixels = output_pixels(graph, node);
  const KernelChoice& deduced = deduced_choice(
      profile_.target, candidates, pixels, input_channels(graph, node), conv_outputs(graph, node),
      pointwise_channels(graph, node), conv_stride(graph, node), conv_spread(graph, node));
  const Target target = recipe_target();
  const KernelChoice& recipe = recipe_choice(target, deduced, candidates, pixels);
  if (&recipe == &deduced) return {deduced};
  return {recipe, deduced};
}

KernelChoice Autotuner::default_choice(const lower::Graph& graph, std::size_t node,
                                       std::span<const KernelChoice> candidates) {
  ++defaulted_;
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  // Without a direct kernel, nothing to check it: the first, which the end-to-end gate then judges.
  for (const KernelChoice& first : default_order(graph, node, candidates)) {
    if (options_.verify && first.variant != "direct" && direct != candidates.end()) {
      const auto same = agrees_with_direct(graph, node, first, candidates);
      if (!same || !*same) {
        note_rejected(graph, node, first, same);
        continue;
      }
    }
    if (announced_precision(first)) reduced_.push_back({.node = node, .variant = first.variant});
    return first;
  }
  decisions_.push_back(
      std::format("node {} ({}): direct, deduced choice refused", node, graph.nodes[node].name));
  return *direct;
}

Target lowering_recipe_target(Target target, const TunerOptions& options) {
  if (options.strict && options.verify) target.wino_cn = false;
  return target;
}

void Autotuner::note_rejected(const lower::Graph& graph, std::size_t node, const KernelChoice& choice,
                              const std::expected<bool, Refusal>& same) {
  ++rejected_;
  if (!same && same.error().code == RefusalCode::GpuMemoryExhausted) short_of_memory_ = true;
  decisions_.push_back(std::format(
      "node {} ({}): {} {} refused, {}", node, graph.nodes[node].name, choice.variant, tuning_text(choice),
      same ? std::string("mismatching output from the direct kernel") : same.error().detail));
}

}  // namespace kirari::gpu::vk::net
