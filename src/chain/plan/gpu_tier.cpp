// A card's tier; the contract is in gpu_tier.h, the table in data/gpu_tiers.toml.
#include "chain/plan/gpu_tier.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <format>
#include <utility>

#include "core/log.h"
#include "core/text.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

namespace kirari::app::play {
namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

std::unexpected<Refusal> refuse(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, std::move(detail)});
}

// Lowercase, without "(tm)" or "(r)": "Intel(R) Arc(tm) A770" becomes "intel arc a770".
std::string normalized(std::string_view name) {
  std::string out = core::ascii_lower(name);
  for (const std::string_view mark : {"(tm)", "(r)"}) {
    for (std::size_t at = out.find(mark); at != std::string::npos; at = out.find(mark))
      out.erase(at, mark.size());
  }
  return out;
}

std::optional<GpuVendor> vendor_of(std::string_view key) {
  if (key == "nvidia") return GpuVendor::Nvidia;
  if (key == "amd") return GpuVendor::Amd;
  if (key == "intel") return GpuVendor::Intel;
  if (key == "apple") return GpuVendor::Apple;
  return std::nullopt;
}

}  // namespace

std::expected<TierTable, Refusal> parse_tier_table(std::string_view text) {
  toml::parse_result parsed = toml::parse(text);
  if (!parsed)
    return refuse(std::string("gpu_tiers.toml malformed: ") + std::string(parsed.error().description()));
  const toml::array* rules = parsed.table()["rules"].as_array();
  if (rules == nullptr) return refuse("gpu_tiers.toml: `rules` missing");
  TierTable table;
  for (const toml::node& node : *rules) {
    const toml::table* row = node.as_table();
    if (row == nullptr) return refuse("gpu_tiers.toml: a rule is not a table");
    const auto vendor =
        vendor_of(row->get("vendor") != nullptr ? row->get("vendor")->value_or(std::string_view())
                                                : std::string_view());
    if (!vendor) return refuse("gpu_tiers.toml: unknown vendor (nvidia, amd, intel, apple)");
    const std::int64_t tier = row->get("tier") != nullptr ? row->get("tier")->value_or(std::int64_t{-1}) : -1;
    if (tier < 0 || tier >= kTierCount) return refuse("gpu_tiers.toml: tier outside 0 to 4");
    const toml::array* contains = row->get_as<toml::array>("contains");
    if (contains == nullptr || contains->empty()) return refuse("gpu_tiers.toml: `contains` missing");
    TierRule rule{.vendor = *vendor, .tier = static_cast<Tier>(tier)};
    for (const toml::node& part : *contains) {
      const auto text_part = part.value<std::string>();
      if (!text_part || text_part->empty())
        return refuse("gpu_tiers.toml: `contains` only accepts non-empty text");
      rule.contains.push_back(normalized(*text_part));
    }
    // A flag of another type ("true" in quotes) is refused, not read as false: a GTX row would move a tier
    // under Vulkan without a sign.
    for (const auto& [key, into] :
         {std::pair{"integrated", &rule.integrated}, std::pair{"vulkan", &rule.vulkan}}) {
      const toml::node* flag = row->get(key);
      if (flag == nullptr) continue;
      const toml::value<bool>* value = flag->as_boolean();
      if (value == nullptr) return refuse(std::format("gpu_tiers.toml: `{}` is true or false", key));
      *into = value->get();
    }
    table.rules.push_back(std::move(rule));
  }
  return table;
}

const TierTable& builtin_tier_table() {
  static const TierTable table = [] {
    auto parsed = parse_tier_table(kGpuTiersToml);
    if (parsed) return *std::move(parsed);
    // Every card then falls back on the estimate by vendor, VRAM and matrix units: said once in the log.
    log_channel("app")->error("embedded {}; tiers estimated without the table", parsed.error().detail);
    return TierTable{};
  }();
  return table;
}

TierEstimate estimate_tier(const TierTable& table, const GpuFacts& gpu) {
  const std::string name = normalized(gpu.name);
  for (const TierRule& rule : table.rules) {
    if (rule.vendor != gpu.vendor) continue;
    const bool all =
        std::ranges::all_of(rule.contains, [&](const std::string& part) { return name.contains(part); });
    if (all)
      return {.tier = rule.tier,
              .matched = true,
              .integrated = rule.integrated,
              .cuda_ranked = rule.vendor == GpuVendor::Nvidia && !rule.vulkan};
  }
  // Unknown: what the card can do. Matrix units run neural networks; without them, the VRAM tells the card's
  // class. An iGPU is told by the device type first: Mesa announces the shared system memory as its VRAM, and
  // names recent Intel iGPUs generically ("Intel(R) Graphics (RPL-S)"), so neither the size nor a rule
  // recognizes it. An unread heap (0) tells nothing: a discrete card stays one.
  const bool integrated = gpu.vendor == GpuVendor::Apple || gpu.integrated ||
                          (gpu.vendor != GpuVendor::Nvidia && gpu.vram_bytes != 0 && gpu.vram_bytes <= kGiB);
  const bool matrices = matrix_units(gpu);
  if (gpu.vram_bytes != 0 && gpu.vram_bytes < 2 * kGiB)
    return {.tier = Tier::Economy, .integrated = integrated};
  if (integrated && !matrices) return {.tier = Tier::Economy, .integrated = true};
  if (matrices && !integrated)
    return {.tier = gpu.vram_bytes >= 12 * kGiB ? Tier::Quality : Tier::Normal,
            .integrated = false,
            .cuda_ranked = gpu.vendor == GpuVendor::Nvidia};
  return {.tier = Tier::Fast, .integrated = integrated};
}

// Under Vulkan (kernel verdict refused, driver too old for the CUDA module, NVK) the same SPAN b8f64 at 1080p
// is 1.86 times slower on the RTX 4070 Ti (docs/engines.md): about the gap between two tiers (0.4, 0.7, 1.2
// times the reference). Fast is the floor: below it, Economy turns off both upscaling and interpolation,
// which a GTX 1080 Ti keeps under Vulkan without matrix units. Deduced from the times of the RTX 4070 Ti, not
// measured: `kirari calibrate` under Vulkan on an RTX 3060 or 4060 tells whether Fast holds there.
bool lowered_under_vulkan(const TierEstimate& estimate) {
  return estimate.cuda_ranked && estimate.tier > Tier::Fast;
}

Tier estimate_for_engine(const TierTable& table, const GpuFacts& gpu, bool on_cuda) {
  const TierEstimate estimated = estimate_tier(table, gpu);
  if (on_cuda || !lowered_under_vulkan(estimated)) return estimated.tier;
  return static_cast<Tier>(static_cast<int>(estimated.tier) - 1);
}

std::string preferred_card(std::span<const GpuFacts> cards) {
  if (cards.size() < 2) return {};
  const auto strongest = [&](auto accepted) {
    const GpuFacts* best = nullptr;
    for (const GpuFacts& card : cards)
      if (!card.integrated && accepted(card) &&
          (best == nullptr || estimate_tier(card).tier > estimate_tier(*best).tier))
        best = &card;
    return best;
  };
  const GpuFacts* rtx = strongest(
      [](const GpuFacts& card) { return card.vendor == GpuVendor::Nvidia && card.name.contains("RTX"); });
  if (rtx == nullptr) return {};
  const GpuFacts* named = strongest([](const GpuFacts& card) { return estimate_tier(card).matched; });
  return named != nullptr && estimate_tier(*named).tier > estimate_tier(*rtx).tier ? named->name : rtx->name;
}

}  // namespace kirari::app::play
