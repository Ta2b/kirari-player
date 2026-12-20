// Lookup in the preset tables (tune/presets.h): the card's table, the neighbour's, the stale tables set
// aside, and the ranks of a signature among the candidates.
#include <algorithm>
#include <charconv>
#include <format>
#include <ranges>

#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/presets.h"

namespace kirari::gpu::vk::net {

std::string tuning_text(const KernelChoice& choice) {
  std::string out;
  for (const std::uint32_t t : choice.tuning) out += std::format("{}{}", out.empty() ? "" : ",", t);
  return out;
}

std::optional<std::vector<std::uint32_t>> tuning_of(std::string_view text) {
  std::vector<std::uint32_t> out;
  if (text.empty()) return out;
  for (const auto part : std::views::split(text, ',')) {
    const std::string_view item(part.begin(), part.end());
    std::uint32_t v = 0;
    const auto [ptr, ec] = std::from_chars(item.data(), item.data() + item.size(), v);
    if (ec != std::errc{} || ptr != item.data() + item.size()) return std::nullopt;
    out.push_back(v);
  }
  return out;
}

std::optional<GpuFamily> neighbour_family(GpuFamily family) {
  switch (family) {
    case GpuFamily::NvidiaAmpere:
    case GpuFamily::NvidiaBlackwell:
      return GpuFamily::NvidiaAda;
    case GpuFamily::AmdRdna3:
    case GpuFamily::AmdRdna4:
      return GpuFamily::AmdBeforeRdna3;
    default:
      return std::nullopt;
  }
}

namespace {

// "10de:2782" of "10de:2782:NVIDIA:…": vendor and device.
std::string_view card_id(std::string_view key) {
  const std::size_t first = key.find(':');
  if (first == std::string_view::npos) return key;
  return key.substr(0, key.find(':', first + 1));
}

}  // namespace

bool records_card(const PresetTable& table, std::string_view card) {
  const std::string_view wanted = card_id(card);
  if (wanted.empty()) return false;
  for (const auto part : std::views::split(table.cards, ' ')) {
    const std::string_view recorded(part.begin(), part.end());
    if (!recorded.empty() && card_id(recorded) == wanted) return true;
  }
  return false;
}

namespace {

// The table of a family for this driver, a table tied to the driver before a table valid for all; the tables
// of another version are reported in `ignored`.
const PresetTable* table_for(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                             std::string_view candidates, std::uint32_t lowering,
                             std::vector<std::string>& ignored) {
  const PresetTable* found = nullptr;
  for (const PresetTable& table : tables) {
    if (table.family != family || (table.driver && *table.driver != driver)) continue;
    if (table.candidates != candidates || table.lowering != lowering) {
      ignored.push_back(std::format("preset table {} ignored: candidates {}, lowering {}; expected {}, {}",
                                    name(family), table.candidates, table.lowering, candidates, lowering));
      continue;
    }
    if (found == nullptr || (table.driver && !found->driver)) found = &table;
  }
  return found;
}

}  // namespace

PresetSelection select_presets(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                               std::string_view card, std::string_view candidates, std::uint32_t lowering) {
  PresetSelection out;
  const PresetTable* family_table = table_for(tables, family, driver, candidates, lowering, out.ignored);
  if (family_table != nullptr && records_card(*family_table, card)) {
    out.own = family_table;
  } else if (family_table != nullptr) {
    out.neighbour = family_table;
  } else if (const auto near = neighbour_family(family)) {
    out.neighbour = table_for(tables, *near, driver, candidates, lowering, out.ignored);
  }
  return out;
}

std::string describe(const PresetSelection& selection, GpuFamily family) {
  const auto one = [](const PresetTable& t) {
    return std::format("{} ({} layers, driver {}, {}, candidates {}, lowering {})", name(t.family),
                       t.entries.size(), t.driver_build.empty() ? "?" : t.driver_build,
                       t.cards.empty() ? "?" : t.cards, t.candidates, t.lowering);
  };
  if (selection.own != nullptr) return "preset table " + one(*selection.own);
  if (selection.neighbour != nullptr)
    return std::format(
        "preset table of another card, {}, not taken without measurement: default choices for {} "
        "(--vk-autotune to measure)",
        one(*selection.neighbour), name(family));
  return std::format(
      "no preset table for {}: default choices, without measurement (--vk-autotune to "
      "measure)",
      name(family));
}

std::vector<KernelChoice> ranked_choices(const PresetTable& table, std::uint64_t signature,
                                         std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out;
  const auto entry = std::ranges::find(table.entries, signature, &PresetEntry::signature);
  if (entry == table.entries.end()) return out;
  for (const PresetChoice& rank : entry->ranked) {
    if (rank.variant.empty()) continue;
    auto tuning = tuning_of(rank.tuning);
    if (!tuning) continue;
    KernelChoice choice{.variant = std::string(rank.variant), .tuning = std::move(*tuning)};
    if (std::ranges::contains(candidates, choice) && !std::ranges::contains(out, choice))
      out.push_back(std::move(choice));
  }
  return out;
}

std::optional<TableGain> table_gain(const PresetTable& table, std::uint64_t signature,
                                    const KernelChoice& chosen, bool (*rounds)(const KernelChoice&)) {
  const auto entry = std::ranges::find(table.entries, signature, &PresetEntry::signature);
  if (entry == table.entries.end()) return std::nullopt;
  std::optional<double> mine;
  std::optional<double> exact;
  for (const PresetChoice& rank : entry->ranked) {
    if (rank.variant.empty()) continue;
    auto tuning = tuning_of(rank.tuning);
    if (!tuning) continue;
    const KernelChoice choice{.variant = std::string(rank.variant), .tuning = std::move(*tuning)};
    if (choice == chosen && !mine) mine = rank.relative;
    if (!rounds(choice) && (!exact || rank.relative < *exact)) exact = rank.relative;
  }
  if (!mine || !exact || *mine <= 0.0) return std::nullopt;
  return TableGain{.chosen = *mine, .exact = *exact};
}

// --- Neighbour's ranks ---

bool matrix_variant(const KernelChoice& choice) {
  return choice.variant.starts_with("coopmat") || cn_wino_choice(choice);
}

bool drops_matrices(std::span<const KernelChoice> ranks, std::span<const KernelChoice> candidates) {
  return std::ranges::any_of(candidates, matrix_variant) && std::ranges::none_of(ranks, matrix_variant);
}

std::vector<KernelChoice> short_list(std::span<const KernelChoice> ranks,
                                     std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out(ranks.begin(), ranks.end());
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  if (direct != candidates.end() && !std::ranges::contains(out, *direct)) out.insert(out.begin(), *direct);
  // The first matrix candidate is the one the default would take (Target::matrix_first): a neighbour recorded
  // without matrices does not remove it from the measurement.
  if (drops_matrices(ranks, candidates)) out.push_back(*std::ranges::find_if(candidates, matrix_variant));
  return out;
}

}  // namespace kirari::gpu::vk::net
