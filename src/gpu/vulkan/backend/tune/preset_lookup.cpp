// Recherche dans les tables pré-réglées (tune/presets.h) : la table de la famille, celle de la voisine, les
// tables périmées écartées, et les rangs d'une signature parmi les candidats.
#include <algorithm>
#include <charconv>
#include <format>
#include <ranges>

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

// La table d'une famille pour ce pilote, une table liée au pilote avant une table valable pour tous ; les
// tables d'une autre version sont dites dans `ignored`.
const PresetTable* table_for(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                             std::string_view candidates, std::uint32_t lowering,
                             std::vector<std::string>& ignored) {
  const PresetTable* found = nullptr;
  for (const PresetTable& table : tables) {
    if (table.family != family || (table.driver && *table.driver != driver)) continue;
    if (table.candidates != candidates || table.lowering != lowering) {
      ignored.push_back(
          std::format("table pré-réglée {} ignorée : candidats {}, abaissement {} ; attendus {}, {}",
                      name(family), table.candidates, table.lowering, candidates, lowering));
      continue;
    }
    if (found == nullptr || (table.driver && !found->driver)) found = &table;
  }
  return found;
}

}  // namespace

PresetSelection select_presets(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                               std::string_view candidates, std::uint32_t lowering) {
  PresetSelection out;
  out.own = table_for(tables, family, driver, candidates, lowering, out.ignored);
  if (const auto near = neighbour_family(family))
    out.neighbour = table_for(tables, *near, driver, candidates, lowering, out.ignored);
  return out;
}

std::string describe(const PresetSelection& selection, GpuFamily family) {
  const auto one = [](const PresetTable& t) {
    return std::format("{} ({} couches, pilote {}, {}, candidats {}, abaissement {})", name(t.family),
                       t.entries.size(), t.driver_build.empty() ? "?" : t.driver_build,
                       t.cards.empty() ? "?" : t.cards, t.candidates, t.lowering);
  };
  if (selection.own != nullptr) return "table pré-réglée " + one(*selection.own);
  if (selection.neighbour != nullptr) return "table pré-réglée de la voisine " + one(*selection.neighbour);
  return std::format(
      "aucune table pré-réglée pour {} : choix par défaut, sans mesure (--vk-autotune pour "
      "mesurer)",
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

// --- Rangs de la voisine ---

bool matrix_variant(const KernelChoice& choice) {
  return choice.variant.starts_with("coopmat") ||
         (choice.variant.starts_with('c') && choice.variant.ends_with("_wino"));
}

bool drops_matrices(std::span<const KernelChoice> ranks, std::span<const KernelChoice> candidates) {
  return std::ranges::any_of(candidates, matrix_variant) && std::ranges::none_of(ranks, matrix_variant);
}

std::vector<KernelChoice> short_list(std::span<const KernelChoice> ranks,
                                     std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out(ranks.begin(), ranks.end());
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  if (direct != candidates.end() && !std::ranges::contains(out, *direct)) out.insert(out.begin(), *direct);
  // Le premier candidat matriciel est celui que le défaut prendrait (Target::matrix_first) : une voisine
  // relevée sans matrices ne le retire pas de la mesure.
  if (drops_matrices(ranks, candidates)) out.push_back(*std::ranges::find_if(candidates, matrix_variant));
  return out;
}

}  // namespace kirari::gpu::vk::net
