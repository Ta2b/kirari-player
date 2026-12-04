#include "gpu/vulkan/backend/net/conv_wino_tiles.h"

#include <algorithm>
#include <format>
#include <string>

#include "gpu/vulkan/backend/net/lower.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {

// --- Candidats ---

std::optional<std::string_view> detail::wino_tiles_base(std::string_view variant) {
  if (variant == kWinogradTiles) return "winograd";
  if (variant == kWinogradTilesPacked) return "winograd_f16p";
  return std::nullopt;
}

void detail::add_wino_tiles_candidates(std::vector<KernelChoice>& out) {
  std::vector<KernelChoice> added;
  for (const KernelChoice& c : out) {
    const bool packed = c.variant == "winograd_f16p";
    if ((c.variant != "winograd" && !packed) || c.tuning.size() != 2) continue;
    const std::uint32_t quads = c.tuning[0];
    for (const std::uint32_t tiles : {2U, 4U}) {
      if (tiles * quads > kWinogradTilesMax) continue;
      added.push_back({.variant = std::string(packed ? kWinogradTilesPacked : kWinogradTiles),
                       .tuning = {quads, c.tuning[1], tiles}});
    }
  }
  out.insert(out.end(), added.begin(), added.end());
}

// --- Abaissement ---

// Le dispatch de winograd, puis WT en constante 37 et WT fois moins de groupes sur la ligne.
std::expected<void, Refusal> Lowerer::conv_wino_tiles(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const auto base = detail::wino_tiles_base(choice.variant);
  if (!base || choice.tuning.size() != 3 || choice.tuning[2] < 2 ||
      choice.tuning[2] * choice.tuning[0] > detail::kWinogradTilesMax) {
    return std::unexpected(Refusal{.code = RefusalCode::InputMismatch,
                                   .detail = std::format("{} {} : réglage {} hors de ses bornes",
                                                         lower::name(n.op), n.name, choice.variant)});
  }
  const std::size_t before = program_.dispatches.size();
  if (auto ok = conv(index, {.variant = std::string(*base), .tuning = {choice.tuning[0], choice.tuning[1]}});
      !ok)
    return ok;
  // Constantes de net_conv_wino.glsl : 15 WOUT, 31 la taille du groupe, 37 WT (après IN_Q et OUT_Q).
  Dispatch& d = program_.dispatches.back();
  if (program_.dispatches.size() != before + 1 || d.constants.size() != 37) {
    return std::unexpected(Refusal{
        .code = RefusalCode::InputMismatch,
        .detail = std::format("{} {} : constantes de winograd inattendues", lower::name(n.op), n.name)});
  }
  const std::uint32_t tiles = choice.tuning[2];
  const std::uint32_t across = (d.constants[15] + (2 * tiles) - 1) / (2 * tiles);
  d.constants.push_back(tiles);
  d.groups[0] = (across + d.constants[31] - 1) / d.constants[31];
  return {};
}

}  // namespace kirari::gpu::vk::net
