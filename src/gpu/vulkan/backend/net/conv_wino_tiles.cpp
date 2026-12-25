// The winograd_tiles variant (Winograd F(2×2, 3×3) without matrices); the contract is in conv_wino_tiles.h.
#include "gpu/vulkan/backend/net/conv_wino_tiles.h"

#include <algorithm>
#include <format>
#include <string>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {

// --- Candidates ---

std::optional<std::string_view> detail::wino_tiles_base(std::string_view variant) {
  if (variant == kWinogradTiles) return "winograd";
  if (variant == kWinogradTilesPacked) return "winograd_f16p";
  return std::nullopt;
}

void detail::add_wino_tiles_candidates(std::vector<KernelChoice>& out) {
  std::vector<KernelChoice> added;
  for (const KernelChoice& c : out) {
    const bool packed = c.variant == "winograd_f16p";
    if ((c.variant != "winograd" && !packed) || c.tuning.size() != 2 || c.tuning[0] != 1) continue;
    added.push_back({.variant = std::string(packed ? kWinogradTilesPacked : kWinogradTiles),
                     .tuning = {1, c.tuning[1], kWinogradTilesProposed}});
  }
  out.insert(out.end(), added.begin(), added.end());
}

// --- Lowering ---

// WT in net_conv_wino.glsl.
constexpr std::size_t kTilesConstant = 35;

// The winograd dispatch, then WT and WT times fewer tiles per row.
std::expected<void, Refusal> Lowerer::conv_wino_tiles(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const auto base = detail::wino_tiles_base(choice.variant);
  if (!base || choice.tuning.size() != 3 || choice.tuning[2] < 2 ||
      choice.tuning[2] * choice.tuning[0] > detail::kWinogradTilesMax) {
    return std::unexpected(Refusal{
        .code = RefusalCode::InputMismatch,
        .detail = std::format("{} {}: tuning {} out of bounds", lower::name(n.op), n.name, choice.variant)});
  }
  const std::size_t before = program_.dispatches.size();
  if (auto ok = conv(index, {.variant = std::string(*base), .tuning = {choice.tuning[0], choice.tuning[1]}});
      !ok)
    return ok;
  // Constants of net_conv_wino.glsl: 14 HOUT, 15 WOUT, 31 the group size, then WT; far behind, the slope of the
  // input if it has one (emit).
  Dispatch& d = program_.dispatches.back();
  if (program_.dispatches.size() != before + 1 || (d.constants.size() != kTilesConstant &&
                                                   d.constants.size() != detail::kInSlopeConstant + 1)) {
    return std::unexpected(
        Refusal{.code = RefusalCode::InputMismatch,
                .detail = std::format("{} {}: unexpected Winograd constants", lower::name(n.op), n.name)});
  }
  const std::uint32_t tiles = choice.tuning[2];
  const std::uint32_t across = (d.constants[15] + (2 * tiles) - 1) / (2 * tiles);
  d.constants.resize(std::max(d.constants.size(), kTilesConstant + 1), 0U);
  d.constants[kTilesConstant] = tiles;
  const std::uint32_t rows = (d.constants[14] + 1) / 2;
  d.groups[0] = ((across * rows) + d.constants[31] - 1) / d.constants[31];
  return {};
}

}  // namespace kirari::gpu::vk::net
