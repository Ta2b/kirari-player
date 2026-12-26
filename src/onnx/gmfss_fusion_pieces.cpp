#include "onnx/gmfss_fusion_pieces.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace kirari::onnx {

std::string_view piece_name(GmfssFusionPiece piece) {
  switch (piece) {
    case GmfssFusionPiece::Block0:
      return "block0";
    case GmfssFusionPiece::Block1:
      return "block1";
    case GmfssFusionPiece::Block2:
      return "block2";
    case GmfssFusionPiece::Block3:
      return "block3";
    case GmfssFusionPiece::Grid:
      return "grid";
  }
  return "?";
}

std::expected<GmfssFusionTensors, Refusal> gmfss_fusion_tensors(std::span<const std::byte> fusion, int height,
                                                                int width) {
  const auto blocks = gmfss_ifnet_pieces(fusion, height, width);
  if (!blocks) return std::unexpected(blocks.error());
  auto grid = gmfss_grid_inputs(fusion);
  if (!grid) return std::unexpected(std::move(grid.error()));
  GmfssFusionTensors names{.blocks = {}, .grid = std::move(*grid)};
  std::ranges::transform(*blocks, names.blocks.begin(), [](const SplitPiece& block) {
    return GmfssFusionTensors::Block{.x = block.inputs[0].name, .y = block.outputs[0].name};
  });
  return names;
}

SplitPiece gmfss_piece(GmfssFusionPiece piece, const GmfssFusionTensors& names, int height, int width) {
  constexpr std::int64_t kImage = kernels::kGmfssImagePlanes;
  const std::int64_t h = height;
  const std::int64_t w = width;
  SplitPiece cut{.name = std::string(piece_name(piece)), .inputs = {}, .outputs = {}};
  if (piece != GmfssFusionPiece::Grid) {
    const int k = static_cast<int>(piece);
    const std::int64_t reduce = kernels::gmfss_ifnet_reduce(k);
    const GmfssFusionTensors::Block& block = names.blocks[static_cast<std::size_t>(k)];
    cut.inputs = {half_tensor(block.x, {1, kernels::gmfss_ifnet_inputs(k), h / reduce, w / reduce})};
    cut.outputs = {
        half_tensor(block.y, {1, kernels::kGmfssIfnetOutputs, h / (2 * reduce), w / (2 * reduce)})};
    return cut;
  }
  cut.inputs = {half_tensor(names.grid[0], {1, 3 * kImage, h, w}),
                half_tensor(names.grid[1], {1, 2 * std::int64_t{kernels::kGmfssFeaturePlanes}, h, w})};
  for (int level = 2; level <= kernels::kGmfssLevels; ++level)
    cut.inputs.push_back(half_tensor(
        names.grid[static_cast<std::size_t>(level)],
        {1, 2 * std::int64_t{kernels::gmfss_warped_channels(level)}, h >> (level - 1), w >> (level - 1)}));
  cut.outputs = {half_tensor("out", {1, kImage, 2 * h, 2 * w})};
  return cut;
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_fusion_pieces(const std::filesystem::path& fusion,
                                                                         int height, int width) {
  return derive_gmfss_cut(
      kGmfssFusionCut, fusion, height, width,
      [&](std::span<const std::byte> bytes) -> std::expected<std::vector<SplitPiece>, Refusal> {
        const auto names = gmfss_fusion_tensors(bytes, height, width);
        if (!names) return std::unexpected(names.error());
        std::vector<SplitPiece> pieces;
        pieces.reserve(kGmfssFusionPieces);
        for (std::size_t i = 0; i < kGmfssFusionPieces; ++i)
          pieces.push_back(gmfss_piece(static_cast<GmfssFusionPiece>(i), *names, height, width));
        return pieces;
      });
}

}  // namespace kirari::onnx
