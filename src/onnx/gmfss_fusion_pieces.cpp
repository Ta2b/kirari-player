#include "onnx/gmfss_fusion_pieces.h"

#include <utility>
#include <vector>

#include "kernels/spec/gmfss.h"

namespace kirari::onnx {

std::string_view piece_name(GmfssFusionPiece piece) {
  switch (piece) {
    case GmfssFusionPiece::Middle:
      return "middle";
    case GmfssFusionPiece::Grid:
      return "grid";
  }
  return "?";
}

std::expected<GmfssFusionTensors, Refusal> gmfss_fusion_tensors(std::span<const std::byte> fusion) {
  auto middle = gmfss_ifnet_tensor(fusion);
  if (!middle) return std::unexpected(std::move(middle.error()));
  auto grid = gmfss_grid_inputs(fusion);
  if (!grid) return std::unexpected(std::move(grid.error()));
  return GmfssFusionTensors{.middle = std::move(*middle), .grid = std::move(*grid)};
}

SplitPiece gmfss_piece(GmfssFusionPiece piece, const GmfssFusionTensors& names, int height, int width) {
  constexpr std::int64_t kImage = kernels::kGmfssImagePlanes;
  const std::int64_t h = height;
  const std::int64_t w = width;
  SplitPiece cut{.name = std::string(piece_name(piece)), .inputs = {}, .outputs = {}};
  if (piece == GmfssFusionPiece::Middle) {
    cut.inputs = {half_tensor("half0", {1, kImage, h, w}), half_tensor("half1", {1, kImage, h, w}),
                  half_tensor("time", {1, 1, 1, 1})};
    cut.outputs = {half_tensor(names.middle, {1, kImage, h, w})};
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
        const auto names = gmfss_fusion_tensors(bytes);
        if (!names) return std::unexpected(names.error());
        return std::vector{gmfss_piece(GmfssFusionPiece::Middle, *names, height, width),
                           gmfss_piece(GmfssFusionPiece::Grid, *names, height, width)};
      });
}

}  // namespace kirari::onnx
