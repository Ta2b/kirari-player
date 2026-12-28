// What the matrix kernels of GMFlow's transformer read (nets/gmfss/flow_tiles.h), without a device: each
// weight in its place once, and the tokens of a cut moved without a loss.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmflow_windows.h"
#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr std::size_t kModel = onnx::kGmflowModel;
constexpr std::size_t kTileHalves = kMatrixLanes * kLaneHalves;

// A matrix [output][input] whose weights say their output, or their input.
std::vector<float> naming(std::size_t outputs, std::size_t inputs, bool output) {
  std::vector<float> out;
  for (std::size_t o = 0; o < outputs; ++o)
    for (std::size_t i = 0; i < inputs; ++i) out.push_back(static_cast<float>(output ? o : i));
  return out;
}

// Tiles that hold each weight of a matrix once, each made of sixteen inputs by sixteen outputs: the rows and
// the columns of a matrix of use B.
void check_tiles(const gmflow::Halves& outputs, const gmflow::Halves& inputs, std::size_t weights) {
  REQUIRE(outputs.size() == weights);
  REQUIRE(inputs.size() == weights);
  const auto value = [](std::uint16_t h) { return static_cast<int>(kernels::ref::half_to_float(h)); };
  std::set<std::pair<int, int>> seen;
  for (std::size_t tile = 0; tile < weights; tile += kTileHalves) {
    std::vector<int> row(16, -1), column(16, -1);
    for (std::size_t at = 0; at < kTileHalves; ++at) {
      const auto [r, c] = place_in_b(at / kLaneHalves, at % kLaneHalves);
      const int input = value(inputs[tile + at]), output = value(outputs[tile + at]);
      if (row[r] < 0) row[r] = input;
      if (column[c] < 0) column[c] = output;
      REQUIRE(row[r] == input);
      REQUIRE(column[c] == output);
      seen.emplace(output, input);
    }
  }
  CHECK(seen.size() == weights);
}

}  // namespace

TEST_CASE("Matrix lanes: the elements of a subgroup make the matrix once", "[vk_backend][no_device]") {
  std::set<std::pair<std::size_t, std::size_t>> places;
  for (std::size_t lane = 0; lane < kMatrixLanes; ++lane)
    for (std::size_t e = 0; e < kLaneHalves; ++e) {
      const auto [row, column] = place_in_b(lane, e);
      CHECK(row < 16);
      CHECK(column < 16);
      places.emplace(row, column);
    }
  CHECK(places.size() == kMatrixLanes * kLaneHalves);
}

TEST_CASE("GMFlow on matrix units: each weight has one place in the tiles",
          "[vk_backend][gmfss][no_device]") {
  // The projections of the keys and of the values are the identity: the matrices are then those of the
  // queries and of the merge, the first one times log2(e), taken out by the scale.
  std::vector<float> identity(kModel * kModel, 0.F);
  for (std::size_t c = 0; c < kModel; ++c) identity[c * kModel + c] = 1.F;
  const auto attention = [&](bool output) {
    onnx::GmflowAttentionLayer layer;
    layer.merge = naming(kModel, kModel, output);
    layer.qkv = layer.merge;
    for (int i = 0; i < 2; ++i) layer.qkv.insert(layer.qkv.end(), identity.begin(), identity.end());
    gmflow::Halves tiles = gmflow::attention_tiles(layer, 0.6931472F);
    // What the rounding of the scale leaves.
    for (std::uint16_t& h : tiles)
      h = kernels::ref::float_to_half(std::round(kernels::ref::half_to_float(h)));
    return tiles;
  };
  const gmflow::Halves outputs = attention(true), inputs = attention(false);
  constexpr auto kMatrix = static_cast<std::ptrdiff_t>(kModel * kModel);
  for (const std::ptrdiff_t first : {std::ptrdiff_t{0}, kMatrix})
    check_tiles({outputs.begin() + first, outputs.begin() + first + kMatrix},
                {inputs.begin() + first, inputs.begin() + first + kMatrix}, kModel * kModel);

  // The dense network's two matrices share their buffer: the weights of the second one lie past those of the
  // first one in the numbers of its inputs.
  constexpr std::size_t kHidden = gmflow::kTiledHidden;
  const auto dense = [&](bool output) {
    onnx::GmflowMlpLayer layer;
    layer.w1 = naming(kHidden, 2 * kModel, output);
    layer.w2 = naming(kModel, kHidden, output);
    if (!output)
      for (float& v : layer.w2) v += static_cast<float>(2 * kModel);
    return gmflow::mlp_tiles(layer);
  };
  check_tiles(dense(true), dense(false), 3 * kHidden * kModel);
}

TEST_CASE("GMFlow on matrix units: each weight has one place in the blocks by rows",
          "[vk_backend][gmfss][no_device]") {
  constexpr std::size_t kHidden = gmflow::kTiledHidden, kNorm = 2 * kModel;
  const auto dense = [&](bool output) {
    onnx::GmflowMlpLayer layer;
    layer.w1 = naming(kHidden, 2 * kModel, output);
    layer.w2 = naming(kModel, kHidden, output);
    layer.gamma.assign(kModel, 1.F);
    layer.beta.assign(kModel, 2.F);
    return gmflow::mlp_blocks(layer);
  };
  const gmflow::Halves outputs = dense(true), inputs = dense(false);
  REQUIRE(outputs.size() == 3 * kHidden * kModel + kNorm);
  const auto value = [](std::uint16_t h) { return static_cast<std::size_t>(kernels::ref::half_to_float(h)); };
  std::size_t wrong = 0;
  for (std::size_t at = 0; at < 3 * kHidden * kModel; ++at) {
    const std::size_t block = at / 256, row = at % 256 / 16, column = at % 16;
    const std::size_t slice = block / 24, part = block % 24, unit = slice * 16;
    const std::size_t output = part < 16 ? unit + row : (part - 16) * 16 + row;
    const std::size_t input = part < 16 ? part * 16 + column : unit + column;
    if (value(outputs[at]) != output || value(inputs[at]) != input) ++wrong;
  }
  CHECK(wrong == 0);
  CHECK(value(outputs[3 * kHidden * kModel]) == 1);
  CHECK(value(outputs.back()) == 2);
}

TEST_CASE("GMFlow on matrix units: the jobs of an attention and the moves of its tokens",
          "[vk_backend][gmfss][no_device]") {
  // Windows of 17 × 30 tokens, those of 1080p at a quarter, then of an odd width.
  for (const auto& [height, width, splits] : {std::tuple{136, 240, 8}, std::tuple{24, 40, 8}}) {
    const int area = height * width;
    const kernels::gmflow::Cut plain = kernels::gmflow::cut(height, width, splits, false),
                               shifted = kernels::gmflow::cut(height, width, splits, true);
    const auto images = 4;
    for (const kernels::gmflow::Cut* cut : {&plain, &shifted})
      for (const bool cross : {false, true}) {
        // Every tile of queries once, against the tiles of its region, in its image or in the other one.
        const std::vector<std::uint32_t> jobs = gmflow::attention_tile_jobs(*cut, images, 4, cross);
        std::vector<int> met(static_cast<std::size_t>(images * cut->tiles()), 0);
        for (std::size_t job = 0; job < jobs.size(); job += 4) {
          const auto first = static_cast<int>(jobs[job]), count = static_cast<int>(jobs[job + 1]);
          CHECK(count >= 1);
          CHECK(count <= 4);
          const int image = first / cut->tiles(), tile = first % cut->tiles();
          const auto region = std::ranges::find_if(cut->regions, [&](const kernels::gmflow::Region& r) {
            return tile >= r.first && tile + count <= r.first + r.tiles();
          });
          REQUIRE(region != cut->regions.end());
          CHECK(static_cast<int>(jobs[job + 2]) ==
                (cross ? (image + images / 2) % images : image) * cut->tiles() + region->first);
          CHECK(static_cast<int>(jobs[job + 3]) == region->tiles());
          for (int i = 0; i < count; ++i) ++met[static_cast<std::size_t>(first + i)];
        }
        CHECK(std::ranges::all_of(met, [](int n) { return n == 1; }));
      }

    // From the places of a cut to those of the other: each token of each image arrives in its place.
    const std::vector<std::uint32_t> places = gmflow::places_of(shifted);
    REQUIRE(places.size() == static_cast<std::size_t>(area));
    const std::size_t stride = shifted.order.size(), rows = images * plain.order.size() + 32;
    const std::vector<std::uint32_t> moved = gmflow::moves(plain, places, stride, images, rows);
    REQUIRE(moved.size() == rows);
    std::vector<int> arrived(images * stride, -1);
    for (std::size_t row = 0; row < rows; ++row) {
      if (moved[row] == gmflow::kNowhere) continue;
      const std::size_t image = row / plain.order.size();
      REQUIRE(moved[row] / stride == image);
      arrived[moved[row]] = plain.order[row % plain.order.size()];
    }
    for (std::size_t place = 0; place < arrived.size(); ++place)
      REQUIRE(arrived[place] == std::max(shifted.order[place % stride], -1));
  }
}

}  // namespace kirari::gpu::vk::test
