#include "gpu/vulkan/backend/nets/tfix/head.h"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/backend/nets/launch.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kFeatures = 32;
constexpr std::size_t kTaps = 3;
constexpr std::size_t kSide = 16;                  // of a tile of weights
constexpr std::size_t kSides = kFeatures / kSide;  // tiles of the channels

bool fits(const net::ConvConfidence& head) {
  for (std::size_t l = 0; l < head.size(); ++l) {
    const net::ConvHead& conv = head[l];
    const std::size_t in = l == 0 ? static_cast<std::size_t>(kernels::kTfixConf) : kFeatures;
    const std::size_t out = l + 1 == head.size() ? 1 : kFeatures;
    if (conv.in_channels != static_cast<int>(in) || conv.out_channels != static_cast<int>(out) ||
        conv.weights.size() != in * out * kTaps * kTaps || conv.bias.size() != out)
      return false;
  }
  return head[0].alpha == head[1].alpha && head[0].alpha >= 0.0F && head[0].alpha <= 1.0F;
}

// The nine taps of an input for an output, by rows.
const float* taps_of(const net::ConvHead& conv, std::size_t output, std::size_t input) {
  return conv.weights.data() +
         (((output * static_cast<std::size_t>(conv.in_channels)) + input) * kTaps * kTaps);
}

std::uint16_t half(double v) {
  return kernels::ref::float_to_half(static_cast<float>(v));
}

// The points of F(2, 3) for three taps, the last one with the sign that its product takes in an output.
constexpr std::size_t kPoints2 = 4;
std::array<double, kPoints2> points2(double a, double b, double c) {
  return {a, (a + b + c) / 2, (a - b + c) / 2, -c};
}
// The weight of a point k of F(4, 3) in a tap: the points 0, ±3/4, ±3/2 and infinity, each up to the scale
// that the kernel's inverse gives it.
constexpr std::size_t kPoints4 = 6;
double weight4(std::size_t k, std::size_t tap) {
  if (k == 0) return tap == 0 ? 1. : 0.;
  if (k == kPoints4 - 1) return tap == 2 ? 1. : 0.;
  const double x = (k < 3 ? 0.75 : 1.5) * (k % 2 == 1 ? 1. : -1.);
  const double scale = k < 3 ? -0.5 : 0.125;
  return tap == 0 ? scale : (tap == 1 ? scale * x : scale * x * x);
}

// --- On packed halves ---

namespace halves {

// An invocation per point of a cell, F(4, 3) on the rows and F(2, 3) on the columns, and pair of outputs.
constexpr std::size_t kPairs = kFeatures / 2;
constexpr std::size_t kLanes = kPoints2 * kPoints4 * kPairs;
constexpr std::uint32_t kGroups = 1;  // of a compute unit, whose registers one fills
// The cells across a strip; what they share: the points of theirs and of one more, then the sums of the last
// layer.
constexpr std::uint32_t kFewCells = 4;
constexpr std::uint32_t kManyCells = 7;
constexpr std::uint32_t shared_bytes(std::uint32_t cells) {
  return (((2 * cells) + 1) * 3072) + (cells * 384);
}
// What it holds, in pairs of halves: by inputs, its weights of the first two layers, by whole vectors.
constexpr std::size_t kSeen = kernels::kTfixConf;
constexpr std::size_t kHeld = (kSeen + kFeatures + 3) / 4 * 4;
// After them, for each pair of channels, the biases of the first two layers and the last one's taps.
constexpr std::size_t kNumbers = 12;

// What each invocation holds, then the numbers of the pairs.
std::vector<std::uint16_t> weights_of(const net::ConvConfidence& head) {
  std::vector<std::uint16_t> out(((kLanes * kHeld) + (kPairs * kNumbers)) * 2, 0);
  for (std::size_t l = 0; l < 2; ++l) {
    for (std::size_t o = 0; o < kFeatures; ++o) {
      for (std::size_t c = 0; c < static_cast<std::size_t>(head[l].in_channels); ++c) {
        const float* const taps = taps_of(head[l], o, c);
        for (std::size_t x = 0; x < kPoints4; ++x) {
          std::array<double, kTaps> column{};
          for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
            column[tap / kTaps] += weight4(x, tap % kTaps) * static_cast<double>(taps[tap]);
          const std::array<double, kPoints2> both = points2(column[0], column[1], column[2]);
          for (std::size_t y = 0; y < kPoints2; ++y) {
            const std::size_t lane = (((y * kPoints4) + x) * kPairs) + (o / 2);
            out[(((lane * kHeld) + (l * kSeen) + c) * 2) + (o % 2)] = half(both[y]);
          }
        }
      }
    }
  }
  for (std::size_t c = 0; c < kFeatures; ++c) {
    const auto put = [&](std::size_t number, double v) {
      out[(((kLanes * kHeld) + (c / 2 * kNumbers) + number) * 2) + (c % 2)] = half(v);
    };
    for (std::size_t l = 0; l < 2; ++l) put(l, static_cast<double>(head[l].bias[c]));
    for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
      put(2 + tap, static_cast<double>(taps_of(head[2], 0, c)[tap]));
  }
  return out;
}

}  // namespace halves

// --- On cooperative matrices ---

namespace matrices {

constexpr std::uint32_t kSubgroup = 32;
constexpr std::uint32_t kLanes = 4 * kSubgroup;
// Of a compute unit: twice as many as it runs at once, by the shared memory that a group takes.
constexpr std::uint32_t kGroups = 4;
constexpr std::uint32_t kGroupsByColumns = 6;
constexpr std::uint32_t kSharedBytes = 23'680;  // 21'504 by columns
// The tiles of a subgroup, of the first two layers, then the last layer's and the biases.
constexpr std::size_t kHeld = kPoints2 * kPoints2 * kSides;
constexpr std::size_t kLast = 2 * kSides * kHeld;
constexpr std::size_t kBiases = kLast + kSides;
constexpr std::size_t kTiles = kBiases + (2 * kSides);

std::vector<std::uint16_t> weights_of(const net::ConvConfidence& head, bool columns) {
  std::vector<std::uint16_t> out(kTiles * kSide * kSide, 0);
  const auto put = [&](std::size_t tile, std::size_t input, std::size_t output, double w, bool by_column) {
    out[(tile * kSide * kSide) + net::tile_place(input, output, by_column)] = half(w);
  };
  for (std::size_t l = 0; l < 2; ++l) {
    const net::ConvHead& conv = head[l];
    for (std::size_t o = 0; o < kFeatures; ++o) {
      for (std::size_t c = 0; c < static_cast<std::size_t>(conv.in_channels); ++c) {
        const float* const taps = taps_of(conv, o, c);
        std::array<std::array<double, kPoints2>, kTaps> of_column{};
        for (std::size_t x = 0; x < kTaps; ++x)
          of_column[x] = points2(static_cast<double>(taps[x]), static_cast<double>(taps[kTaps + x]),
                                 static_cast<double>(taps[(2 * kTaps) + x]));
        for (std::size_t y = 0; y < kPoints2; ++y) {
          const std::array<double, kPoints2> both =
              points2(of_column[0][y], of_column[1][y], of_column[2][y]);
          for (std::size_t x = 0; x < kPoints2; ++x) {
            const std::size_t tile =
                (((l * kSides) + (o / kSide)) * kHeld) + (((y * kPoints2) + x) * kSides) + (c / kSide);
            put(tile, c % kSide, o % kSide, both[x], columns);
          }
        }
      }
      for (std::size_t row = 0; row < kSide; ++row)
        put(kBiases + (l * kSides) + (o / kSide), row, o % kSide, static_cast<double>(conv.bias[o]), false);
    }
  }
  for (std::size_t c = 0; c < kFeatures; ++c)
    for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
      put(kLast + (c / kSide), c % kSide, (4 * (tap % kTaps)) + (tap / kTaps),
          static_cast<double>(taps_of(head[2], 0, c)[tap]), columns);
  return out;
}

}  // namespace matrices

// --- On cooperative matrices, by teams of subgroups ---

namespace teams {

constexpr std::uint32_t kLanes = 512;
constexpr std::uint32_t kSharedBytes = 49'024;
constexpr std::size_t kSeen = kernels::kTfixSeen;  // inputs of the first layer, then the time
// The tiles of a layer for sixteen outputs; those of the first two layers, then the last one's.
constexpr std::size_t kHeld = kPoints4 * kPoints2 * kSides;
constexpr std::size_t kLast = 2 * kSides * kHeld;
constexpr std::size_t kTiles = kLast + kSides;

// The scale of a point of the rows in the outputs, which the tiles hold here.
double scale4(std::size_t k) {
  constexpr double kFirst = 0.75 * 0.75;
  constexpr double kSecond = 1.5 * 1.5;
  if (k == 0) return 1 / (kFirst * kSecond);
  if (k == kPoints4 - 1) return 1;
  return k < 3 ? 1 / (kFirst * (kSecond - kFirst)) : 4 / (kSecond * (kSecond - kFirst));
}

// The kernel computes a LeakyRelu as x + bend |x|, one operation, which gives 1 + bend times its value: the
// next layer divides its weights by as much.
double bend_of(const net::ConvConfidence& head) {
  const auto slope = static_cast<double>(head[0].alpha);
  return static_cast<double>(kernels::ref::half_to_float(half((1 - slope) / (1 + slope))));
}

// The tiles in the order of the lanes, their outputs numbered for a lane to write four in a row.
std::vector<std::uint16_t> tiles_of(const net::ConvConfidence& head) {
  std::vector<double> tiles(kTiles * kSide * kSide);
  const auto at = [&](std::size_t tile, std::size_t input, std::size_t output) -> double& {
    return tiles[(tile * kSide * kSide) + net::tile_place(input % kSide, output % kSide, false)];
  };
  const double bent = 1 / (1 + bend_of(head));
  for (std::size_t l = 0; l < 2; ++l) {
    for (std::size_t o = 0; o < kFeatures; ++o) {
      for (std::size_t c = 0; c < (l == 0 ? kSeen : kFeatures); ++c) {
        const float* const taps = taps_of(head[l], o, c);
        for (std::size_t y = 0; y < kPoints4; ++y) {
          std::array<double, kTaps> row{};
          for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
            row[tap % kTaps] += weight4(y, tap / kTaps) * scale4(y) * static_cast<double>(taps[tap]);
          const std::array<double, kPoints2> both = points2(row[0], row[1], row[2]);
          for (std::size_t x = 0; x < kPoints2; ++x)
            at((((l * kSides) + (o / kSide)) * kHeld) + (((y * kPoints2) + x) * kSides) + (c / kSide), c, o) =
                both[x] * (l == 0 ? 1. : bent);
        }
      }
    }
  }
  for (std::size_t c = 0; c < kFeatures; ++c)
    for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
      at(kLast + (c / kSide), c, (4 * (tap % kTaps)) + (tap / kTaps)) =
          static_cast<double>(taps_of(head[2], 0, c)[tap]) * bent;
  std::vector<std::uint16_t> out;
  out.reserve(tiles.size());
  for (std::size_t tile = 0; tile < kTiles; ++tile)
    for (std::size_t lane = 0; lane < kMatrixLanes; ++lane)
      for (std::size_t e = 0; e < kLaneHalves; ++e) {
        const MatrixPlace place = place_in_b(lane, e);
        out.push_back(half(at(tile, place.row, channel_in_row(place.column))));
      }
  return out;
}

// What a channel of the first layer adds to its sums: its bias and what the time gives it, by support, for
// the first column of the image, the inner ones and the last: in an inner row, then what the first row of the
// image and the last one have more, whose taps are partly outside.
void add_biases(const net::ConvConfidence& head, std::vector<std::uint16_t>& out) {
  for (const float bias : head[1].bias) out.push_back(half(static_cast<double>(bias)));
  constexpr std::size_t kCases = 3;
  for (const float time : kernels::kTfixTime)
    for (std::size_t side = 0; side < kCases; ++side)
      for (std::size_t kind = 0; kind < kCases; ++kind)
        for (std::size_t o = 0; o < kFeatures; ++o) {
          const float* const taps = taps_of(head[0], o, kSeen);
          double seen = 0;
          for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap) {
            const std::size_t row = tap / kTaps;
            const std::size_t column = tap % kTaps;
            if ((side == 0 && column == 0) || (side == 2 && column == 2)) continue;
            if (kind == 0) seen += static_cast<double>(taps[tap]);
            if ((kind == 1 && row == 0) || (kind == 2 && row == 2)) seen -= static_cast<double>(taps[tap]);
          }
          out.push_back(half((kind == 0 ? static_cast<double>(head[0].bias[o]) : 0.) +
                             (static_cast<double>(time) * seen)));
        }
}

KernelWeights weights_of(const net::ConvConfidence& head) {
  KernelWeights out{.weights = tiles_of(head), .bias = {static_cast<float>(bend_of(head)), head[2].bias[0]}};
  add_biases(head, out.weights);
  return out;
}

}  // namespace teams
}  // namespace

std::optional<TfixHeadCut> tfix_head_cut(const net::Target& target, const net::ConvConfidence& head) {
  if (!target.f16_storage || !target.f16_math || !fits(head)) return std::nullopt;
  constexpr std::uint32_t kUnits = 32;  // of a card that does not say
  const std::uint32_t units = target.compute_units == 0 ? kUnits : target.compute_units;
  const auto holds = [&](std::uint32_t shared_bytes, std::size_t lanes) {
    return target.max_shared_memory >= shared_bytes && target.max_workgroup_invocations >= lanes;
  };
  if (target.matrix_units && target.matrix_first && target.matrix_f16_acc) {
    const net::MatrixForm form = net::matrix_form(target);
    if (target.matrix_lanes && holds(teams::kSharedBytes, teams::kLanes))
      return TfixHeadCut{.kernel = TfixHeadKernel::Teams, .groups = units, .form = form};
    const bool by_columns = target.matrix_columns_held && form == net::MatrixForm::Whole;
    if (holds(matrices::kSharedBytes, matrices::kLanes))
      return TfixHeadCut{.kernel = TfixHeadKernel::Matrices,
                         .weights_columns = target.weights_columns || by_columns,
                         .cells_in_columns = by_columns,
                         .groups = (by_columns ? matrices::kGroupsByColumns : matrices::kGroups) * units,
                         .form = form};
  }
  if (!target.few_registers)
    for (const std::uint32_t cells : {halves::kManyCells, halves::kFewCells})
      if (holds(halves::shared_bytes(cells), halves::kLanes))
        return TfixHeadCut{
            .kernel = TfixHeadKernel::Halves, .groups = halves::kGroups * units, .cells = cells};
  return std::nullopt;
}

std::expected<KernelWeights, Refusal> tfix_head_weights(const net::ConvConfidence& head,
                                                        const TfixHeadCut& cut) {
  if (!fits(head)) return refuse(RefusalCode::ShapeInvalid, "fused TemporalFix: head outside the kernel");
  if (cut.kernel == TfixHeadKernel::Teams) return teams::weights_of(head);
  return KernelWeights{.weights = cut.kernel == TfixHeadKernel::Matrices
                                      ? matrices::weights_of(head, cut.weights_columns)
                                      : halves::weights_of(head),
                       .bias = {head[0].alpha, head[2].bias[0]}};
}

Done record_tfix_fused_head(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window, int first,
                            const TakenWeights& weights, const TfixHeadCut& cut) {
  const bool on_matrices = cut.kernel != TfixHeadKernel::Halves;
  const std::string shader =
      !on_matrices ? "tfix_fused_head"
                   : net::matrix_shader(cut.kernel == TfixHeadKernel::Teams ? "tfix_fused_head_teams"
                                        : cut.cells_in_columns              ? "tfix_fused_head_columns"
                                                                            : "tfix_fused_head_matrix",
                                        cut.form);
  const TfixShape push = tfix_shape(window, first, 2);
  const std::array constants{window.hwc,
                             static_cast<std::uint32_t>(kernels::tfix_head_supports(
                                 window.size.height, window.size.width, window.hwc)),
                             on_matrices ? std::uint32_t{cut.weights_columns} : cut.cells};
  const std::array views{window.zone, weights.weights(), weights.bias(), cut.scratch};
  const auto buffers = std::span(views).first(cut.form == net::MatrixForm::Emulated ? 4 : 3);
  return record_launch(pipelines, recorder,
                       {.shader = shader,
                        .constants = std::span(constants).first(cut.kernel == TfixHeadKernel::Teams ? 2 : 3),
                        .buffers = buffers,
                        .images = {},
                        .push = detail::bytes_of(push),
                        .groups = {cut.groups, 1, 1},
                        .subgroup_size = on_matrices ? net::matrix_form_subgroup(cut.form) : 0});
}

}  // namespace kirari::gpu::vk
