#include "gpu/vulkan/backend/nets/tfix/head.h"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kFeatures = 32;
constexpr std::size_t kTaps = 3;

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

// --- On packed halves ---

namespace halves {

// A lane per layer, point of the rows of a cell and pair of outputs.
constexpr std::size_t kPoints = 6;
constexpr std::size_t kPairs = kFeatures / 2;
constexpr std::size_t kLayer = kPoints * kPairs;
constexpr std::size_t kLanes = 2 * kLayer;
constexpr std::uint32_t kSharedBytes = 25'408;
// What a lane holds, in pairs of halves: by inputs then by rows of taps, its weights. In the first layer, the
// biases of the layer whose pixels it computes, from this place on.
constexpr std::size_t kHeld = kFeatures * kTaps;
constexpr std::size_t kBias = static_cast<std::size_t>(kernels::kTfixConf) * kTaps;
constexpr std::size_t kPack = 4;  // pairs of channels that a lane carries
// The lanes before carry the first layer's pixels, the others the second's.
constexpr std::size_t kFirstRelay = 32;

// The weight of a point k of F(4, 3) in a tap: the points 0, ±3/4, ±3/2 and infinity, each scaled as the
// kernel's inverse expects it.
double tap_weight(std::size_t k, std::size_t tap) {
  if (k == 0) return tap == 0 ? 1. : 0.;
  if (k == kPoints - 1) return tap == 2 ? 1. : 0.;
  const double x = (k < 3 ? 0.75 : 1.5) * (k % 2 == 1 ? 1. : -1.);
  const double scale = k < 3 ? -0.5 : 0.125;
  return tap == 0 ? scale : (tap == 1 ? scale * x : scale * x * x);
}

// What each lane holds, then the last layer's weights.
std::vector<std::uint16_t> weights_of(const net::ConvConfidence& head) {
  std::vector<std::uint16_t> out;
  out.reserve((kLanes * kHeld * 2) + (kTaps * kTaps * kFeatures));
  out.assign(kLanes * kHeld * 2, 0);
  const auto place = [](std::size_t lane, std::size_t word, std::size_t of_two) {
    return (((lane * kHeld) + word) * 2) + of_two;
  };
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    const net::ConvHead& conv = head[lane / kLayer];
    const std::size_t point = lane % kLayer / kPairs;
    for (std::size_t of_two = 0; of_two < 2; ++of_two) {
      const std::size_t output = (2 * (lane % kPairs)) + of_two;
      for (std::size_t c = 0; c < static_cast<std::size_t>(conv.in_channels); ++c) {
        for (std::size_t row = 0; row < kTaps; ++row) {
          const float* const taps = taps_of(conv, output, c) + (row * kTaps);
          double w = 0.;
          for (std::size_t tap = 0; tap < kTaps; ++tap)
            w += tap_weight(point, tap) * static_cast<double>(taps[tap]);
          out[place(lane, (c * kTaps) + row, of_two)] = half(w);
        }
      }
    }
    if (lane >= kLayer) continue;
    const std::vector<float>& bias = head[lane < kFirstRelay ? 0 : 1].bias;
    for (std::size_t i = 0; i < 2 * kPack; ++i)
      out[place(lane, kBias + (i / 2), i % 2)] =
          half(static_cast<double>(bias[(lane % kPack * 2 * kPack) + i]));
  }
  for (std::size_t tap = 0; tap < kTaps * kTaps; ++tap)
    for (std::size_t c = 0; c < kFeatures; ++c)
      out.push_back(half(static_cast<double>(taps_of(head[2], 0, c)[tap])));
  return out;
}

}  // namespace halves

// --- On cooperative matrices ---

namespace matrices {

constexpr std::uint32_t kSubgroup = 32;
constexpr std::uint32_t kLanes = 4 * kSubgroup;
constexpr std::uint32_t kSharedBytes = 47'872;
constexpr std::size_t kSide = 16;  // of a tile
constexpr std::size_t kPoints = 4;
constexpr std::size_t kSides = kFeatures / kSide;  // tiles of the channels
// The tiles of a subgroup, of the first two layers, then the last layer's and the biases.
constexpr std::size_t kHeld = kPoints * kPoints * kSides;
constexpr std::size_t kLast = 2 * kSides * kHeld;
constexpr std::size_t kBiases = kLast + kSides;
constexpr std::size_t kTiles = kBiases + (2 * kSides);

// The points of F(2, 3) for three taps, the last one with the sign that its product takes in an output.
std::array<double, kPoints> points(double a, double b, double c) {
  return {a, (a + b + c) / 2, (a - b + c) / 2, -c};
}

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
        std::array<std::array<double, kPoints>, kTaps> of_column{};
        for (std::size_t x = 0; x < kTaps; ++x)
          of_column[x] = points(static_cast<double>(taps[x]), static_cast<double>(taps[kTaps + x]),
                                static_cast<double>(taps[(2 * kTaps) + x]));
        for (std::size_t y = 0; y < kPoints; ++y) {
          const std::array<double, kPoints> both = points(of_column[0][y], of_column[1][y], of_column[2][y]);
          for (std::size_t x = 0; x < kPoints; ++x) {
            const std::size_t tile =
                (((l * kSides) + (o / kSide)) * kHeld) + (((y * kPoints) + x) * kSides) + (c / kSide);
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
}  // namespace

std::optional<TfixHeadCut> tfix_head_cut(const net::Target& target, const net::ConvConfidence& head) {
  if (!target.f16_storage || !target.f16_math || !fits(head)) return std::nullopt;
  TfixHeadCut cut;
  // Two groups share the registers of a unit.
  if (target.compute_units != 0) cut.groups = 2 * target.compute_units;
  if (target.matrix_units && target.matrix_first && target.matrix_f16_acc &&
      target.max_shared_memory >= matrices::kSharedBytes &&
      target.max_workgroup_invocations >= matrices::kLanes) {
    cut.matrices = true;
    cut.weights_columns = target.weights_columns;
    cut.form = net::matrix_form(target);
    return cut;
  }
  if (!target.few_registers && target.max_shared_memory >= halves::kSharedBytes &&
      target.max_workgroup_invocations >= halves::kLanes)
    return cut;
  return std::nullopt;
}

std::expected<KernelWeights, Refusal> tfix_head_weights(const net::ConvConfidence& head,
                                                        const TfixHeadCut& cut) {
  if (!fits(head)) return refuse(RefusalCode::ShapeInvalid, "fused TemporalFix: head outside the kernel");
  return KernelWeights{
      .weights = cut.matrices ? matrices::weights_of(head, cut.weights_columns) : halves::weights_of(head),
      .bias = {head[0].alpha, head[2].bias[0]}};
}

Done record_tfix_fused_head(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window, int first,
                            const TakenWeights& weights, const TfixHeadCut& cut) {
  const std::string shader =
      cut.matrices ? net::matrix_shader("tfix_fused_head_matrix", cut.form) : "tfix_fused_head";
  const TfixShape push = tfix_shape(window, first, 2);
  const std::array constants{window.hwc,
                             static_cast<std::uint32_t>(kernels::tfix_head_supports(
                                 window.size.height, window.size.width, window.hwc)),
                             cut.weights_columns ? 1U : 0U};
  const std::array views{window.zone, weights.weights(), weights.bias(), cut.scratch};
  const auto buffers = std::span(views).first(cut.form == net::MatrixForm::Emulated ? 4 : 3);
  const PipelineDesc desc{.shader = shader,
                          .constants = std::span(constants).first(cut.matrices ? 3 : 2),
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .push_bytes = sizeof(push),
                          .spirv = net::spirv::words(shader),
                          .subgroup_size = cut.matrices ? net::matrix_form_subgroup(cut.form) : 0};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, {}, detail::bytes_of(push), {cut.groups, 1, 1});
}

}  // namespace kirari::gpu::vk
