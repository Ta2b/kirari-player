#include "gpu/vulkan/backend/nets/tfix/entry.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kTfixSupports;

std::size_t image_of(int block, int support) {
  return static_cast<std::size_t>(((block - 1) * kTfixSupports) + support) * TfixFound::kImages;
}

// The groups of one of `launches` launches side by side on `units` units, for `steps` steps to share, each
// group making one more than its own: as many as the units run at once, or several times that, the rest of a
// division weighing less then.
std::uint32_t groups_beside(std::uint32_t units, std::uint32_t launches, std::uint32_t steps) {
  std::uint32_t best = 1, least = ~0U;
  for (std::uint32_t turns = 1; turns <= 3; ++turns) {
    const std::uint32_t groups = std::max(1U, turns * units / launches);
    const std::uint32_t taken = turns * (((steps + groups - 1) / groups) + 1);
    if (taken < least) std::tie(best, least) = std::pair{groups, taken};
  }
  return best;
}

// --- On packed halves ---

namespace halves {

constexpr std::size_t kTaps = 3;
constexpr std::size_t kInputs = kernels::kTfixX;
// The weights of a lane, in pairs of halves: two sets by columns of taps then by inputs, and its biases.
constexpr std::size_t kSet = kTaps * kInputs;
constexpr std::size_t kHeld = (2 * kSet) + 4;

struct Shape {
  int pairs = 0;   // of outputs
  int teams = 0;   // of lanes, that share the columns of a strip
  int across = 0;  // columns that a team makes
  int lanes = 0;   // of a group
  int useful() const { return teams * across; }
};

// For the width of the output. The strips of the least columns together, wider rather than more numerous. The
// points of the input of a step must not exceed the lanes: hence four columns at most.
Shape shape_of(int channels, int width) {
  const int pairs = channels / 2;
  Shape shape{.pairs = pairs, .teams = pairs == 16 ? 10 : 14};
  shape.lanes = shape.teams * pairs * 3 / 2;
  int least = 0;
  for (const int across : {4, 3, 2}) {
    const int taken = kernels::tfix_ceil_div(width, shape.teams * across) * across;
    if (shape.across == 0 || taken < least) {
      shape.across = across;
      least = taken;
    }
  }
  return shape;
}

// Of a group of the widest strips: what a step reads of the input, twice, then what the lanes of the middle
// row of taps give to the others, twice.
std::uint32_t shared_bytes(const Shape& shape) {
  const int points = (2 * shape.teams * 4) + 1;
  return static_cast<std::uint32_t>((4 * ((3 * points) + shape.teams + 1) * 16) + (4 * points * 4) +
                                    (2 * shape.teams * 4 * shape.pairs * 4));
}

// The lanes of a team: one per pair of outputs for the last row of taps then the first one, then one for two
// pairs for the middle one.
std::expected<KernelWeights, Refusal> weights_of(const net::ConvHead& conv) {
  const auto outputs = static_cast<std::size_t>(conv.out_channels);
  if (conv.in_channels != kernels::kTfixX || (outputs != 24 && outputs != 32) ||
      conv.weights.size() != outputs * kInputs * kTaps * kTaps || conv.bias.size() != outputs)
    return refuse(RefusalCode::ShapeInvalid, "fused TemporalFix: first Conv outside the kernel");
  const std::size_t pairs = outputs / 2;
  KernelWeights out;
  out.weights.assign(pairs * 3 / 2 * kHeld * 2, 0);
  const auto put = [&](std::size_t lane, std::size_t word, std::size_t of_two, float v) {
    out.weights[(((lane * kHeld) + word) * 2) + of_two] = kernels::ref::float_to_half(v);
  };
  for (std::size_t lane = 0; lane < pairs * 3 / 2; ++lane) {
    const bool middle = lane >= pairs;
    for (std::size_t of_two = 0; of_two < 2; ++of_two) {
      for (std::size_t set = 0; set < 2; ++set) {
        const std::size_t pair = middle ? (2 * (lane - pairs)) + set : lane;
        const std::size_t row = middle ? 1 : 2 - (2 * set);
        for (std::size_t i = 0; i < kInputs; ++i) {
          const float* const taps =
              conv.weights.data() + (((((2 * pair) + of_two) * kInputs) + i) * kTaps * kTaps) + (row * kTaps);
          for (std::size_t tap = 0; tap < kTaps; ++tap)
            put(lane, (((set * kTaps) + tap) * kInputs) + i, of_two, taps[tap]);
        }
      }
      if (!middle) put(lane, 2 * kSet, of_two, conv.bias[(2 * lane) + of_two]);
    }
  }
  out.bias = {conv.alpha};
  return out;
}

}  // namespace halves

// --- On cooperative matrices ---

namespace matrices {

// The place of each channel of X_b in the kernel (glsl/tfix_fused_entry.glsl), whose sixteen first channels
// come from the frames, the others from the block before.
constexpr std::array<std::size_t, kernels::kTfixX> kPlaces{
    0,  1,  2,  3,  4,  5,           // the colours of the middle frame and of the support
    6,  7,  8,  9,  10, 11, 12, 13,  // their features
    26, 27,                          // the time, the mask
    16, 17, 18, 19, 20, 21, 22, 23,  // the attributes
    24, 25,                          // the flow
};

}  // namespace matrices

const TfixFrame& frame_of(const TfixWindow& window, int support) {
  return window
      .frames[static_cast<std::size_t>(kernels::kTfixSupportFrame[static_cast<std::size_t>(support)])];
}

}  // namespace

std::expected<TfixFound, Refusal> TfixFound::create(VkContext& context, MemoryAllocator& memory, int height,
                                                    int width) {
  std::vector<ImageSpec> specs;
  for (int block = 1; block < kernels::kTfixLevels; ++block) {
    const kernels::TfixDims dims = kernels::tfix_level(block - 1, height, width);
    specs.insert(specs.end(), image_of(2, 0),
                 ImageSpec{.width = static_cast<std::uint32_t>(dims.width),
                           .height = static_cast<std::uint32_t>(dims.height),
                           .sampled = VK_FORMAT_R16G16B16A16_SFLOAT,
                           .stored = VK_FORMAT_R16G16B16A16_SFLOAT});
  }
  auto images = ImageSet::create(context, memory, specs);
  if (!images) return std::unexpected(std::move(images.error()));
  return TfixFound(std::move(*images));
}

TfixFound::Views TfixFound::stored(int block, int support) const {
  Views views{};
  for (std::size_t i = 0; i < kImages; ++i) views[i] = images_.views(image_of(block, support) + i).stored;
  return views;
}

TfixFound::Views TfixFound::sampled(int block, int support) const {
  Views views{};
  for (std::size_t i = 0; i < kImages; ++i) views[i] = images_.views(image_of(block, support) + i).sampled;
  return views;
}

std::optional<TfixEntryCut> tfix_entry_cut(const net::Target& target, int block, const net::ConvHead& conv) {
  const int channels = kernels::tfix_block_entry(block, 16, 16).channels;
  if (conv.in_channels != kernels::kTfixX || conv.out_channels != channels || conv.alpha < 0.0F ||
      conv.alpha > 1.0F || !target.f16_storage || !target.f16_math)
    return std::nullopt;
  const auto fits = [&target](std::uint32_t shared, std::uint32_t lanes) {
    return target.max_shared_memory >= shared && target.max_workgroup_invocations >= lanes;
  };
  TfixEntryCut cut;
  if (target.compute_units != 0) cut.groups = target.compute_units;
  cut.tiles = entry_cut(target, conv.in_channels, channels);
  cut.matrices = target.matrix_units && target.matrix_first && target.matrix_f16_acc &&
                 fits(entry_shared_bytes(cut.tiles, conv.in_channels), cut.tiles.lanes());
  if (cut.matrices) {
    cut.groups = cut.tiles.groups;
    return cut;
  }
  const halves::Shape shape = halves::shape_of(channels, 1);
  if (target.few_registers || !fits(halves::shared_bytes(shape), static_cast<std::uint32_t>(shape.lanes)))
    return std::nullopt;
  return cut;
}

std::expected<KernelWeights, Refusal> tfix_entry_weights(const net::ConvHead& conv, const TfixEntryCut& cut) {
  return cut.matrices ? entry_weights(conv, matrices::kPlaces, cut.tiles.weights_columns)
                      : halves::weights_of(conv);
}

Done record_tfix_fused_found(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             int block) {
  if (window.found == nullptr) return refuse(RefusalCode::InputMismatch, "fused TemporalFix: no images");
  const kernels::TfixDims to = kernels::tfix_level(block - 1, window.size.height, window.size.width);
  const std::array constants{window.hwc};
  for (int k = 0; k < kTfixSupports; ++k) {
    const TfixShape push = tfix_shape(window, k, block);
    const TfixFound::Views stored = window.found->stored(block, k);
    // Block 0 was given no flow: any image holds its place.
    const std::array given{window.found->sampled(1, k).front()};
    if (auto ok = detail::run_textured(
            pipelines, recorder, "tfix_fused_found", Precision::F32, constants, std::array{window.zone},
            {.key = window.frames.front().key, .stored = stored, .sampled = given, .zeros_outside = true},
            detail::bytes_of(push),
            {detail::groups_for(static_cast<std::uint32_t>(to.width)),
             detail::groups_for(static_cast<std::uint32_t>(to.height)), 1},
            k == 0 ? DispatchOrder::AfterPrevious : DispatchOrder::BesidePrevious);
        !ok)
      return ok;
  }
  return {};
}

Done record_tfix_fused_entry(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             int block, const TakenWeights& weights, const TfixEntryCut& cut) {
  if (window.found == nullptr) return refuse(RefusalCode::InputMismatch, "fused TemporalFix: no images");
  const kernels::TfixDims to = kernels::tfix_block_entry(block, window.size.height, window.size.width);
  const auto u32 = [](int v) { return static_cast<std::uint32_t>(v); };
  const EntryCut& tiles = cut.tiles;
  const halves::Shape shape = halves::shape_of(to.channels, to.width);
  const std::string shader =
      cut.matrices ? net::matrix_shader("tfix_fused_entry_matrix", tiles.form) : "tfix_fused_entry";
  std::array constants{window.hwc,        u32(shape.pairs), u32(shape.teams),
                       u32(shape.across), u32(shape.lanes), 0U};
  int steps = kernels::tfix_ceil_div(to.width, shape.useful()) * to.height;
  if (cut.matrices) {
    constants = {window.hwc,   tiles.lanes(),
                 0U,           u32(kernels::tfix_in_ld(to.channels, true)),
                 tiles.shares, tiles.weights_columns ? 1U : 0U};
    // A row of zeros above each strip.
    steps = kernels::tfix_ceil_div(to.width, (16 * static_cast<int>(tiles.columns)) - 1) * (to.height + 1);
  }
  const std::uint32_t groups = groups_beside(cut.groups, kTfixSupports, u32(steps));
  const TfixPart colours = block == 1 ? TfixPart::Colours4 : TfixPart::Colours2;
  const TfixPart traits = block == 1 ? TfixPart::Traits4 : TfixPart::Traits2;
  const TfixFrame& centre = window.frames[static_cast<std::size_t>(kernels::kTfixCenter)];
  recorder.hold(centre.images);
  // By matrices, the output is a binding of its own.
  std::vector<BufferView> buffers{window.zone, weights.weights(), weights.bias()};
  if (cut.matrices) buffers.insert(buffers.begin(), window.zone);
  for (int k = 0; k < kTfixSupports; ++k) {
    const TfixFrame& support = frame_of(window, k);
    recorder.hold(support.images);
    const TfixShape push = tfix_shape(window, k, block);
    const TfixFound::Views found = window.found->sampled(block, k);
    const std::array sampled{found[0],
                             found[1],
                             found[2],
                             centre.sampled(colours),
                             centre.sampled(traits),
                             support.sampled(colours),
                             support.sampled(traits)};
    const PipelineDesc desc{.shader = shader,
                            .constants = std::span(constants).first(cut.matrices ? 6 : 5),
                            .buffers = static_cast<std::uint32_t>(buffers.size()),
                            .sampled = static_cast<std::uint32_t>(sampled.size()),
                            .linear = true,
                            .zeros_outside = true,
                            .push_bytes = sizeof(push),
                            .spirv = net::spirv::words(shader),
                            .subgroup_size = cut.matrices ? net::matrix_form_subgroup(tiles.form) : 0};
    if (pipelines.rehearses(desc)) return {};
    auto pipeline = pipelines.get(desc);
    if (!pipeline) return std::unexpected(pipeline.error());
    if (auto ok = recorder.dispatch(**pipeline, buffers, sampled, detail::bytes_of(push), {groups, 1, 1},
                                    k == 0 ? DispatchOrder::AfterPrevious : DispatchOrder::BesidePrevious,
                                    centre.key);
        !ok)
      return ok;
  }
  return {};
}

}  // namespace kirari::gpu::vk
