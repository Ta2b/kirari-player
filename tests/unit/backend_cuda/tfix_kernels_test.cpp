// The kernels of TemporalFix in the CUDA backend (docs/temporalfix.md), without a model: what is kept of a
// frame, each block with the assembly of its input, the confidence of the supports, the final blend. Random
// data, against the same steps in double (kernels/ref/tfix_fused.h, conv_reference.h). The whole engines:
// tfix_fused_test.cpp.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/tfix/bands.h"
#include "gpu/nvidia/nets/tfix/blend.h"
#include "gpu/nvidia/nets/tfix/blocks.h"
#include "gpu/nvidia/nets/tfix/confidence.h"
#include "gpu/nvidia/nets/tfix/frame.h"
#include "gpu/nvidia/nets/tfix/window.h"
#include "interpolation_rig.h"
#include "kernels/ref/graph_ops.h"
#include "kernels/ref/tfix_fused.h"
#include "kernels/spec/tfix_fused.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;
namespace tfix = gpu::cuda::tfix;
using kernels::ref::TfixFusedState;

constexpr std::size_t kImage = kernels::kTfixImage, kTraits = kernels::kTfixTraits;
constexpr std::size_t kSupports = kernels::kTfixSupports, kCenter = kernels::kTfixCenter;

// The largest NMSE of what is sampled along a flow, to 1/256 of a texel on white noise, then convolved.
constexpr double kSampled = 1.2e-5;
// Of what the encoder reduces, its colours stored on ten bits, and how many levels these may be away: half a
// level at each end, and the positions of the texture unit.
constexpr double kReduced = 2e-6, kLevels = 2.5;
constexpr double kImageDb = 67.0;

std::size_t area_of(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

// --- A window ---

// Seven random frames, their features, and random outputs of the blocks: flows of a few points each.
TfixFusedState random_state(int h, int w, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> colour(0, 1023);
  std::uniform_real_distribution<double> feature(-1., 1.), spread(-1.5, 1.5);
  TfixFusedState state{.height = h, .width = w, .images = {}, .traits = {}, .y = {}};
  for (std::vector<double>& image : state.images) {
    image.resize(kImage * area_of(h, w));
    std::ranges::generate(image, [&] { return colour(rng) / 1023.; });
  }
  for (std::vector<double>& traits : state.traits) {
    traits.resize(kTraits * area_of(h, w));
    std::ranges::generate(traits, [&] { return as_half(feature(rng)); });
  }
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    std::vector<double>& y =
        state.y.emplace_back(kSupports * static_cast<std::size_t>(kernels::tfix_block_y(b, h, w).elements()));
    std::ranges::generate(y, [&] { return as_half(spread(rng)); });
  }
  return state;
}

// The planes of a support, from those of all of them.
std::vector<double> of_support(const std::vector<double>& planes, std::size_t support) {
  const std::size_t each = planes.size() / kSupports;
  const auto from = planes.begin() + static_cast<std::ptrdiff_t>(support * each);
  return {from, from + static_cast<std::ptrdiff_t>(each)};
}

// The seven planes of a level with one of zeros after the colours.
std::vector<double> eight_planes(std::vector<double> planes, std::size_t area) {
  planes.insert(planes.begin() + static_cast<std::ptrdiff_t>(kImage * area), area, 0.);
  return planes;
}

// A window on the card: its frames as the encoder leaves them, and its places.
class Window {
 public:
  // rgb: the middle frame at the size of the player's frames.
  Window(const TfixFusedState& state, const std::vector<double>& rgb)
      : frames_(state.height, state.width),
        memory_(tfix::places_at(nullptr, state.height, state.width).bytes),
        places_(tfix::places_at(memory_.get(), state.height, state.width)),
        rgb_(rgb.size() * sizeof(std::uint16_t)),
        out_(rgb.size() * sizeof(std::uint16_t)) {
    tfix::Table table;
    for (std::size_t f = 0; f < state.images.size(); ++f) {
      const Device& buffer = *kept_.emplace_back(std::make_unique<Device>(
          kernels::tfix_texels(state.height, state.width).bytes + kernels::kTfixTexelBase));
      store(tfix::kept_in(buffer.get(), state.height, state.width), state, static_cast<int>(f));
      REQUIRE(frames_.find(buffer.get(), table.frames[f]) == cudaSuccess);
    }
    upload_half(rgb_.get(), rgb);
    table.rgb = rgb_.get();
    table.out = out_.get();
    send(places_.table, std::vector<tfix::Table>{table});
    REQUIRE(tfix::launch_centre(places_, nullptr) == cudaSuccess);
  }

  const tfix::Places& places() const { return places_; }
  // What a block returns, support after support: by planes as the graph has it, then by points.
  void write(int b, const std::vector<double>& y) const {
    const tfix::BlockFlow& flow = of(b);
    std::vector<double> halves;
    for (std::size_t k = 0; k < kSupports; ++k) {
      const Values points = by_pixels(of_support(y, k), flow.table_height, flow.table_width, kernels::kTfixY);
      for (std::size_t i = 0; i < points.v.size(); i += kernels::kTfixY)
        for (const int output : order_of(flow))
          halves.push_back(output < 0 ? 0. : points.v[i + static_cast<std::size_t>(output)]);
    }
    upload_half(flow.table, halves);
  }
  // What a block returned, by points: zeros for the outputs that nobody reads.
  std::vector<double> read_back(int b) const {
    const tfix::BlockFlow& flow = of(b);
    const std::span<const int> order = order_of(flow);
    const std::size_t points = kSupports * area_of(flow.table_height, flow.table_width);
    const std::vector<double> halves = download_half(flow.table, points * order.size());
    std::vector<double> got(points * kernels::kTfixY);
    for (std::size_t i = 0; i < halves.size(); ++i)
      if (const int output = order[i % order.size()]; output >= 0)
        got[i / order.size() * kernels::kTfixY + static_cast<std::size_t>(output)] = halves[i];
    return got;
  }
  // The flow that block 1 or 2 was given, point by point.
  void write_flow(int b, const std::vector<double>& flow) const { upload_half(of(b).given, flow); }
  std::vector<double> read_flow(int b) const {
    return download_half(of(b).given, 2 * kSupports * area_of(of(b).height, of(b).width));
  }
  std::vector<double> image(std::size_t count) const { return download_half(out_.get(), count); }
  void clear_image(std::size_t count) const { upload_half(out_.get(), std::vector<double>(count, 2.)); }

 private:
  const tfix::BlockFlow& of(int b) const { return places_.flows[static_cast<std::size_t>(b)]; }
  static std::span<const int> order_of(const tfix::BlockFlow& flow) {
    return std::span(tfix::BlockFlow::kOrder).first(static_cast<std::size_t>(flow.point) / 2);
  }
  static void store(const tfix::Kept& to, const TfixFusedState& s, int frame) {
    send_colours(to.image, s.images[static_cast<std::size_t>(frame)], s.height, s.width);
    for (int i = 0; i < 2; ++i) {
      const kernels::TfixDims level = kernels::tfix_level(i + 1, s.height, s.width);
      const std::size_t area = area_of(level.height, level.width);
      const std::vector<double> planes = kernels::ref::tfix_fused_pyramid(s, frame, i + 1);
      const std::span all(planes);
      send_colours(to.colours[i], all, level.height, level.width);
      const std::size_t next = kernels::tfix_texel_bytes(level.height, level.width) / sizeof(std::uint32_t);
      for (std::size_t pair = 0; pair < 2; ++pair)
        send_pair(to.traits[i] + pair * next, all.subspan((kImage + 2 * pair) * area), level.height,
                  level.width);
    }
    const kernels::TfixDims coarse = kernels::tfix_level(0, s.height, s.width, kernels::kTfixCoarse);
    upload_half(to.coarse, by_pixels(eight_planes(kernels::ref::tfix_fused_pyramid(s, frame, 0),
                                                  area_of(coarse.height, coarse.width)),
                                     coarse.height, coarse.width, coarse.channels)
                               .v);
  }

  std::vector<std::unique_ptr<Device>> kept_;
  tfix::Frames frames_;
  Device memory_;
  tfix::Places places_;
  Device rgb_, out_;
};

// The flow given to block b, two values per point, of its input in the reference.
std::vector<double> given_flow(const std::vector<double>& input, const kernels::TfixDims& dims) {
  constexpr std::size_t kFlowAt = 24;
  const std::size_t area = area_of(dims.height, dims.width);
  std::vector<double> flow;
  for (std::size_t k = 0; k < kSupports; ++k)
    for (std::size_t i = 0; i < area; ++i)
      for (std::size_t c = 0; c < 2; ++c)
        flow.push_back(input[(k * static_cast<std::size_t>(dims.channels) + kFlowAt + c) * area + i]);
  return flow;
}

// --- What is kept of a frame ---

void check_frame(int h, int w, std::uint32_t seed) {
  INFO(std::format("{}x{}", w, h));
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> colour(0, 1023);
  std::uniform_real_distribution<double> feature(-2., 2.);
  TfixFusedState state{.height = h, .width = w, .images = {}, .traits = {}, .y = {}};
  std::vector<double>& image = state.images[0];
  image.resize(kImage * area_of(h, w));
  std::ranges::generate(image, [&] { return colour(rng) / 1023.; });

  // The output of the encoder, half the size of the image, enlarged by the graph.
  Values points(h / 2, w / 2, tfix::kEncoded);
  std::ranges::generate(points.v, [&] { return as_half(feature(rng)); });
  const Device encoded(points.v.size() * sizeof(std::uint16_t));
  upload_half(encoded.get(), points.v);
  const std::vector<double> small = by_planes(points);
  for (std::size_t c = 0; c < kTraits; ++c)
    std::ranges::copy(
        kernels::ref::graph::resize(small.data() + c * area_of(h / 2, w / 2), h / 2, w / 2, h, w),
        std::back_inserter(state.traits[0]));

  const Device buffer(kernels::tfix_texels(h, w).bytes + kernels::kTfixTexelBase);
  const tfix::Kept kept = tfix::kept_in(buffer.get(), h, w);
  tfix::Frames frames(h, w);
  tfix::Frame frame;
  REQUIRE(frames.find(buffer.get(), frame) == cudaSuccess);
  send_colours(kept.image, image, h, w);
  REQUIRE(tfix::launch_levels(frame.image, encoded.get(), kept, h, w, nullptr) == cudaSuccess);
  for (int level = 0; level < kernels::kTfixLevels; ++level) {
    const kernels::TfixDims size = kernels::tfix_level(level, h, w);
    const std::size_t area = area_of(size.height, size.width);
    const std::vector<double> want = kernels::ref::tfix_fused_pyramid(state, 0, level);
    const auto split = want.begin() + static_cast<std::ptrdiff_t>(kImage * area);
    const std::vector<double> colours(want.begin(), split), traits(split, want.end());
    const std::string name = std::format("tfix.frame.{}.", kernels::tfix_level_scale(level));
    if (level == 0) {
      Values stored(size.height, size.width, kernels::kTfixCoarse);
      stored.v = download_half(kept.coarse, stored.v.size());
      const std::vector<double> got = by_planes(stored);
      const auto plane = [&](std::size_t c) { return got.begin() + static_cast<std::ptrdiff_t>(c * area); };
      check_node(name + "colours", std::vector<double>(plane(0), plane(kImage)), colours, kReduced);
      CHECK(std::all_of(plane(kImage), plane(kImage + 1), [](double v) { return v == 0.; }));
      check_node(name + "features", std::vector<double>(plane(kImage + 1), got.end()), traits, kReduced);
      continue;
    }
    const std::uint32_t* const pairs = kept.traits[level - 1];
    std::vector<double> got = read_pair(pairs, size.height, size.width);
    std::ranges::copy(
        read_pair(pairs + kernels::tfix_texel_bytes(size.height, size.width) / sizeof(std::uint32_t),
                  size.height, size.width),
        std::back_inserter(got));
    CHECK(colours_apart(kept.colours[level - 1], colours, size.height, size.width) <= kLevels);
    check_node(name + "features", got, traits, kReduced);
  }
}

// --- The blocks ---

// The middle frame as the blocks 1 and 2 and the confidence read it, a column of zeros on each side.
void check_centre(int h, int w, std::uint32_t seed) {
  INFO(std::format("{}x{}", w, h));
  const TfixFusedState state = random_state(h, w, seed);
  const Window window(state, state.images[kCenter]);
  for (int level = 1; level < kernels::kTfixLevels; ++level) {
    const tfix::Centre& centre = window.places().centre[static_cast<std::size_t>(level - 1)];
    const Values want = by_pixels(eight_planes(kernels::ref::tfix_fused_pyramid(state, kCenter, level),
                                               area_of(centre.height, centre.width)),
                                  centre.height, centre.width, kernels::kTfixCoarse);
    const auto line = static_cast<std::size_t>(centre.row) / sizeof(std::uint16_t),
               inside = static_cast<std::size_t>(centre.width) * kernels::kTfixCoarse;
    const std::vector<double> rows =
        download_half(centre.points, line * static_cast<std::size_t>(centre.height));
    std::vector<double> got;
    bool zeros = true;
    for (std::size_t from = 0; from < rows.size(); from += line)
      for (std::size_t i = 0; i < inside + 2 * kernels::kTfixCoarse; ++i) {
        const double v = rows[from + i];
        if (i >= kernels::kTfixCoarse && i < inside + kernels::kTfixCoarse)
          got.push_back(v);
        else
          zeros = zeros && v == 0.;
      }
    CHECK(zeros);
    check_node(std::format("tfix.centre.{}", level), got, want.v, 1e-6);
  }
}

void check_blocks(int h, int w, std::uint32_t seed) {
  // The widths of the first two layers of each block.
  constexpr std::array<std::array<int, 2>, 3> kWidths{{{48, 96}, {32, 64}, {24, 48}}};
  const TfixFusedState state = random_state(h, w, seed);
  Draw draw(seed);
  std::vector<cuda::RifeNativePiece> pieces;
  std::vector<std::vector<double>> want;
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const kernels::TfixDims dims = kernels::tfix_block_x(b, h, w);
    const std::vector<double> input = kernels::ref::tfix_fused_block_input(state, b);
    const auto of = [&](std::size_t k) {
      return by_pixels(of_support(input, k), dims.height, dims.width, dims.channels);
    };
    const auto [first, second] = kWidths[static_cast<std::size_t>(b)];
    cuda::RifeNativePiece& piece = pieces.emplace_back();
    piece.push_back(native(first_conv(draw, of(0), first)));
    piece.push_back(native(draw.conv(first, second, 2, false, 1.F, kSlope)));
    piece.push_back(residual_layer(draw, second, b == 0 ? Residual::kDense : Residual::kSeparable));
    piece.push_back(native(draw.conv(second, kernels::kTfixY)));
    std::vector<double>& out = want.emplace_back();
    for (std::size_t k = 0; k < kSupports; ++k) {
      Values values = of(k);
      for (const cuda::RifeNativeConv& layer : piece) values = replayed(layer, values);
      // Nobody reads the features of the last block.
      if (b + 1 == kernels::kTfixLevels)
        for (std::size_t i = 0; i < values.v.size(); ++i)
          if (i % kernels::kTfixY >= 3) values.v[i] = 0.;
      std::ranges::copy(values.v, std::back_inserter(out));
    }
  }
  // The six supports together, then by turns of one, two and three in the last block: what the layers of a
  // support leave there takes about six bytes per point of the network.
  for (int turn = 0; turn <= 3; ++turn) {
    const std::int64_t support = std::int64_t{6} * h * w;
    const cuda::Card card{.sms = 0, .turing = false, .cache = turn * support + support / 2};
    const auto blocks = tfix::Blocks::create(pieces, h, w, card, nullptr);
    INFO((blocks ? "" : blocks.error().detail));
    REQUIRE(blocks);
    const Window window(state, state.images[kCenter]);
    const Device workspace(static_cast<std::size_t>(blocks->workspace_bytes()));
    for (int b = 0; b < kernels::kTfixLevels; ++b) {
      const auto at = static_cast<std::size_t>(b);
      INFO(std::format("{}x{}, block {}, turn {}", w, h, b, turn));
      REQUIRE(blocks->run(nullptr, b, window.places(), workspace.get()));
      check_node(std::format("tfix.block.{}", b), window.read_back(b), want[at], kSampled);
      if (b > 0) {
        const std::vector<double> flow =
            given_flow(kernels::ref::tfix_fused_block_input(state, b), kernels::tfix_block_x(b, h, w));
        check_node(std::format("tfix.flow.{}", b), window.read_flow(b), flow, 1e-6);
        window.write_flow(b, flow);
      }
      window.write(b, state.y[at]);  // what the next one reads
    }
  }
}

// --- The end of the window ---

// The whole image in one band, then the narrowest ones.
std::vector<std::vector<tfix::Band>> cuts(int h, int w) {
  const auto with = [&](std::int64_t cache) { return tfix::bands_of(h / 2, w / 2, 1, cache); };
  std::vector<std::vector<tfix::Band>> cuts{with(0)};
  REQUIRE(cuts.front().size() == 1);
  for (std::int64_t cache = 1 << 10; cuts.size() == 1 && cache < std::int64_t{1} << 30; cache += cache / 4)
    if (std::vector<tfix::Band> bands = with(cache); bands.size() > 1) cuts.push_back(std::move(bands));
  return cuts;
}

void check_confidence(int h, int w, std::uint32_t seed) {
  INFO(std::format("{}x{}", w, h));
  constexpr int kInputs = kernels::kTfixConf, kInside = 32;
  const TfixFusedState state = random_state(h, w, seed);
  const kernels::ref::TfixFusedConfidence seen = kernels::ref::tfix_fused_confidence(state);
  const kernels::TfixDims half = kernels::tfix_level(2, h, w);
  const auto input = [&](std::size_t k) {
    return by_pixels(of_support(seen.input, k), half.height, half.width, kInputs);
  };
  Draw draw(seed);
  const std::array convs{first_conv(draw, input(0), kInside, 1),
                         draw.conv(kInside, kInside, 1, false, 1.F, kSlope), draw.conv(kInside, 1)};
  std::vector<double> want;
  for (std::size_t k = 0; k < kSupports; ++k) {
    Values values = input(k);
    for (const onnx::GmfssGridConv& conv : convs) values = convolved(conv, values, nullptr);
    std::ranges::transform(values.v, of_support(seen.mask, k), std::back_inserter(want), std::plus{});
  }
  std::vector<cuda::RifeNativeConv> layers;
  std::ranges::transform(convs, std::back_inserter(layers), native);
  cudaError_t error = cudaSuccess;
  const auto confidence = tfix::Confidence::create(layers, h, w, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(confidence != nullptr);
  const Window window(state, state.images[kCenter]);
  window.write(2, state.y[2]);
  window.write_flow(
      2, given_flow(kernels::ref::tfix_fused_block_input(state, 2), kernels::tfix_block_x(2, h, w)));
  // Not the same bits: a block begins with rows that it does not have, whose Winograd points round the first
  // ones otherwise.
  for (const std::vector<tfix::Band>& bands : cuts(h, w)) {
    upload_half(window.places().confidence, std::vector<double>(want.size(), 1e4));
    for (const tfix::Band& band : bands) {
      const Device workspace(static_cast<std::size_t>(confidence->workspace_bytes(band)));
      REQUIRE(confidence->run(nullptr, window.places(), band, workspace.get()) == cudaSuccess);
      REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    }
    check_node(std::format("tfix.confidence, {} bands", bands.size()),
               download_half(window.places().confidence, want.size()), want, kSampled);
  }
}

void check_blend(int h, int w, bool half, std::uint32_t seed) {
  INFO(std::format("{}x{}{}", w, h, half ? ", half of the image" : ""));
  TfixFusedState state = random_state(h, w, seed);
  std::vector<double>& centre = state.images[kCenter];
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> colour(0., 1.), logit(-6., 6.);
  std::vector<double> rgb;
  if (half) {
    rgb.resize(kImage * area_of(2 * h, 2 * w));
    std::ranges::generate(rgb, [&] { return as_half(colour(rng)); });
    for (std::size_t c = 0; c < kImage; ++c)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          const double* const at = rgb.data() + c * area_of(2 * h, 2 * w) + area_of(2 * y, 2 * w) +
                                   static_cast<std::size_t>(2 * x);
          centre[c * area_of(h, w) + area_of(y, w) + static_cast<std::size_t>(x)] =
              (at[0] + at[1] + at[2 * w] + at[2 * w + 1]) / 4.;
        }
  } else {
    std::ranges::transform(centre, centre.begin(), as_half);
    rgb = centre;
  }
  const kernels::TfixDims small = kernels::tfix_level(2, h, w);
  std::vector<double> confidence(kSupports * area_of(small.height, small.width));
  std::ranges::generate(confidence, [&] { return as_half(logit(rng)); });
  std::vector<double> want = kernels::ref::tfix_fused_image(state, confidence);
  if (half) want = kernels::ref::tfix_fused_carried(rgb, centre, want, h, w);

  const Window window(state, rgb);
  window.write(2, state.y[2]);
  window.write_flow(
      2, given_flow(kernels::ref::tfix_fused_block_input(state, 2), kernels::tfix_block_x(2, h, w)));
  const tfix::Places& places = window.places();
  upload_half(places.confidence, confidence);
  cuda::Card card;
  REQUIRE(cuda::read_card(card) == cudaSuccess);
  std::vector<double> whole;
  for (const std::vector<tfix::Band>& bands : cuts(h, w)) {
    INFO(std::format("{} bands", bands.size()));
    window.clear_image(want.size());
    for (const tfix::Band& band : bands)
      REQUIRE(tfix::launch_blend({.table = places.table,
                                  .flow = places.flows.back(),
                                  .confidence = places.confidence,
                                  .half = half,
                                  .first = band.blend_first,
                                  .strips = band.blend_strips},
                                 card.sms, nullptr) == cudaSuccess);
    const std::vector<double> got = window.image(want.size());
    if (whole.empty()) whole = got;
    CHECK(got == whole);
  }
  const double score = psnr_of(whole, want);
  INFO(std::format("PSNR {:.1f} dB", score));
  CHECK(score >= kImageDb);
}

}  // namespace

TEST_CASE("TemporalFix on CUDA: what is kept of a frame follows the double-precision reference",
          "[backend_cuda][cuda][tfix_kernels][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_frame(128, 256, 1);
  check_frame(134, 202, 2);  // sizes that the levels round up
  check_frame(16, 16, 3);
  check_frame(270, 480, 4);
}

TEST_CASE("TemporalFix on CUDA: each block follows the double-precision reference",
          "[backend_cuda][cuda][tfix_kernels][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_centre(16, 16, 1);
  check_centre(134, 202, 2);
  check_blocks(16, 16, 1);
  check_blocks(134, 202, 2);  // sizes that the levels and the convolutions round up
  check_blocks(540, 960, 3);
}

TEST_CASE("TemporalFix on CUDA: the confidence follows the double-precision reference",
          "[backend_cuda][cuda][tfix_kernels][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_confidence(16, 16, 1);
  check_confidence(134, 202, 2);
  check_confidence(360, 640, 3);
}

TEST_CASE("TemporalFix on CUDA: the final blend follows the double-precision reference",
          "[backend_cuda][cuda][tfix_kernels][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const bool half : {false, true}) {
    check_blend(16, 16, half, 1);
    check_blend(134, 202, half, 2);
    check_blend(360, 640, half, 3);
  }
}

TEST_CASE("TemporalFix on CUDA: a confidence head no kernel does is refused",
          "[backend_cuda][cuda][tfix_kernels]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Draw draw(1);
  const auto refused = [&](int inputs, int inside, float first, float second) {
    const std::array convs{draw.conv(inputs, inside, 1, false, 1.F, first),
                           draw.conv(inside, inside, 1, false, 1.F, second), draw.conv(inside, 1)};
    std::vector<cuda::RifeNativeConv> layers;
    std::ranges::transform(convs, std::back_inserter(layers), native);
    cudaError_t error = cudaSuccess;
    return tfix::Confidence::create(layers, 64, 96, nullptr, error) == nullptr &&
           error == cudaErrorInvalidValue;
  };
  CHECK_FALSE(refused(25, 32, kSlope, kSlope));
  CHECK(refused(24, 32, kSlope, kSlope));
  CHECK(refused(25, 48, kSlope, kSlope));
  CHECK(refused(25, 32, kSlope, .1F));  // two slopes
  CHECK(refused(25, 32, 1.5F, 1.5F));   // that grow
}

}  // namespace kirari::test
