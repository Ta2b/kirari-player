// The kernels around the convolutions of fused TemporalFix in the Vulkan backend (nets/tfix/steps.h), without
// a model: what is kept of a frame, the inputs of the three blocks and of the confidence head, the final
// blend. Random data, against the same steps in double (kernels/ref/tfix_fused.h). The images are sampled on
// ten bits, at weights in 256ths: noise, the worst there is for both (a T4: 63 dB on colours, 51 on
// features). The whole engines: tfix_fused_chain_test.cpp.
#include "kernels/ref/tfix_fused.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../vk_compute/storage_image.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/entry.h"
#include "gpu/vulkan/backend/nets/tfix/entry.h"
#include "gpu/vulkan/backend/nets/tfix/frames.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/image.h"
#include "kernels/ref/graph_ops.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

using kernels::ref::TfixFusedState;

constexpr std::size_t kImage = kernels::kTfixImage, kTraits = kernels::kTfixTraits;
constexpr std::size_t kSupports = kernels::kTfixSupports, kCenter = kernels::kTfixCenter;

std::size_t area_of(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

void check(const std::string& what, const std::vector<double>& got, const std::vector<double>& want,
           double least) {
  double worst = 0.0;
  const double score = psnr_of(got, want, worst);
  INFO(std::format("{}: PSNR {:.1f} dB, maximal deviation {:.5f}", what, score, worst));
  CHECK(score >= least);
}

// --- Frames ---

// A frame as the encoder's piece meets it: the working image, and the features that the piece returns, half
// the size of the network.
struct Source {
  std::vector<double> rgb;
  std::vector<double> features;
};

Source random_source(const TfixSize& size, std::mt19937& rng) {
  std::uniform_int_distribution<int> colour(0, 1023);
  std::uniform_real_distribution<double> feature(-1., 1.);
  Source source;
  source.rgb.resize(kImage * area_of(size.height, size.width) * (size.half ? 4 : 1));
  std::ranges::generate(source.rgb, [&] { return half_of(colour(rng) / 1023.); });
  source.features.resize(kTraits * area_of(size.height / 2, size.width / 2));
  std::ranges::generate(source.features, [&] { return half_of(feature(rng)); });
  return source;
}

// The image that the network sees.
std::vector<double> network_image(const TfixSize& size, const std::vector<double>& rgb) {
  if (!size.half) return rgb;
  const std::size_t wide = 2 * static_cast<std::size_t>(size.width);
  std::vector<double> image;
  for (std::size_t c = 0; c < kImage; ++c)
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x) {
        const double* const at = rgb.data() + c * area_of(2 * size.height, 2 * size.width) +
                                 area_of(2 * y, 2 * size.width) + static_cast<std::size_t>(2 * x);
        image.push_back((at[0] + at[1] + at[wide] + at[wide + 1]) / 4.);
      }
  return image;
}

void set_frame(TfixFusedState& state, std::size_t frame, const TfixSize& size, const Source& source) {
  state.images[frame] = network_image(size, source.rgb);
  const int h = size.height / 2, w = size.width / 2;
  for (std::size_t c = 0; c < kTraits; ++c)
    std::ranges::copy(kernels::ref::graph::resize(source.features.data() + c * area_of(h, w), h, w,
                                                  size.height, size.width),
                      std::back_inserter(state.traits[frame]));
}

// The frames on the card, made by the encoder's steps.
class Frames {
 public:
  Frames(NetRig& rig, const TfixSize& size)
      : rig_(rig),
        size_(size),
        frames_(*rig.context, *rig.memory),
        planes_(half_buffer(rig, kImage * area_of(size.height, size.width))) {
    const std::array half{ImageSpec{.width = static_cast<std::uint32_t>(size.width / 2),
                                    .height = static_cast<std::uint32_t>(size.height / 2),
                                    .sampled = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .stored = VK_FORMAT_R16G16B16A16_SFLOAT}};
    encoded_.emplace(require_value(ImageSet::create(*rig.context, *rig.memory, half)));
  }

  TfixFrame encoded(const Source& source) {
    const Buffer rgb = upload_half(rig_, source.rgb);
    const Buffer features = upload_half(rig_, source.features);
    const Buffer& kept = *kept_.emplace_back(std::make_unique<Buffer>(
        half_buffer(rig_, kernels::tfix_coarse_bytes(size_.height, size_.width) / 2)));
    const TfixFrame frame = require_value(frames_.of(kept.view(), size_.height, size_.width));
    run_recorded(rig_, [&](Recorder& r) {
      const ImageViews texels = encoded_->views(0);
      if (auto ok = record_tfix_fused_image(*rig_.pipelines, r, size_, rgb.view(), planes_.view(), frame);
          !ok)
        return ok;
      if (auto ok = record_tfix_fused_encoded(*rig_.pipelines, r, size_, features.view(), texels, frame); !ok)
        return ok;
      return record_tfix_fused_levels(*rig_.pipelines, r, size_, texels, frame);
    });
    return frame;
  }
  const Buffer& planes() const { return planes_; }
  const Buffer& kept() const { return *kept_.back(); }

 private:
  NetRig& rig_;
  TfixSize size_;
  TfixFrames frames_;
  Buffer planes_;
  std::optional<ImageSet> encoded_;
  std::vector<std::unique_ptr<Buffer>> kept_;
};

// An image of a frame, in planes: three colours of ten bits, or four halves.
std::vector<double> planes_of(NetRig& rig, const TfixFrame& frame, TfixPart part,
                              const kernels::TfixDims& size, bool colours) {
  const std::size_t area = area_of(size.height, size.width);
  const std::vector<std::byte> bytes = require_value(read_image(
      *rig.context, *rig.memory, frame.images->image(static_cast<std::size_t>(part)),
      static_cast<std::uint32_t>(size.width), static_cast<std::uint32_t>(size.height), colours ? 4 : 8));
  std::vector<double> planes((colours ? kImage : kTraits) * area);
  for (std::size_t i = 0; i < area; ++i) {
    if (colours) {
      std::uint32_t texel = 0;
      std::memcpy(&texel, bytes.data() + 4 * i, 4);
      CHECK(texel >> 30U == 3U);
      for (std::size_t c = 0; c < kImage; ++c) planes[c * area + i] = ((texel >> (10U * c)) & 1023U) / 1023.;
    } else {
      std::array<std::uint16_t, kTraits> texel{};
      std::memcpy(texel.data(), bytes.data() + 8 * i, 8);
      for (std::size_t c = 0; c < kTraits; ++c)
        planes[c * area + i] = static_cast<double>(kernels::ref::half_to_float(texel[c]));
    }
  }
  return planes;
}

void check_frame(NetRig& rig, const TfixSize& size, std::uint32_t seed) {
  INFO(std::format("{}x{}{}", size.width, size.height, size.half ? ", half of the image" : ""));
  std::mt19937 rng(seed);
  const Source source = random_source(size, rng);
  TfixFusedState state{.height = size.height, .width = size.width, .images = {}, .traits = {}, .y = {}};
  set_frame(state, 0, size, source);
  Frames frames(rig, size);
  const TfixFrame frame = frames.encoded(source);
  const kernels::TfixDims whole{.channels = 3, .height = size.height, .width = size.width};
  check("the image", planes_of(rig, frame, TfixPart::Image, whole, true), state.images[0], 69.0);
  if (size.half)
    check("its planes", download_half(rig, frames.planes(), state.images[0].size()), state.images[0], 70.0);
  for (int level = 0; level < kernels::kTfixLevels; ++level) {
    const kernels::TfixDims dims = kernels::tfix_level(level, size.height, size.width);
    const std::size_t area = area_of(dims.height, dims.width);
    const std::vector<double> want = kernels::ref::tfix_fused_pyramid(state, 0, level);
    const auto split = want.begin() + static_cast<std::ptrdiff_t>(kImage * area);
    std::vector<double> colours, traits;
    if (level == 0) {
      const std::vector<double> points = download_half(rig, frames.kept(), kernels::kTfixCoarse * area);
      for (std::size_t c = 0; c < static_cast<std::size_t>(kernels::kTfixCoarse); ++c)
        for (std::size_t i = 0; i < area; ++i) {
          const double v = points[i * kernels::kTfixCoarse + c];
          if (c < kImage)
            colours.push_back(v);
          else if (c > kImage)
            traits.push_back(v);
          else
            CHECK(v == 0.);
        }
    } else {
      colours = planes_of(rig, frame, level == 1 ? TfixPart::Colours4 : TfixPart::Colours2, dims, true);
      traits = planes_of(rig, frame, level == 1 ? TfixPart::Traits4 : TfixPart::Traits2, dims, false);
    }
    const std::string name = std::format("level {}, ", kernels::tfix_level_scale(level));
    check(name + "colours", colours, {want.begin(), split}, 60.0);
    check(name + "features", traits, {split, want.end()}, 48.0);
  }
}

// --- A window ---

// Seven random frames, and random outputs of the blocks: flows of a few points each.
struct Window {
  TfixFusedState state;
  std::vector<double> rgb;     // the middle working image
  std::vector<double> logits;  // what the head returns, support after support
};

Window random_window(NetRig& rig, const TfixSize& size, std::uint32_t seed, Frames& frames, TfixWindow& to) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> spread(-1.5, 1.5), logit(-6., 6.);
  Window window;
  window.state = {.height = size.height, .width = size.width, .images = {}, .traits = {}, .y = {}};
  for (std::size_t f = 0; f < to.frames.size(); ++f) {
    Source source = random_source(size, rng);
    set_frame(window.state, f, size, source);
    to.frames[f] = frames.encoded(source);
    if (f == kCenter) window.rgb = std::move(source.rgb);
  }
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    std::vector<double>& y = window.state.y.emplace_back(
        kSupports * static_cast<std::size_t>(kernels::tfix_block_y(b, size.height, size.width).elements()));
    std::ranges::generate(y, [&] { return half_of(spread(rng)); });
  }
  window.logits.resize(kSupports *
                       static_cast<std::size_t>(kernels::tfix_level(2, size.height, size.width).plane()));
  std::ranges::generate(window.logits, [&] { return half_of(logit(rng)); });
  static_cast<void>(rig);
  return window;
}

// Planes from an input of a Conv in the zone, stored per pixel, `pitch` halves apart, or not.
std::vector<double> input_planes(const std::vector<double>& zone, std::size_t first,
                                 const kernels::TfixDims& dims, bool pixels, std::size_t pitch,
                                 std::size_t supports) {
  const std::size_t area = area_of(dims.height, dims.width);
  const auto channels = static_cast<std::size_t>(dims.channels);
  std::vector<double> planes;
  for (std::size_t k = 0; k < supports; ++k) {
    const std::size_t from = first + k * pitch * area;
    for (std::size_t c = 0; c < pitch; ++c)
      for (std::size_t i = 0; i < area; ++i) {
        const double v = zone[from + (pixels ? i * pitch + c : c * area + i)];
        if (c < channels)
          planes.push_back(v);
        else
          CHECK(v == 0.);
      }
  }
  return planes;
}

net::ConvHead random_conv(int channels, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> small(-0.2, 0.2);
  net::ConvHead conv{.out_channels = channels, .in_channels = kernels::kTfixX, .alpha = 0.1F};
  conv.weights.resize(static_cast<std::size_t>(channels * kernels::kTfixX) * 9);
  std::ranges::generate(conv.weights, [&] { return static_cast<float>(half_of(small(rng))); });
  conv.bias.resize(static_cast<std::size_t>(channels));
  std::ranges::generate(conv.bias, [&] { return static_cast<float>(small(rng)); });
  return conv;
}

// Block 1 or 2 entered by a kernel of the engine: the first Conv of the block on its input, computed with it.
void check_entry(NetRig& rig, const TfixWindow& window, int block, const std::vector<double>& input,
                 const std::function<std::vector<double>()>& read) {
  const kernels::TfixDims x = kernels::tfix_block_x(block, window.size.height, window.size.width);
  const kernels::TfixDims y = kernels::tfix_block_entry(block, window.size.height, window.size.width);
  const net::ConvHead conv = random_conv(y.channels, static_cast<std::uint32_t>(block));
  const auto channels = static_cast<std::size_t>(y.channels);
  std::vector<double> want;
  for (std::size_t k = 0; k < kSupports; ++k) {
    const auto from = input.begin() + static_cast<std::ptrdiff_t>(k) * x.elements();
    const std::vector<double> pixels = head_conv_of(conv, {from, from + x.elements()}, x.height, x.width);
    for (std::size_t c = 0; c < channels; ++c)
      for (std::size_t i = c; i < pixels.size(); i += channels) want.push_back(pixels[i]);
  }
  run_recorded(rig, [&](Recorder& r) { return record_tfix_fused_found(*rig.pipelines, r, window, block); });
  // On packed halves, then by matrices.
  std::vector<std::optional<net::MatrixForm>> forms{std::nullopt};
  std::ranges::copy(matrix_forms(rig), std::back_inserter(forms));
  for (const std::optional<net::MatrixForm>& form : forms) {
    for (const std::uint32_t groups : {6U, 42U, 1000U}) {  // of the six supports together
      TfixEntryCut cut{.matrices = form.has_value(),
                       .tiles = entry_cut(rig.target, x.channels, y.channels),
                       .groups = groups};
      if (form) cut.tiles.form = *form;
      cut.tiles.weights_columns = groups == 42U;
      const TakenWeights weights = uploaded(rig, tfix_entry_weights(conv, cut), y.channels);
      run_recorded(rig, [&](Recorder& r) {
        return record_tfix_fused_entry(*rig.pipelines, r, window, block, weights, cut);
      });
      check(
          std::format("entry of block {}, {}, {} groups", block, form ? form_name(*form) : "halves", groups),
          input_planes(read(), window.layout.x[static_cast<std::size_t>(block)], y, true,
                       static_cast<std::size_t>(kernels::tfix_in_ld(y.channels, true)), kSupports),
          want, 60.0);
    }
  }
}

// Every step of a window, one after the other, each on what the reference gives to it, apart from the frames
// and the flows.
void check_window(NetRig& rig, const TfixSize& size, unsigned hwc, std::uint32_t seed) {
  INFO(std::format("{}x{}{}, inputs per pixel {:#b}", size.width, size.height,
                   size.half ? ", half of the image" : "", hwc));
  Frames frames(rig, size);
  TfixWindow window{.size = size,
                    .layout = kernels::tfix_layout(size.height, size.width, hwc),
                    .hwc = hwc,
                    .zone = {},
                    .frames = {}};
  const TfixFound found =
      require_value(TfixFound::create(*rig.context, *rig.memory, size.height, size.width));
  if (kernels::tfix_hwc(hwc, kernels::kTfixOwnEntries)) window.found = &found;
  const Window given = random_window(rig, size, seed, frames, window);
  const kernels::TfixLayout& layout = window.layout;
  std::vector<double> start(layout.elements, 1e4);
  for (std::size_t b = 0; b < given.state.y.size(); ++b)
    std::ranges::copy(given.state.y[b], start.begin() + static_cast<std::ptrdiff_t>(layout.y[b]));
  const std::size_t points = given.logits.size() / kSupports;
  for (std::size_t k = 0; k < kSupports; ++k)
    std::copy_n(given.logits.begin() + static_cast<std::ptrdiff_t>(k * points), points,
                start.begin() + static_cast<std::ptrdiff_t>(
                                    layout.conf_out + k * kernels::tfix_conf_out(size.height, size.width)));
  const Buffer zone = upload_half(rig, start);
  window.zone = zone.view();
  const auto read = [&] { return download_half(rig, zone, layout.elements); };

  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const std::vector<double> want = kernels::ref::tfix_fused_block_input(given.state, b);
    if (b > 0 && window.found != nullptr) {
      check_entry(rig, window, b, want, read);
      continue;
    }
    run_recorded(rig, [&](Recorder& r) {
      return b == 0 ? record_tfix_fused_first(*rig.pipelines, r, window)
                    : record_tfix_fused_glue(*rig.pipelines, r, window, b);
    });
    const auto at = static_cast<std::size_t>(b);
    const kernels::TfixDims dims = kernels::tfix_block_x(b, size.height, size.width);
    const bool pixels = kernels::tfix_hwc(hwc, 1U << at);
    check(std::format("input of block {}", b),
          input_planes(read(), layout.x[at], dims, pixels,
                       static_cast<std::size_t>(kernels::tfix_in_ld(dims.channels, pixels)), kSupports),
          want, 60.0);
  }
  const kernels::ref::TfixFusedConfidence seen = kernels::ref::tfix_fused_confidence(given.state);
  // The head of a piece takes one support at a time, the engine's own all of them, without the time.
  const bool own_head = kernels::tfix_hwc(hwc, kernels::kTfixOwnHead);
  const kernels::TfixDims dims =
      kernels::tfix_level(2, size.height, size.width, own_head ? kernels::kTfixSeen : kernels::kTfixConf);
  const bool pixels = own_head || kernels::tfix_hwc(hwc, kernels::kTfixHwcConf);
  const auto pitch = static_cast<std::size_t>(kernels::tfix_conf_in(size.height, size.width, hwc)) / points;
  const int taken = kernels::tfix_head_supports(size.height, size.width, hwc);
  std::vector<double> inputs;
  for (int k = 0; k < kernels::kTfixSupports; k += taken) {
    run_recorded(rig, [&](Recorder& r) {
      for (int i = k; i < k + taken; ++i)
        if (auto ok = record_tfix_fused_conf(*rig.pipelines, r, window, i); !ok) return ok;
      return Done{};
    });
    std::ranges::copy(
        input_planes(read(), layout.conf_in, dims, pixels, pitch, static_cast<std::size_t>(taken)),
        std::back_inserter(inputs));
  }
  std::vector<double> want_inputs = seen.input;
  if (own_head) {
    want_inputs.clear();
    for (std::size_t i = 0; i < seen.input.size(); ++i)
      if (i / points % kernels::kTfixConf < kernels::kTfixSeen) want_inputs.push_back(seen.input[i]);
  }
  check("input of the head", inputs, want_inputs, 60.0);
  const std::vector<double> zones = read();
  std::vector<double> mask;
  for (std::size_t i = 0; i < seen.mask.size(); ++i) mask.push_back(zones[layout.moved + 4 * i + 2]);
  check("averaged mask", mask, seen.mask, 60.0);

  std::vector<double> confidence = given.logits;
  std::ranges::transform(confidence, seen.mask, confidence.begin(), std::plus{});
  std::vector<double> want = kernels::ref::tfix_fused_image(given.state, confidence);
  if (size.half)
    want = kernels::ref::tfix_fused_carried(given.rgb, given.state.images[kCenter], want, size.height,
                                            size.width);
  const Buffer rgb = upload_half(rig, given.rgb);
  const Buffer stable = half_buffer(rig, want.size());
  const std::array change{ImageSpec{.width = static_cast<std::uint32_t>(size.width),
                                    .height = static_cast<std::uint32_t>(size.height),
                                    .sampled = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .stored = VK_FORMAT_R16G16B16A16_SFLOAT}};
  const ImageSet changes = require_value(ImageSet::create(*rig.context, *rig.memory, change));
  run_recorded(rig, [&](Recorder& r) {
    return record_tfix_fused_blend(*rig.pipelines, r, window, rgb.view(), stable.view(), changes.views(0));
  });
  check("image", download_half(rig, stable, want.size()), want, 57.0);
}

}  // namespace

TEST_CASE("Fused TemporalFix: what is kept of a frame follows the double-precision reference",
          "[vk_backend][nets][tfix_fused][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  for (const bool half : {false, true}) {
    check_frame(rig, {.height = 64, .width = 96, .half = half}, 1);
    check_frame(rig, {.height = 134, .width = 202, .half = half}, 2);  // sizes that the levels round up
    check_frame(rig, {.height = 16, .width = 16, .half = half}, 3);
  }
}

TEST_CASE("Fused TemporalFix: each step of a window follows the double-precision reference",
          "[vk_backend][nets][tfix_fused][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  check_window(rig, {.height = 64, .width = 96, .half = false}, 0, 1);
  check_window(rig, {.height = 134, .width = 202, .half = false}, 0b1111, 2);
  check_window(rig, {.height = 134, .width = 202, .half = true}, 0, 3);
  check_window(rig, {.height = 16, .width = 16, .half = false}, 0b1111, 4);
  check_window(rig, {.height = 18, .width = 26, .half = true}, 0b1010, 5);
  check_window(rig, {.height = 66, .width = 90, .half = true}, 0b0100 | kernels::kTfixOwnHead, 6);
  // Blocks 1 and 2 entered by a kernel of the engine, on inputs of odd sizes, narrower than a strip, and
  // wider.
  constexpr unsigned kOwn = 0b0110 | kernels::kTfixOwnHead | kernels::kTfixOwnEntries;
  check_window(rig, {.height = 134, .width = 202, .half = false}, kOwn, 7);
  check_window(rig, {.height = 18, .width = 26, .half = true}, kOwn, 8);
  check_window(rig, {.height = 66, .width = 258, .half = false}, kOwn, 9);
}

TEST_CASE("Fused TemporalFix: the images of a frame go with its kept buffer",
          "[vk_backend][nets][tfix_fused]") {
  NetRig rig = make_net_rig();
  TfixFrames frames(*rig.context, *rig.memory);
  CHECK(require_value(frames.of({}, 64, 96)).images == nullptr);
  auto kept = std::make_unique<Buffer>(half_buffer(rig, 1024));
  const TfixFrame first = require_value(frames.of(kept->view(), 64, 96));
  REQUIRE(first.images != nullptr);
  CHECK(require_value(frames.of(kept->view(), 64, 96)).images == first.images);
  CHECK(require_value(frames.of(kept->view(), 64, 128)).images != first.images);  // another network
  const std::weak_ptr<const ImageSet> gone = require_value(frames.of(kept->view(), 64, 96)).images;
  kept.reset();
  kept = std::make_unique<Buffer>(half_buffer(rig, 1024));
  CHECK(require_value(frames.of(kept->view(), 64, 96)).images != nullptr);
  CHECK(gone.expired());
}

}  // namespace kirari::gpu::vk::test
