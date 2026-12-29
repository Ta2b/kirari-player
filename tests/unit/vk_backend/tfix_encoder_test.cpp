// The encoder of fused TemporalFix in one launch (nets/tfix/encoder.h), without a model: random weights and
// images, against its four Convs in double, through the emulated matrices on any device, and through its own
// on one that has them. Images cut anywhere by the strips, and rows shared between any number of groups.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../vk_compute/storage_image.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/tfix/encoder.h"
#include "gpu/vulkan/backend/nets/tfix/frames.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/image.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr std::size_t kImage = kernels::kTfixImage, kTraits = kernels::kTfixTraits;

net::ConvTraits random_encoder(std::mt19937& rng) {
  return {random_conv(3, 16, 0.2F, rng), random_conv(16, 16, 0.2F, rng), random_conv(16, 16, 0.2F, rng),
          random_conv(16, 4, 1.F, rng)};
}

std::size_t area_of(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

// The image that the network sees: the working one, or each four of its pixels averaged.
std::vector<double> network_image(const TfixSize& size, const std::vector<double>& rgb) {
  if (!size.half) return rgb;
  const std::size_t wide = 2 * static_cast<std::size_t>(size.width);
  std::vector<double> image;
  for (std::size_t c = 0; c < kImage; ++c)
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x) {
        const double* const at = rgb.data() + c * 4 * area_of(size.height, size.width) +
                                 static_cast<std::size_t>(2 * y) * wide + static_cast<std::size_t>(2 * x);
        image.push_back((at[0] + at[1] + at[wide] + at[wide + 1]) / 4.);
      }
  return image;
}

// The planes of an image of texels: three colours of ten bits, or four halves.
std::vector<double> planes_of(const std::vector<std::byte>& texels, std::size_t area, bool colours) {
  std::vector<double> planes((colours ? kImage : kTraits) * area);
  for (std::size_t i = 0; i < area; ++i) {
    if (colours) {
      std::uint32_t texel = 0;
      std::memcpy(&texel, texels.data() + 4 * i, 4);
      CHECK(texel >> 30U == 3U);
      for (std::size_t c = 0; c < kImage; ++c) planes[c * area + i] = ((texel >> (10U * c)) & 1023U) / 1023.;
    } else {
      std::array<std::uint16_t, kTraits> texel{};
      std::memcpy(texel.data(), texels.data() + 8 * i, 8);
      for (std::size_t c = 0; c < kTraits; ++c)
        planes[c * area + i] = static_cast<double>(kernels::ref::half_to_float(texel[c]));
    }
  }
  return planes;
}

void check(const char* what, const std::vector<double>& got, const std::vector<double>& want, double least) {
  double worst = 0.;
  const double score = psnr_of(got, want, worst);
  INFO(std::format("{}: PSNR {:.1f} dB, maximal deviation {:.5f}", what, score, worst));
  CHECK(score >= least);
}

void check_encoder(NetRig& rig, const TfixSize& size, const std::vector<EncoderCut>& cuts,
                   std::uint32_t seed) {
  std::mt19937 rng(seed);
  const net::ConvTraits encoder = random_encoder(rng);
  // Colours below 0 and above 1 too: the texels hold them back, the layers do not.
  std::uniform_real_distribution<double> colour(-0.1, 1.1);
  std::vector<double> rgb(kImage * area_of(size.height, size.width) * (size.half ? 4 : 1));
  std::ranges::generate(rgb, [&] { return half_of(colour(rng)); });
  const std::vector<double> image = network_image(size, rgb);
  std::vector<double> want = convolved(encoder[0], image, size.height, size.width, 2);
  const int h = size.height / 2, w = size.width / 2;
  for (std::size_t l = 1; l < encoder.size(); ++l) want = convolved(encoder[l], want, h, w);
  std::vector<double> seen = image;
  std::ranges::transform(seen, seen.begin(), [](double v) { return std::clamp(v, 0., 1.); });

  const Buffer working = upload_half(rig, rgb);
  const Buffer kept = half_buffer(rig, kernels::tfix_coarse_bytes(size.height, size.width) / 2);
  TfixFrames frames(*rig.context, *rig.memory);
  const TfixFrame frame = require_value(frames.of(kept.view(), size.height, size.width));
  const std::array spec{ImageSpec{.width = static_cast<std::uint32_t>(w),
                                  .height = static_cast<std::uint32_t>(h),
                                  .sampled = VK_FORMAT_R16G16B16A16_SFLOAT,
                                  .stored = VK_FORMAT_R16G16B16A16_SFLOAT}};
  for (const EncoderCut& cut : cuts) {
    INFO(std::format("{}x{}{}, {}, {} teams, {} groups, weights in {}", size.width, size.height,
                     size.half ? ", half of the image" : "", form_name(cut.form), cut.teams, cut.groups,
                     cut.weights_columns ? "columns" : "rows"));
    // Its own, so that nothing is left of the cut before.
    const ImageSet features = require_value(ImageSet::create(*rig.context, *rig.memory, spec));
    const TakenWeights weights = uploaded(rig, tfix_encoder_weights(encoder, cut.weights_columns), 4);
    run_recorded(rig, [&](Recorder& r) {
      return record_tfix_fused_encode(*rig.pipelines, r, size, working.view(), features.views(0), frame,
                                      weights, cut);
    });
    const auto texels = [&](VkImage of, int height, int width, std::uint32_t bytes) {
      return require_value(read_image(*rig.context, *rig.memory, of, static_cast<std::uint32_t>(width),
                                      static_cast<std::uint32_t>(height), bytes));
    };
    check("the image",
          planes_of(texels(frame.images->image(static_cast<std::size_t>(TfixPart::Image)), size.height,
                           size.width, 4),
                    area_of(size.height, size.width), true),
          seen, 69.);
    check("its features", planes_of(texels(features.image(0), h, w, 8), area_of(h, w), false), want, 60.);
  }
}

}  // namespace

TEST_CASE("Fused TemporalFix: the encoder in one launch follows its four Convs in double",
          "[vk_backend][nets][tfix_fused][tfix_encoder][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  struct Size {
    int height, width;
  };
  // Strips of 57 features by four subgroups: 48 in one, 116 in three, 114 in exactly two, 9 rows of 8.
  const std::array sizes{Size{64, 96}, Size{38, 232}, Size{34, 228}, Size{18, 16}};
  std::uint32_t seed = 0;
  for (const net::MatrixForm form : matrix_forms(rig)) {
    const bool own = form != net::MatrixForm::Emulated;
    const std::uint32_t teams = own ? 8 : 4;  // the shared memory of a CPU driver
    for (const Size& size : sizes)
      for (const bool half : {false, true})
        check_encoder(rig, {.height = size.height, .width = size.width, .half = half},
                      {{.teams = teams, .groups = 1, .form = form},
                       {.teams = teams, .groups = 7, .weights_columns = true, .form = form},
                       {.teams = teams / 2, .groups = 300, .form = form}},
                      ++seed);
    if (own)
      check_encoder(rig, {.height = 540, .width = 960, .half = true},
                    {{.groups = 58, .form = form}, {.groups = 40, .weights_columns = true, .form = form}},
                    ++seed);
  }
}

TEST_CASE("Fused TemporalFix: the encoder's kernel serves the matrices of RTX cards and of RDNA 4",
          "[vk_backend][nets][tfix_encoder][no_device]") {
  std::mt19937 rng(1);
  const net::ConvTraits encoder = random_encoder(rng);
  net::Target target{
      .matrix_units = true, .matrix_first = true, .matrix_f16_acc = true, .nvidia_tiles = true};
  target.compute_units = 58;
  target.max_shared_memory = 49152;
  target.max_workgroup_invocations = 1024;
  const auto cut = tfix_encoder_cut(target, encoder);
  REQUIRE(cut);
  CHECK(cut->groups == 58);
  CHECK(encoder_shared_bytes(cut->teams, 40) == 47584);
  net::Target other = target;
  other.nvidia_tiles = false;
  CHECK_FALSE(tfix_encoder_cut(other, encoder));
  other.matrix_wino = other.matrix_columns_held = true;
  CHECK(tfix_encoder_cut(other, encoder));
  other = target;
  other.max_shared_memory = 32768;
  CHECK_FALSE(tfix_encoder_cut(other, encoder));
  // Layers that it does not know.
  net::ConvTraits wide = encoder;
  wide[1] = random_conv(16, 32, 0.2F, rng);
  CHECK_FALSE(tfix_encoder_cut(target, wide));
  CHECK_FALSE(tfix_encoder_weights(wide, false));
  net::ConvTraits other_slope = encoder;
  other_slope[2].alpha = 0.1F;
  CHECK_FALSE(tfix_encoder_cut(target, other_slope));
  net::ConvTraits more = encoder;
  more[3] = random_conv(16, 5, 1.F, rng);
  CHECK_FALSE(tfix_encoder_cut(target, more));
}

}  // namespace kirari::gpu::vk::test
