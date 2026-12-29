// The encoder of fused DistilDRBA in one launch (nets/drba/encoder.h), without a model: random weights and
// images, against its four layers in double, through the emulated matrices on any device, and through its own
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
#include "gpu/vulkan/backend/nets/drba/encoder.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/compute/buffer.h"
#include "kernels/ref/half.h"
#include "kernels/spec/drba_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr int kChannels = kernels::kDrbaFusedEncodeChannels;

net::ConvEncoder random_encoder(std::mt19937& rng) {
  net::ConvEncoder encoder{.convs = {random_conv(3, 16, 0.2F, rng), random_conv(16, 16, 0.2F, rng),
                                     random_conv(16, 16, 0.2F, rng)},
                           .tail = {.in_channels = 16, .out_channels = kChannels, .weights = {}, .bias = {}}};
  std::normal_distribution<float> weight(0.0F, 0.12F);
  encoder.tail.weights.resize(std::size_t{16} * kChannels * 16);
  encoder.tail.bias.resize(kChannels);
  std::ranges::generate(encoder.tail.weights, [&] { return weight(rng); });
  std::ranges::generate(encoder.tail.bias, [&] { return weight(rng); });
  return encoder;
}

// The encoding of an image of h × w reduced, in planes.
std::vector<double> encoding_of(const net::ConvEncoder& encoder, const std::vector<double>& image, int h,
                                int w) {
  std::vector<double> planes = convolved(encoder.convs[0], image, h, w, 2);
  planes = convolved(encoder.convs[1], planes, h / 2, w / 2);
  planes = convolved(encoder.convs[2], planes, h / 2, w / 2);
  const std::size_t points = planes.size() / 16;
  std::vector<double> features(planes.size());
  for (std::size_t i = 0; i < planes.size(); ++i) features[(i % points * 16) + (i / points)] = planes[i];
  return conv_transpose_of(encoder.tail, features, h / 2, w / 2);
}

// Each four pixels averaged.
std::vector<double> halved(const std::vector<double>& planes, int h, int w) {
  const auto wide = static_cast<std::size_t>(w);
  std::vector<double> out;
  out.reserve(planes.size() / 4);
  for (std::size_t row = 0; row < planes.size() / wide; row += 2)
    for (std::size_t x = 0; x < wide; x += 2) {
      const double* const at = planes.data() + (row * wide) + x;
      out.push_back((at[0] + at[1] + at[wide] + at[wide + 1]) / 4.0);
    }
  REQUIRE(h % 2 == 0);
  return out;
}

// What a slot holds of an encoding, in planes: at a quarter of the image, or at an eighth.
std::vector<double> stored(NetRig& rig, const DrbaTextures& textures, unsigned slot, bool eighth) {
  const auto h = static_cast<std::uint32_t>(textures.height() / (eighth ? 8 : 4));
  const auto w = static_cast<std::uint32_t>(textures.width() / (eighth ? 8 : 4));
  const std::size_t points = std::size_t{h} * w;
  const VkImage image = textures.encoding(slot, eighth);
  std::vector<double> planes(points * kChannels);
  for (std::size_t c = 0; c < planes.size() / points; c += 4) {
    const std::vector<std::byte> texels = require_value(
        read_image(*rig.context, *rig.memory, image, w, h, 8, static_cast<std::uint32_t>(c / 4)));
    for (std::size_t i = 0; i < 4 * points; ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, texels.data() + (2 * i), 2);
      planes[((c + (i % 4)) * points) + (i / 4)] = static_cast<double>(kernels::ref::half_to_float(half));
    }
  }
  return planes;
}

struct Size {
  int height, width;  // of the image reduced to a quarter
};

void check_encoder(NetRig& rig, const Size& size, const std::vector<EncoderCut>& cuts, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const net::ConvEncoder encoder = random_encoder(rng);
  std::uniform_real_distribution<double> colour(-0.1, 1.1);
  std::vector<double> image(3 * static_cast<std::size_t>(size.height * size.width));
  std::ranges::generate(image, [&] { return half_of(colour(rng)); });
  const std::vector<double> want = encoding_of(encoder, image, size.height, size.width);
  const Buffer reduced = upload_half(rig, image);
  for (unsigned slot = 0; const EncoderCut& cut : cuts) {
    INFO(std::format("{}x{}, {}, {} teams, {} groups, weights in {}{}", size.width, size.height,
                     form_name(cut.form), cut.teams, cut.groups, cut.weights_columns ? "columns" : "rows",
                     cut.by_pixels ? ", sums by pixels" : ""));
    // Its own, so that nothing is left of the cut before.
    const DrbaTextures textures =
        require_value(DrbaTextures::create(*rig.context, *rig.memory, 4 * size.height, 4 * size.width));
    const TakenWeights weights = uploaded(rig, drba_encoder_weights(encoder, cut), kChannels);
    slot = (slot + 1) % kernels::kDrbaFusedImages;
    run_recorded(rig, [&](Recorder& r) {
      return record_drba_fused_encode(*rig.pipelines, r, size.height, size.width, reduced.view(), weights,
                                      {.stored = textures.stored_encoding(slot), .key = textures.key()}, cut);
    });
    for (const bool eighth : {false, true}) {
      double worst = 0.0;
      const double score = psnr_of(stored(rig, textures, slot, eighth),
                                   eighth ? halved(want, size.height, size.width) : want, worst);
      INFO(std::format("at {}: PSNR {:.1f} dB, maximal deviation {:.5f}", eighth ? "an eighth" : "a quarter",
                       score, worst));
      CHECK(score >= 60.0);
    }
  }
}

}  // namespace

TEST_CASE("Fused DistilDRBA: the encoder in one launch follows its four layers in double",
          "[vk_backend][drba_fused][drba_encoder][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const net::MatrixForm form = matrix_forms(rig).front();
  // Strips of 57 features by four subgroups: 32 in one, 120 in three, the last one of 6; of 25 by two.
  const std::array sizes{Size{32, 64}, Size{16, 240}, Size{48, 32}};
  for (std::uint32_t seed = 0; const Size& size : sizes)
    check_encoder(rig, size,
                  {{.teams = 4, .groups = 1, .form = form},
                   {.teams = 4, .groups = 7, .weights_columns = true, .form = form},
                   {.teams = 4, .groups = 5, .by_pixels = true, .form = form},
                   {.teams = 2, .groups = 300, .form = form}},
                  ++seed);
}

TEST_CASE("Fused DistilDRBA: the encoder on the device's matrices follows its four layers",
          "[vk_backend][drba_fused][drba_encoder][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  std::vector<EncoderCut> cuts;
  for (const net::MatrixForm form : matrix_forms(rig)) {
    if (form == net::MatrixForm::Emulated) continue;
    const auto own = drba_encoder_cut(target_in(rig, form));
    if (!own) continue;
    cuts.push_back(*own);
    for (const std::uint32_t groups : {1U, 13U, 200U})
      cuts.push_back(
          {.groups = groups, .weights_columns = groups == 13U, .by_pixels = own->by_pixels, .form = form});
  }
  if (cuts.empty()) SKIP("no 16 × 16 × 16 cooperative matrices with subgroups of 32 that the kernel knows");
  check_encoder(rig, {32, 64}, cuts, 11);
  check_encoder(rig, {272, 480}, cuts, 12);
}

TEST_CASE("Fused DistilDRBA: an encoder of another structure is refused",
          "[vk_backend][drba_fused][drba_encoder][no_device]") {
  std::mt19937 rng(1);
  const net::ConvEncoder encoder = random_encoder(rng);
  const KernelWeights weights = require_value(drba_encoder_weights(encoder, {}));
  CHECK(weights.weights.size() == std::size_t{37} * 256);
  CHECK(weights.bias.size() == 65);
  // The kernel has one slope for the three layers, and sixteen channels to give.
  net::ConvEncoder other = encoder;
  other.convs[1].alpha = 0.1F;
  require_refusal(drba_encoder_weights(other, {}), RefusalCode::ShapeInvalid);
  other = encoder;
  other.tail.out_channels = 4;
  require_refusal(drba_encoder_weights(other, {}), RefusalCode::ShapeInvalid);
}

}  // namespace kirari::gpu::vk::test
