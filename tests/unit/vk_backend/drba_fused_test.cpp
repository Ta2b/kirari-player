// Fused DistilDRBA in the Vulkan backend: the input of each block (drba_fused_entry.comp,
// drba_fused_glue.comp) against the CPU reference (kernels/ref/drba_fused.h), whatever the slots of the
// images, from the textures that the engine's kernels fill: the images reduced, their encodings, what the
// blocks find. Then, on cooperative matrices, the head of block 2 computed by the glue
// (drba_fused_glue_conv_matrix.comp) against the reference followed by the Conv in double, and its fixed sums
// read again at another instant of the same images; its tail computed by the projection
// (drba_fused_project_matrix.comp) against the ConvTranspose in double. Without cooperative matrices
// (lavapipe), these are skipped; under Mesa's shims, they compile the kernels for the machine code audit.
#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "kernels/spec/drba_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

// Three images, their encodings and the outputs of blocks 0 and 1, whose first 16 planes make the flow, all
// in FP16 values.
kernels::ref::DrbaFusedState random_state(int h, int w, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> flow(-3.0, 3.0);
  const auto fill = [&](std::int64_t count, auto& values) {
    std::vector<double> out(static_cast<std::size_t>(count));
    for (double& v : out) v = half_of(values(rng));
    return out;
  };
  kernels::ref::DrbaFusedState state{.height = h, .width = w};
  state.images = fill(std::int64_t{9} * h * w, unit);
  state.encode = fill(std::int64_t{48} * (h / 4) * (w / 4), unit);
  for (int k = 0; k < 2; ++k) {
    const kernels::DrbaFusedDims y = kernels::drba_fused_y(k, h, w);
    state.y.push_back(fill(y.elements(), unit));
    const std::vector<double> flows = fill(std::int64_t{16} * y.height * y.width, flow);
    std::ranges::copy(flows, state.y.back().begin());
  }
  return state;
}

// The inputs of the network: two images of the trio, the first or the second one first, then the instant.
std::array<Buffer, 2> pairs_of(NetRig& rig, const kernels::ref::DrbaFusedState& state) {
  const std::ptrdiff_t image = std::ptrdiff_t{3} * state.height * state.width;
  const auto pair = [&](std::ptrdiff_t first) {
    std::vector<double> planes(state.images.begin() + first * image,
                               state.images.begin() + (first + 2) * image);
    planes.insert(planes.end(), static_cast<std::size_t>(image / 3), state.instant);
    return upload_half(rig, planes);
  };
  return {pair(0), pair(1)};
}

// What the glues sample, stored by the engine's kernels, image 0 of the trio in slot first: the images
// reduced (what the encoder reads of each against the reference), their encodings, what blocks 0 and 1 found.
DrbaTextures textures_of(NetRig& rig, const kernels::ref::DrbaFusedState& state, unsigned first) {
  DrbaTextures textures =
      require_value(DrbaTextures::create(*rig.context, *rig.memory, state.height, state.width));
  const Buffer images = upload_half(rig, state.images);
  const Buffer encodings = upload_half(rig, state.encode);
  const std::size_t image = 3 * static_cast<std::size_t>(state.height * state.width);
  const std::size_t reduced = image / 16;
  const std::vector<double> want = kernels::ref::drba_fused_images(state, kernels::kDrbaFusedReduce);
  for (unsigned n = 0; n < 3; ++n) {
    const unsigned slot = (first + n) % 3;
    const Buffer got = half_buffer(rig, reduced);
    run_recorded(rig, [&](Recorder& r) {
      return record_drba_fused_reduce(*rig.pipelines, r, textures, slot,
                                      require_value(images.view(2 * n * image, 2 * image)), got.view());
    });
    const auto from = want.begin() + static_cast<std::ptrdiff_t>(n * reduced);
    double worst = 0.0;
    const double score =
        psnr_of(download_half(rig, got, reduced),
                std::vector<double>(from, from + static_cast<std::ptrdiff_t>(reduced)), worst);
    INFO("image " << n << " reduced: PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 70.0);
    const std::size_t encoding = 16 * reduced / 3;
    run_recorded(rig, [&](Recorder& r) {
      return record_drba_fused_pack(*rig.pipelines, r, textures, slot,
                                    require_value(encodings.view(2 * n * encoding, 2 * encoding)));
    });
  }
  for (int k = 0; k < 2; ++k) {
    const kernels::DrbaFusedDims y = kernels::drba_fused_y(k, state.height, state.width);
    const Buffer stored = upload_half(rig, by_phase(state.y[static_cast<std::size_t>(k)], y.height, y.width));
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_tables(*rig.pipelines, r, textures.stored_table(k), stored.view());
    });
  }
  return textures;
}

}  // namespace

TEST_CASE(
    "Fused DistilDRBA: the input of a block follows the CPU reference, whatever the slots of the images",
    "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  constexpr int full_h = 64;
  constexpr int full_w = 128;
  REQUIRE(kernels::drba_fused_size_valid(full_h, full_w));
  kernels::ref::DrbaFusedState state = random_state(full_h, full_w, 20261213);
  for (unsigned first = 0; first < 3; ++first) {
    state.instant = first == 1 ? 0.75 : 0.25;  // the last image, or the first one, is warped
    const DrbaTextures textures = textures_of(rig, state, first);
    const std::array<Buffer, 2> pairs = pairs_of(rig, state);
    for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
      const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, full_h, full_w);
      const auto plane = static_cast<std::size_t>(x.height * x.width);
      const auto stride = static_cast<std::size_t>(drba_moving_channels(k));
      const Buffer x_fixed = upload_half(rig, std::vector<double>(48 * plane, 7.0));
      const Buffer x_moving = upload_half(rig, std::vector<double>(stride * plane, 7.0));
      const DrbaInput input{.fixed = x_fixed.view(), .moving = x_moving.view()};
      const auto glue = [&](bool cold) {
        run_recorded(rig, [&](Recorder& r) {
          if (k == 0)
            return record_drba_fused_entry(*rig.pipelines, r, textures, first, cold,
                                           std::array{pairs[0].view(), pairs[1].view()}, input);
          return record_drba_fused_glue(*rig.pipelines, r, textures, k, first, cold, pairs[0].view(), input);
        });
      };
      // Another instant of the same images does not write the fixed channels.
      glue(false);
      CHECK(std::ranges::all_of(download_half(rig, x_fixed, 48 * plane), [](double v) { return v == 7.0; }));
      glue(true);
      const std::vector<double> fixed = download_half(rig, x_fixed, 48 * plane);
      const std::vector<double> moving = download_half(rig, x_moving, stride * plane);
      const std::vector<double> want = kernels::ref::drba_fused_block_input(state, k);
      std::vector<double> got(want.size());
      for (std::size_t c = 0; c < static_cast<std::size_t>(x.channels); ++c)
        for (std::size_t i = 0; i < plane; ++i) {
          // X_0 in planes, the others by pixels.
          if (k == 0)
            got[c * plane + i] = c < 48 ? fixed[c * plane + i] : moving[(c - 48) * plane + i];
          else
            got[c * plane + i] = c < 48 ? fixed[i * 48 + c] : moving[i * stride + c - 48];
        }
      double worst = 0.0;
      const double score = psnr_of(got, want, worst);
      INFO("X" << k << ", image 0 in slot " << first << ": PSNR " << score << " dB, maximal deviation "
               << worst);
      CHECK(score >= 55.0);
      bool zeros = true;
      for (std::size_t i = 0; k > 0 && i < plane; ++i)
        for (std::size_t c = 61; c < stride; ++c) zeros = zeros && moving[i * stride + c] == 0.0;
      CHECK(zeros);
    }
  }
}

TEST_CASE("Fused DistilDRBA: the block 2 tail made by the projection follows the ConvTranspose in double",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("device without cooperative matrices");
  // F of 9 × 37: the last tile of 16 columns and the one of two rows overflow.
  constexpr int h = 9;
  constexpr int w = 37;
  constexpr int ci = 96;
  constexpr int co = kernels::kDrbaFusedReadChannels;
  std::mt19937 rng(20261215);
  std::uniform_real_distribution<double> value(-1.0, 1.0);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  net::ConvTail tail{.in_channels = ci, .out_channels = co};
  for (int i = 0; i < ci * co * 16; ++i) tail.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < co; ++i) tail.bias.push_back(static_cast<float>(half_of(small(rng))));
  const TakenWeights matrix = uploaded(rig, rife_fused_tail_matrix(tail), ci);
  std::vector<double> f(static_cast<std::size_t>(h * w * ci));
  for (double& v : f) v = half_of(value(rng));
  const Buffer feature = upload_half(rig, f);
  // Of the 52 planes of a whole Y_2, the projection only writes the first 20, and nothing beyond.
  const auto plane = static_cast<std::size_t>(4 * h * w);
  const Buffer y = upload_half(rig, std::vector<double>(52 * plane, 7.0));
  run_recorded(rig, [&](Recorder& r) {
    return record_drba_fused_project_matrix(*rig.pipelines, r, h, w, feature.view(), matrix, y.view(),
                                            subgroup);
  });
  const std::vector<double> all = download_half(rig, y, 52 * plane);
  const std::vector<double> got(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(co * plane));
  double worst = 0.0;
  const double score = psnr_of(got, conv_transpose_of(tail, f, h, w), worst);
  INFO("PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  CHECK(std::all_of(all.begin() + static_cast<std::ptrdiff_t>(co * plane), all.end(),
                    [](double v) { return v == 7.0; }));
}

TEST_CASE("Fused DistilDRBA: the block 2 head made by the glue follows the reference and the Conv in double",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("device without cooperative matrices");
  // A full image of 192 × 320 (reduction 4): X_2 of 48 × 80, the head's output of 24 × 40, whose last tile of
  // 16 columns and the one of 7 rows overflow.
  constexpr int full_h = 192;
  constexpr int full_w = 320;
  REQUIRE(kernels::drba_fused_size_valid(full_h, full_w));
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(2, full_h, full_w);
  kernels::ref::DrbaFusedState state = random_state(full_h, full_w, 20261214);
  std::mt19937 rng(20261216);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  net::ConvHead head{.out_channels = 48, .in_channels = kernels::kDrbaFusedNextChannels, .alpha = 0.2F};
  for (int i = 0; i < 48 * head.in_channels * 9; ++i)
    head.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < 48; ++i) head.bias.push_back(static_cast<float>(half_of(small(rng))));
  const TakenWeights matrix = uploaded(rig, drba_glue_conv_matrix(head), 48);
  const int oh = x.height / 2;
  const int ow = x.width / 2;
  const Buffer cache = require_value(
      Buffer::create(*rig.context, *rig.memory,
                     static_cast<VkDeviceSize>(oh * drba_glue_conv_cache_width(ow) * 48) * sizeof(float),
                     MemoryUse::Device));
  const Buffer out = upload_half(rig, std::vector<double>(static_cast<std::size_t>(oh * ow * 48), 0.0));

  // One instant: the reference gives X_2, the Conv in double the expected head; the matrix glue computes it,
  // fixed sums computed (cold) or read again.
  const auto instant = [&](double tau, const DrbaTextures& textures, unsigned first, bool cold,
                           const char* what) {
    state.instant = tau / 2.0;
    const std::vector<double> want =
        head_conv_of(head, kernels::ref::drba_fused_block_input(state, 2), x.height, x.width);
    const std::array<Buffer, 2> pairs = pairs_of(rig, state);
    run_recorded(rig, [&](Recorder& r) {
      return record_drba_fused_glue_conv_matrix(*rig.pipelines, r, textures, first, cold, pairs[0].view(),
                                                cache.view(), matrix, out.view(), subgroup);
    });
    const std::vector<double> got = download_half(rig, out, want.size());
    double worst = 0.0;
    const double score = psnr_of(got, want, worst);
    INFO(what << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    return got;
  };
  const DrbaTextures at_0 = textures_of(rig, state, 0);
  const DrbaTextures at_1 = textures_of(rig, state, 1);
  const DrbaTextures at_2 = textures_of(rig, state, 2);
  const std::vector<double> before = instant(0.5, at_0, 0, true, "tau 0.5, fixed sums computed");
  // The same inputs, sums read again, then the images in other slots: to the bit.
  CHECK(instant(0.5, at_0, 0, false, "tau 0.5, fixed sums read back") == before);
  CHECK(instant(0.5, at_1, 1, true, "tau 0.5, image 0 in slot 1") == before);
  CHECK(instant(0.5, at_2, 2, true, "tau 0.5, image 0 in slot 2") == before);
  // Another instant, on the other side (image 2): only the fixed sums are taken back.
  instant(1.25, at_2, 2, false, "tau 1.25, fixed sums read back");
}

}  // namespace kirari::gpu::vk::test
