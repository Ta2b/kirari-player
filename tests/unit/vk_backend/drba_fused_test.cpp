// Fused DistilDRBA in the Vulkan backend: the input of each block (drba_fused_entry.comp,
// drba_fused_glue.comp) against the CPU reference (kernels/ref/drba_fused.h), whatever the slots of the
// images, from the textures that the engine's kernels fill: the images reduced, their encodings, what the
// blocks find. Then, on cooperative matrices, the head of block 2 computed by the glue
// (drba_fused_glue_conv_matrix.comp) against the reference followed by the Conv in double, and its fixed sums
// read again at another instant of the same images. Without cooperative matrices (lavapipe), this is skipped;
// under Mesa's shims, it compiles the kernel for the machine code audit. The glues of the three blocks by
// teams (nets/drba/glue.h), likewise, and the end of the network (nets/drba/end.h), from the features of
// block 2 or from its output: lavapipe emulates their matrices.
#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "fused_rig.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/drba/end.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/backend/nets/drba/glue.h"
#include "gpu/vulkan/backend/nets/drba/held.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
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
                                      require_value(images.view(2 * n * image, 2 * image)),
                                      {.width = state.width, .height = state.height}, got.view());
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
            return record_drba_fused_entry(*rig.pipelines, r, textures, first, cold, pairs[0].view(), input);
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

namespace {

// The planes that the end reads, of h × w, as block 2 stores them (net/head_split.h, output_by_phase): for
// each pixel of F, by pixel of Y, by phase of the DepthToSpace, by value.
std::vector<double> phases_of_read(const std::vector<double>& planes, int h, int w) {
  const auto plane = static_cast<std::size_t>(h * w);
  std::vector<double> out(static_cast<std::size_t>(kernels::kDrbaFusedReadChannels) * plane);
  constexpr std::size_t kValues = kernels::kDrbaFusedReadChannels / 4;
  const auto wide = static_cast<std::size_t>(w);
  for (std::size_t i = 0; i < plane; ++i) {
    const std::size_t y = i / wide, x = i % wide;
    const std::size_t of_f = ((y / 2 * (wide / 2)) + (x / 2)) * 16 * kValues;
    const std::size_t pixel = (2 * (y % 2)) + (x % 2);
    for (std::size_t phase = 0; phase < 4; ++phase)
      for (std::size_t c = 0; c < kValues; ++c)
        out[of_f + (((pixel * 4) + phase) * kValues) + c] = planes[(((4 * c) + phase) * plane) + i];
  }
  return out;
}

void check_end(const char* what, const std::vector<double>& got, const std::vector<double>& want) {
  double worst = 0.0;
  const double score = psnr_of(got, want, worst);
  INFO(what << ": PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 60.0);
}

// The motion and the image that the kernels make of what block 2 found.
void check_finish(NetRig& rig, const kernels::ref::DrbaFusedState& state, const DrbaFound& found) {
  const auto pixels = static_cast<std::size_t>(state.height * state.width);
  const kernels::ref::DrbaFusedMotion motion = kernels::ref::drba_fused_motion(state);
  // What follows an output is left as it was.
  const auto target = [&](std::size_t planes) {
    return upload_half(rig, std::vector<double>((planes * pixels) + 64, 7.0));
  };
  const auto written = [&](const Buffer& buffer, std::size_t planes) {
    std::vector<double> all = download_half(rig, buffer, (planes * pixels) + 64);
    const auto end = all.begin() + static_cast<std::ptrdiff_t>(planes * pixels);
    CHECK(std::all_of(end, all.end(), [](double v) { return v == 7.0; }));
    all.erase(end, all.end());
    return all;
  };
  const Buffer flow = target(4), mask = target(1), image = target(3);
  const std::array<Buffer, 2> pairs = pairs_of(rig, state);
  run_recorded(rig, [&](Recorder& r) {
    return record_drba_fused_motion(*rig.pipelines, r, state.height, state.width, found, flow.view(),
                                    mask.view());
  });
  run_recorded(rig, [&](Recorder& r) {
    return record_drba_fused_image(*rig.pipelines, r, state.height, state.width, found, pairs[0].view(),
                                   pairs[1].view(), image.view());
  });
  check_end("the flow", written(flow, 4), motion.flow);
  check_end("the mask", written(mask, 1), motion.mask);
  check_end("the image", written(image, 3), kernels::ref::drba_fused_image(state, motion));
}

}  // namespace

TEST_CASE("Fused DistilDRBA: the end of the network follows the ConvTranspose and the reference",
          "[vk_backend][drba_fused][drba_end][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // Block 2 as its body leaves it, of 4 × 8 points, then of 9 × 37: strips of sixteen corners.
  const auto [h, w] = GENERATE(std::pair{4, 8}, std::pair{12, 36});
  constexpr int ci = 96;
  constexpr int co = kernels::kDrbaFusedReadChannels;
  std::mt19937 rng(20261215U + static_cast<std::uint32_t>(h));
  std::uniform_real_distribution<double> value(-1.0, 1.0);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  net::ConvTail tail{.in_channels = ci, .out_channels = co, .weights = {}, .bias = {}};
  for (int i = 0; i < ci * co * 16; ++i) tail.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < co; ++i) tail.bias.push_back(static_cast<float>(half_of(small(rng))));
  std::vector<double> f(static_cast<std::size_t>(h * w * ci));
  for (double& v : f) v = half_of(value(rng));
  const Buffer feature = upload_half(rig, f);
  kernels::ref::DrbaFusedState state = random_state(16 * h, 16 * w, 20261226U);
  state.instant = h == 4 ? 0.25 : 0.625;
  // Only the first planes of Y_2, the flow and the mask, are read.
  std::vector<double> y = conv_transpose_of(tail, f, h, w);
  y.resize(y.size() / co * kernels::kDrbaFusedOutChannels);
  state.y.push_back(std::move(y));

  const auto points = static_cast<std::size_t>(16 * h * w);
  for (const net::MatrixForm form : matrix_forms(rig))
    for (const std::uint32_t groups : {1U, 7U}) {
      const RifeEndCut cut{.shares = 5, .groups = groups, .weights_columns = groups == 7, .form = form};
      INFO(std::string(form_name(form)) << ", " << groups << " groups");
      const TakenWeights weights = uploaded(rig, rife_end_weights(tail, true, cut.weights_columns), ci);
      const Buffer flows = half_buffer(rig, 4 * points), masks = half_buffer(rig, points);
      const DrbaFound found{.flows = flows.view(), .masks = masks.view()};
      run_recorded(rig, [&](Recorder& r) {
        return record_drba_fused_found_matrix(*rig.pipelines, r, state.height, state.width, feature.view(),
                                              weights, found, cut);
      });
      check_finish(rig, state, found);
    }

  // As the block stores it without matrices: the twenty planes by phase, eighty values of each pixel of F.
  const std::vector<double> stored = halves_of(phases_of_read(state.y.back(), 2 * h, 2 * w));
  const Buffer phases = upload_half(rig, stored);
  INFO("from Y by phase");
  check_finish(rig, state, {.flows = phases.view(), .masks = phases.view(), .phases = true});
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

namespace {

// A glue in two parts of block k, on a trio whose image 0 is in slot first, against the reference followed by
// the Conv in double: the sums of the images once, then two instants, one on each side of the middle image.
// make: the weights of a part of a head; sums: the bytes that are kept for so many outputs; record(recorder,
// part, buffers, weights).
template <class Make, class Sums, class Record>
void check_glue(NetRig& rig, kernels::ref::DrbaFusedState& state, int k, const Make& make, const Sums& bytes,
                const Record& record) {
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, state.height, state.width);
  const int channels = std::array{96, 64, 48}.at(static_cast<std::size_t>(k));  // those of the model
  std::mt19937 rng(20261225U + static_cast<std::uint32_t>(k));
  const net::ConvHead head = random_conv(x.channels, channels, 0.2F, rng);
  const TakenWeights images = uploaded(rig, make(head, DrbaGluePart::Images), channels);
  const TakenWeights instant = uploaded(rig, make(head, DrbaGluePart::Instant), channels);
  const auto points = static_cast<std::size_t>(x.height / 2 * (x.width / 2) * channels);
  const std::int64_t sums = bytes(channels);
  const Buffer kept = half_buffer(rig, static_cast<std::size_t>(sums) / 2);
  // What follows the output is left as it was.
  const Buffer out = upload_half(rig, std::vector<double>(points + 64, 7.0));
  const auto run = [&](DrbaGluePart part, const BufferView& pair01) {
    run_recorded(rig, [&](Recorder& r) {
      return record(r, part, DrbaGlueBuffers{.kept = kept.view(), .pair01 = pair01, .head = out.view()},
                    part == DrbaGluePart::Images ? images : instant);
    });
  };
  run(DrbaGluePart::Images, {});
  for (const double tau : {0.5, 1.25}) {
    state.instant = tau / 2.0;
    const std::array<Buffer, 2> pairs = pairs_of(rig, state);
    run(DrbaGluePart::Instant, pairs[0].view());
    std::vector<double> got = download_half(rig, out, points + 64);
    CHECK(std::all_of(got.begin() + static_cast<std::ptrdiff_t>(points), got.end(),
                      [](double v) { return v == 7.0; }));
    got.resize(points);
    double worst = 0.0;
    const double score = psnr_of(
        got, head_conv_of(head, kernels::ref::drba_fused_block_input(state, k), x.height, x.width), worst);
    INFO("block " << k << " of " << state.width << "x" << state.height << ", tau " << tau << ": PSNR "
                  << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
}

void check_teams(NetRig& rig, kernels::ref::DrbaFusedState& state, const DrbaTextures& textures,
                 unsigned first, int k, const DrbaGlueCut& cut) {
  INFO("slot " << first << ", " << cut.feeders << " feeders, " << cut.groups << " groups, "
               << std::string(form_name(cut.form)));
  check_glue(
      rig, state, k,
      [](const net::ConvHead& head, DrbaGluePart part) { return drba_glue_weights(head, part); },
      [&](int channels) { return drba_glue_kept_bytes(k, state.height, state.width, channels); },
      [&](Recorder& r, DrbaGluePart part, const DrbaGlueBuffers& buffers, const TakenWeights& weights) {
        return record_drba_fused_glue_teams(*rig.pipelines, r, textures, k, part, first, buffers, weights,
                                            cut);
      });
}

}  // namespace

TEST_CASE("Fused DistilDRBA: the glue that holds its weights follows the reference and the Conv in double",
          "[vk_backend][drba_fused][drba_held][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.context->caps().subgroup_shuffle) SKIP("device without subgroup shuffles");
  constexpr int k = kernels::kDrbaFusedBlocks - 1;
  struct Size {
    int height, width;
    std::uint32_t groups;
  };
  // Outputs narrower than a strip, or whose last strip is not whole, or more groups than rows.
  const std::array sizes{Size{64, 128, 1}, Size{192, 320, 7}, Size{128, 512, 300}};
  for (unsigned first = 0; const Size& size : sizes) {
    kernels::ref::DrbaFusedState state = random_state(size.height, size.width, 20261229U + first);
    const DrbaTextures textures = textures_of(rig, state, first);
    const DrbaHeldGlueCut cut{.groups = size.groups};
    INFO("slot " << first << ", " << cut.groups << " groups");
    check_glue(
        rig, state, k,
        [&](const net::ConvHead& head, DrbaGluePart part) { return drba_held_glue_weights(head, part, cut); },
        [&](int channels) {
          const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, state.height, state.width);
          return std::int64_t{2} * channels * (x.height / 2) * (x.width / 2);
        },
        [&](Recorder& r, DrbaGluePart part, const DrbaGlueBuffers& buffers, const TakenWeights& weights) {
          return record_drba_fused_glue_held(*rig.pipelines, r, textures, part, first, buffers, weights, cut);
        });
    ++first;
  }
}

TEST_CASE("Fused DistilDRBA: the glues by teams follow the reference and the Conv in double",
          "[vk_backend][drba_fused][drba_teams][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const bool lanes = profile_device(*rig.context).matrix_lanes;
  struct Size {
    int height, width;
    std::uint32_t groups;
  };
  // Outputs narrower than a strip, or whose last strip has one column, or more groups than rows.
  const std::array sizes{Size{64, 128, 1}, Size{192, 320, 7}, Size{128, 512, 300}};
  for (unsigned first = 0; const Size& size : sizes) {
    kernels::ref::DrbaFusedState state = random_state(size.height, size.width, 20261225U + first);
    const DrbaTextures textures = textures_of(rig, state, first);
    for (const net::MatrixForm form : matrix_forms(rig)) {
      // A card that multiplies by eight does so because its whole products can go wrong (net/matrix_form.h).
      const bool trusted = form != net::MatrixForm::Whole || !rig.target.matrix_by_eight;
      if (form != net::MatrixForm::Emulated && !(lanes && trusted)) continue;
      for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k)
        for (const std::uint32_t feeders : {1U, 2U})
          check_teams(rig, state, textures, first, k,
                      {.feeders = feeders, .groups = size.groups, .form = form});
    }
    ++first;
  }
}

TEST_CASE("Fused DistilDRBA: what a device makes of the ends of the blocks",
          "[vk_backend][drba_fused][no_device]") {
  net::Target target{
      .f16_storage = true, .f16_math = true, .max_shared_memory = 49152, .max_workgroup_invocations = 1024};
  CHECK(drba_ends(target) == DrbaEnds::Pieces);
  target.matrix_lanes = true;
  CHECK(drba_glue_teams(target));
  target.max_shared_memory = 16384;
  CHECK_FALSE(drba_glue_teams(target));
  // The layers that the kernel does not know.
  std::mt19937 rng(1);
  for (const int inputs : {kernels::kDrbaFusedFirstChannels, kernels::kDrbaFusedNextChannels})
    CHECK(drba_glue_weights(random_conv(inputs, 48, 0.2F, rng), DrbaGluePart::Instant));
  CHECK_FALSE(drba_glue_weights(random_conv(57, 48, 0.2F, rng), DrbaGluePart::Images));
  CHECK_FALSE(drba_glue_weights(random_conv(109, 40, 0.2F, rng), DrbaGluePart::Images));
  CHECK_FALSE(drba_glue_weights(random_conv(109, 48, 1.5F, rng), DrbaGluePart::Images));
  // The key names it, with as many pieces as it leaves.
  const std::array pieces{std::pair{DrbaEnds::Pieces, 7U}, std::pair{DrbaEnds::Matrices, 6U},
                          std::pair{DrbaEnds::Teams, 3U}, std::pair{DrbaEnds::Held, 6U}};
  for (const auto& [ends, count] : pieces) {
    DrbaFusedKey key{
        .height = 1088, .width = 1920, .artifacts = std::vector<std::string>(count, "C:/a"), .ends = ends};
    CHECK(drba_fused_artifact_key_parse(drba_fused_artifact_key(key)) == key);
    key.artifacts.emplace_back("C:/b");
    CHECK_FALSE(drba_fused_artifact_key_parse(drba_fused_artifact_key(key)));
  }
}

}  // namespace kirari::gpu::vk::test
