// Fused RIFE (kernels/spec/rife_fused.h) in the Vulkan backend: the GLSL glue kernels against the CPU
// reference in double (kernels/ref/rife_fused.h), on random data, for the two splits of the catalogue (4.25:
// 8, 8, 4, 2, 1; 4.22 lite: 8, 4, 2, 1); and the engine's artifact key. The glues sample colours on ten bits
// at weights in 256ths: on noise, the worst there is for both, the inputs of the blocks stay above 77 dB
// under lavapipe.
#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../vk_compute/storage_image.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/rife/glue.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk::test {
namespace {

// What a block found (Z: the DepthToSpace of its Y, 52 planes of h × w), its 13 channels pixel by pixel.
std::vector<double> z_of(const std::vector<double>& planes, int h, int w) {
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::vector<double> out;
  out.reserve(52 * plane);
  for (int zy = 0; zy < 2 * h; ++zy) {
    for (int zx = 0; zx < 2 * w; ++zx) {
      const auto phase = static_cast<std::size_t>((2 * (zy & 1)) + (zx & 1));
      const auto pixel =
          static_cast<std::size_t>(zy >> 1) * static_cast<std::size_t>(w) + static_cast<std::size_t>(zx >> 1);
      for (std::size_t c = 0; c < 13; ++c) out.push_back(planes[(4 * c + phase) * plane + pixel]);
    }
  }
  return out;
}

// The same, read in a table (nets/rife/textures.h).
std::vector<double> read_table(NetRig& rig, const RifeTextures& textures, int table) {
  constexpr std::array<std::size_t, 4> kHalves{4, 4, 4, 2};  // per texel of each image
  const std::uint32_t scale = 8U >> static_cast<unsigned>(table);
  const std::uint32_t width = static_cast<std::uint32_t>(textures.width()) / scale;
  const std::uint32_t height = static_cast<std::uint32_t>(textures.height()) / scale;
  const std::size_t pixels = std::size_t{width} * height;
  std::vector<double> out(13 * pixels);
  std::size_t channel = 0;
  for (std::size_t i = 0; i < kHalves.size(); ++i) {
    const VkImage image = textures.set().image(4 + (4 * static_cast<std::size_t>(table)) + i);
    const std::vector<std::byte> bytes =
        require_value(read_image(*rig.context, *rig.memory, image, width, height, 2 * kHalves[i]));
    for (std::size_t c = 0; c < kHalves[i] && channel < 13; ++c, ++channel) {
      for (std::size_t p = 0; p < pixels; ++p) {
        std::uint16_t half = 0;
        std::memcpy(&half, bytes.data() + (((p * kHalves[i]) + c) * 2), 2);
        out[(13 * p) + channel] = static_cast<double>(kernels::ref::half_to_float(half));
      }
    }
  }
  return out;
}

kernels::ref::RifeFusedState random_state(const kernels::RifeFusedPlan& plan, int h, int w,
                                          std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> signed_unit(-1.0, 1.0);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  kernels::ref::RifeFusedState state{.plan = plan, .height = h, .width = w};
  state.input.assign(11 * area, 0.0);
  for (std::size_t i = 0; i < 6 * area; ++i) state.input[i] = unit(rng);
  for (std::size_t i = 0; i < area; ++i) state.input[6 * area + i] = 0.5;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t i =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
      state.input[7 * area + i] = kernels::rife_mesh(x, w);
      state.input[8 * area + i] = kernels::rife_mesh(y, h);
      state.input[9 * area + i] = kernels::rife_mesh_step(w);
      state.input[10 * area + i] = kernels::rife_mesh_step(h);
    }
  }
  state.input = halves_of(state.input);
  state.encode.resize(8 * area);
  for (double& v : state.encode) v = signed_unit(rng);
  state.encode = halves_of(state.encode);
  for (int k = 0; k < plan.blocks; ++k) {
    std::vector<double> values(static_cast<std::size_t>(kernels::rife_fused_y(plan, k, h, w).elements()));
    for (double& v : values) v = 0.6 * signed_unit(rng);  // flows of a few pixels once multiplied by d
    state.y.push_back(halves_of(values));
  }
  return state;
}

// Cuts of the end of a block (nets/rife/ends.h) that reach each of its loops: a tile of outputs by subgroup,
// several, two subgroups for one; one group, more groups than rows, the device's own.
std::vector<RifeEndCut> end_cuts(NetRig& rig, int channels, bool motion) {
  std::vector<RifeEndCut> cuts;
  for (const net::MatrixForm form : matrix_forms(rig)) {
    for (RifeEndCut cut :
         {RifeEndCut{.outs = 1, .split = 1, .shares = 2, .groups = 1, .weights_columns = false},
          RifeEndCut{.outs = 3, .split = 1, .shares = 1, .groups = 7, .weights_columns = true},
          RifeEndCut{.outs = 2, .split = 2, .shares = 2, .groups = 500, .weights_columns = false},
          rife_end_cut(rig.target, channels, motion)}) {
      cut.form = form;
      cuts.push_back(cut);
    }
  }
  return cuts;
}

std::string name_of(const RifeEndCut& cut) {
  return std::format("{}, {} tiles by subgroup, split {}, {} shares, {} groups", form_name(cut.form),
                     cut.outs, cut.split, cut.shares, cut.groups);
}

// The end of the motion variant by matrices (rife_fused_motion_matrix) against the flow and the mask of the
// reference.
void compare_motion_ends(NetRig& rig, const RifeTextures& textures, const net::ConvTail& tail,
                         const Buffer& feature, const std::vector<double>& flow,
                         const std::vector<double>& mask) {
  const Buffer got_flow = half_buffer(rig, flow.size());
  const Buffer got_mask = half_buffer(rig, mask.size());
  for (const RifeEndCut& cut : end_cuts(rig, tail.in_channels, true)) {
    const TakenWeights weights =
        uploaded(rig, rife_end_weights(tail, true, cut.weights_columns), tail.in_channels);
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_motion_matrix(*rig.pipelines, r, textures, feature.view(), weights,
                                             got_flow.view(), got_mask.view(), cut);
    });
    double worst = 0.0;
    double score = psnr_of(download_half(rig, got_flow, flow.size()), flow, worst);
    INFO("end by matrices, " << name_of(cut) << ", flow: PSNR " << score << " dB, maximal deviation "
                             << worst);
    CHECK(score >= 55.0);
    score = psnr_of(download_half(rig, got_mask, mask.size()), mask, worst);
    INFO("mask: PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
}

// The device as one whose registers hold the weights of the last block (nets/rife/held.h).
net::Target holding(const NetRig& rig) {
  net::Target target = rig.target;
  target.resident = target.nvidia_tiles = true;
  return target;
}

// The end that keeps the weights of the final ConvTranspose in registers (rife_fused_finish_held), against
// the end on Y: one group, several, more groups than rows, and those of the device.
void compare_held_end(NetRig& rig, const Buffer& input, const RifeTextures& textures, const Buffer& feature,
                      const net::ConvTail& tail, bool motion, const std::vector<double>& wanted,
                      const std::vector<double>& wanted_mask) {
  if (!rig.target.f16_math || !rig.context->caps().subgroup_shuffle || !rig.target.matrix_lanes) return;
  const std::optional<RifeHeldEndCut> own = rife_held_end_cut(holding(rig), tail.in_channels);
  REQUIRE(own);
  const TakenWeights weights = uploaded(rig, rife_held_end_weights(tail), tail.in_channels);
  const Buffer first = half_buffer(rig, wanted.size());
  const Buffer mask = half_buffer(rig, wanted_mask.size());
  const RifeEnd end{.motion = motion, .first = first.view(), .mask = mask.view()};
  for (const std::uint32_t groups : {1U, 7U, 2000U, own->end}) {
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_finish_held(*rig.pipelines, r, input.view(), textures, feature.view(), weights,
                                           end, {.fours = 0, .fives = 0, .end = groups});
    });
    double worst = 0.0;
    double score = psnr_of(download_half(rig, first, wanted.size()), wanted, worst);
    INFO("held end, " << groups << " groups, " << (motion ? "flow" : "frame") << ": PSNR " << score
                      << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    if (!motion) continue;
    score = psnr_of(download_half(rig, mask, wanted_mask.size()), wanted_mask, worst);
    INFO("mask: PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
}

// The end fused with the final ConvTranspose (rife_fused_finish_conv): on F and random weights, against the
// end on Y computed in double from the same, rounded to FP16 (its 20 channels). textures: the flows of the
// blocks before the last one.
void compare_finish_conv(NetRig& rig, const Buffer& input, const RifeTextures& textures, std::mt19937& rng) {
  const int h = textures.height();
  const int w = textures.width();
  std::uniform_real_distribution<double> small(-0.2, 0.2);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const Buffer image = half_buffer(rig, 3 * area);
  const Buffer flow = half_buffer(rig, 4 * area);
  const Buffer mask = half_buffer(rig, area);
  double worst = 0.0;
  double score = 0.0;
  constexpr int kF = 32;
  const int fh = h / 4;
  const int fw = w / 4;
  net::ConvTail tail{.in_channels = kF, .out_channels = kRifeLastYChannels};
  for (int i = 0; i < kF * kRifeLastYChannels * 16; ++i)
    tail.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < kRifeLastYChannels; ++i) tail.bias.push_back(static_cast<float>(half_of(small(rng))));
  std::vector<double> feature(static_cast<std::size_t>(kF * fh * fw));
  for (double& v : feature) v = half_of(small(rng) * 5.0);
  const int yh = h / 2;
  const int yw = w / 2;
  std::vector<double> y_tail(static_cast<std::size_t>(kRifeLastYChannels * yh * yw));
  for (int o = 0; o < kRifeLastYChannels; ++o) {
    for (int yy = 0; yy < yh; ++yy) {
      for (int yx = 0; yx < yw; ++yx) {
        double sum = tail.bias[static_cast<std::size_t>(o)];
        for (int ky = 0; ky < 4; ++ky) {
          for (int kx = 0; kx < 4; ++kx) {
            // yy = 2·iy - 1 + ky
            if ((yy + 1 - ky) % 2 != 0 || (yx + 1 - kx) % 2 != 0) continue;
            const int iy = (yy + 1 - ky) / 2;
            const int ix = (yx + 1 - kx) / 2;
            if (yy + 1 - ky < 0 || yx + 1 - kx < 0 || iy >= fh || ix >= fw) continue;
            for (int c = 0; c < kF; ++c)
              sum +=
                  tail.weights[static_cast<std::size_t>(((c * kRifeLastYChannels + o) * 4 + ky) * 4 + kx)] *
                  feature[static_cast<std::size_t>((c * fh + iy) * fw + ix)];
          }
        }
        y_tail[static_cast<std::size_t>((o * yh + yy) * yw + yx)] = sum;
      }
    }
  }
  // F stored in Nhwc16, as the last block's piece writes it (nhwc_output).
  std::vector<double> feature_hwc(feature.size());
  for (int c = 0; c < kF; ++c) {
    for (int i = 0; i < fh * fw; ++i)
      feature_hwc[static_cast<std::size_t>(i * kF + c)] = feature[static_cast<std::size_t>(c * fh * fw + i)];
  }
  const Buffer feature_buffer = upload_half(rig, feature_hwc);
  const Buffer y_buffer = upload_half(rig, y_tail);
  const TakenWeights classes = uploaded(rig, rife_fused_tail_params(tail), kF);
  const Buffer fused_flow = half_buffer(rig, 4 * area);
  const Buffer fused_mask = half_buffer(rig, area);
  const TakenWeights matrix = uploaded(rig, rife_fused_tail_matrix(tail), kF);
  for (const bool motion : {true, false}) {
    const Buffer& first = motion ? flow : image;
    const Buffer& fused_first = motion ? fused_flow : image;
    const RifeEnd end{.motion = motion, .first = first.view(), .mask = mask.view()};
    const RifeEnd fused_end{.motion = motion, .first = fused_first.view(), .mask = fused_mask.view()};
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_buffer.view(), end);
    });
    const std::size_t count = (motion ? 4 : 3) * area;
    const std::vector<double> wanted = download_half(rig, first, count);
    const std::vector<double> wanted_mask = download_half(rig, mask, area);
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_finish_conv(*rig.pipelines, r, input.view(), textures, feature_buffer.view(),
                                           classes, fused_end);
    });
    score = psnr_of(download_half(rig, fused_first, count), wanted, worst);
    INFO("fused end, " << (motion ? "flow" : "frame") << ": PSNR " << score << " dB, maximal deviation "
                       << worst);
    CHECK(score >= 55.0);
    if (motion) {
      score = psnr_of(download_half(rig, fused_mask, area), wanted_mask, worst);
      INFO("fused end, mask: PSNR " << score << " dB, maximal deviation " << worst);
      CHECK(score >= 55.0);
    }
    compare_held_end(rig, input, textures, feature_buffer, tail, motion, wanted, wanted_mask);
    if (motion) {
      compare_motion_ends(rig, textures, tail, feature_buffer, wanted, wanted_mask);
      continue;
    }
    // The frame on cooperative matrices, on a device that has them (not lavapipe).
    const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
    if (!rig.target.matrix_units || subgroup == 0) continue;
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_finish_matrix(*rig.pipelines, r, input.view(), textures, feature_buffer.view(),
                                             matrix, fused_end, subgroup);
    });
    score = psnr_of(download_half(rig, fused_first, count), wanted, worst);
    INFO("end by matrices, frame: PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
}

// first: the slot of image A.
void compare_kernels(NetRig& rig, const kernels::RifeFusedPlan& plan, int h, int w, std::uint32_t seed,
                     std::uint32_t first) {
  REQUIRE(kernels::rife_fused_size_valid(plan, h, w));
  const kernels::ref::RifeFusedState state = random_state(plan, h, w, seed);
  const Buffer input = upload_half(rig, state.input);
  const Buffer encode = upload_half(rig, state.encode);
  // The images and their encodings into their slots, then what each block found into the tables, from its Y
  // stored by phase.
  const RifeTextures textures = require_value(RifeTextures::create(*rig.context, *rig.memory, h, w));
  const auto plane = static_cast<VkDeviceSize>(h) * static_cast<VkDeviceSize>(w) * 2;
  for (std::uint32_t image = 0; image < 2; ++image) {
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_pack(*rig.pipelines, r, textures, (first + image) % 2,
                                    require_value(input.view(3 * image * plane, 3 * plane)),
                                    require_value(encode.view(4 * image * plane, 4 * plane)));
    });
  }
  std::vector<Buffer> x;
  for (int k = 0; k < plan.blocks; ++k)
    x.push_back(half_buffer(rig, static_cast<std::size_t>(kernels::rife_fused_x(plan, k, h, w).elements())));
  const auto find = [&](int k) {
    const kernels::FusedDims dims = kernels::rife_fused_y(plan, k, h, w);
    const Buffer y =
        upload_half(rig, by_phase(state.y[static_cast<std::size_t>(k)], dims.height, dims.width));
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_tables(*rig.pipelines, r, textures.stored_table(plan, k), y.view());
    });
  };
  INFO("plan " << plan.reduce[0] << "…" << plan.blocks << " blocks, " << w << "x" << h << ", A in slot "
               << first);
  double worst = 0.0;
  std::mt19937 rng(seed + 7);
  std::uniform_real_distribution<double> small(-0.2, 0.2);
  const auto random_head = [&](int in, int out) {
    net::ConvHead head{.out_channels = out, .in_channels = in, .alpha = 0.2F};
    for (int i = 0; i < out * in * 9; ++i) head.weights.push_back(static_cast<float>(half_of(small(rng))));
    for (int i = 0; i < out; ++i) head.bias.push_back(static_cast<float>(half_of(small(rng))));
    return head;
  };
  // The input of block k and its first Conv in one launch by matrices.
  const auto check_glue = [&](int k) {
    const auto dims = kernels::rife_fused_x(plan, k, h, w);
    constexpr std::array kChannels{16, 32, 48, 64, 96};  // of 4.25, from the last block to the first
    const int channels = kChannels[static_cast<std::size_t>(plan.blocks - 1 - k)];
    const net::ConvHead head = random_head(dims.channels, channels);
    const std::vector<double> want =
        head_conv_of(head, kernels::ref::rife_fused_block_input(state, k), dims.height, dims.width);
    const Buffer out = half_buffer(rig, want.size());
    for (const net::MatrixForm form : matrix_forms(rig)) {
      EntryCut cut = rife_glue_cut(rig.target, k, channels);
      cut.form = form;
      for (const std::uint32_t groups : {1U, 7U, cut.groups}) {
        cut.groups = groups;
        cut.weights_columns = groups == 7;
        const TakenWeights weights = uploaded(rig, rife_glue_weights(head, cut.weights_columns), channels);
        run_recorded(rig, [&](Recorder& r) {
          return record_rife_fused_glue_matrix(*rig.pipelines, r, plan, k, input.view(), textures, first,
                                               weights, out.view(), cut);
        });
        const double score = psnr_of(download_half(rig, out, want.size()), want, worst);
        INFO("block " << k << ", glue by matrices, " << form_name(form) << ", " << groups << " groups: PSNR "
                      << score << " dB, maximal deviation " << worst);
        CHECK(score >= 55.0);
      }
    }
  };
  const auto check_block = [&](int k) {
    const auto dims = kernels::rife_fused_x(plan, k, h, w);
    const std::vector<double> got =
        download_half(rig, x[static_cast<std::size_t>(k)], static_cast<std::size_t>(dims.elements()));
    const double score = psnr_of(got, kernels::ref::rife_fused_block_input(state, k), worst);
    INFO("X" << k << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    check_glue(k);
  };
  run_recorded(rig, [&](Recorder& r) {
    return record_rife_fused_entry(*rig.pipelines, r, plan, input.view(), textures, first, x[0].view());
  });
  check_block(0);
  for (int k = 1; k < plan.blocks; ++k) {
    find(k - 1);
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_glue(*rig.pipelines, r, plan, k, input.view(), textures, first,
                                    x[static_cast<std::size_t>(k)].view());
    });
    check_block(k);
  }
  const kernels::ref::RifeFusedResult want = kernels::ref::rife_fused_finish(state);
  const auto last = static_cast<std::size_t>(plan.blocks - 1);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const Buffer y_last = upload_half(rig, state.y[last]);
  const Buffer image = half_buffer(rig, 3 * area);
  const Buffer flow = half_buffer(rig, 4 * area);
  const Buffer mask = half_buffer(rig, area);
  run_recorded(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_last.view(),
                                    {.first = image.view()});
  });
  double score = psnr_of(download_half(rig, image, want.image.size()), want.image, worst);
  INFO("frame: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  // The Catmull-Rom warp (RifeWarp, option): same flow, same mask, only the image changes.
  const kernels::ref::RifeFusedResult cubic =
      kernels::ref::rife_fused_finish(state, kernels::RifeWarp::CatmullRom);
  run_recorded(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_last.view(),
                                    {.warp = kernels::RifeWarp::CatmullRom, .first = image.view()});
  });
  score = psnr_of(download_half(rig, image, cubic.image.size()), cubic.image, worst);
  INFO("frame, Catmull-Rom warp: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  run_recorded(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_last.view(),
                                    {.motion = true, .first = flow.view(), .mask = mask.view()});
  });
  score = psnr_of(download_half(rig, flow, want.flow.size()), want.flow, worst);
  INFO("flow: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  score = psnr_of(download_half(rig, mask, want.mask.size()), want.mask, worst);
  INFO("mask: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);

  // The last block through the fused glue (rife_fused_glue_conv): its first Conv on X computed on the fly,
  // against the same Conv in double on the reference X.
  const int k = plan.blocks - 1;
  REQUIRE(rife_glue_conv_block(plan, k));
  const net::ConvHead head = random_head(28, 16);
  const TakenWeights taken = uploaded(rig, rife_glue_conv_params(head), 16);
  const int oh = h / 2;
  const int ow = w / 2;
  const Buffer conv = half_buffer(rig, static_cast<std::size_t>(16 * oh * ow));
  run_recorded(rig, [&](Recorder& r) {
    return record_rife_fused_glue_conv(*rig.pipelines, r, plan, k, input.view(), textures, first, taken,
                                       conv.view());
  });
  const std::vector<double> want_conv =
      head_conv_of(head, kernels::ref::rife_fused_block_input(state, k), h, w);
  score = psnr_of(download_half(rig, conv, want_conv.size()), want_conv, worst);
  INFO("fused glue, Conv: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  // The same with the weights of the Conv in registers, whose sums are in float16.
  for (const int channels : {16, 32}) {
    if (!rig.target.matrix_lanes) break;
    const std::optional<RifeHeldGlueCut> own = rife_held_glue_cut(holding(rig), channels);
    if (!rig.target.f16_math || !rig.context->caps().subgroup_shuffle || !own) continue;
    const net::ConvHead held = channels == 16 ? head : random_head(28, channels);
    const std::vector<double> wanted =
        head_conv_of(held, kernels::ref::rife_fused_block_input(state, k), h, w);
    const Buffer out = half_buffer(rig, wanted.size());
    for (const RifeHeldGlueCut& cut : {RifeHeldGlueCut{.rounds = 0, .groups = 1},
                                       {.rounds = 1, .groups = 7},
                                       {.rounds = 2, .groups = 2000},
                                       *own}) {
      const TakenWeights weights = uploaded(rig, rife_held_glue_weights(held, cut), channels);
      run_recorded(rig, [&](Recorder& r) {
        return record_rife_fused_glue_held(*rig.pipelines, r, plan, input.view(), textures, first, weights,
                                           out.view(), cut);
      });
      score = psnr_of(download_half(rig, out, wanted.size()), wanted, worst);
      INFO("held glue, " << channels << " outputs, " << cut.rounds << " rounds, " << cut.groups
                         << " groups: PSNR " << score << " dB, maximal deviation " << worst);
      CHECK(score >= 55.0);
    }
  }
  compare_finish_conv(rig, input, textures, rng);
}

}  // namespace

TEST_CASE("Fused RIFE: the Vulkan glue kernels follow the double-precision CPU reference",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kernels::RifeFusedPlan v425{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  const kernels::RifeFusedPlan v422{.blocks = 4, .reduce = {8, 4, 2, 1}};
  SECTION("4.25, 96x160") {
    compare_kernels(rig, v425, 96, 160, 1, 0);
  }
  SECTION("4.22 lite, 96x160") {
    compare_kernels(rig, v422, 96, 160, 2, 1);
  }
  // Y, twice F, stored per pixel of F (kRifeYHalves): a size the engine takes (rife_fused_size_valid), with
  // odd rows and columns of F at block 0.
  SECTION("4.25, non-square size and odd rows of blocks") {
    compare_kernels(rig, v425, 160, 224, 3, 1);
  }
  SECTION("4.22 lite, 64x128") {
    compare_kernels(rig, v422, 64, 128, 4, 0);
  }
}

// The last layer of a block, of ci inputs, on features of h × w, and what blocks 0 and 1 leave in the table
// that they share: the second adds its flow to that of the first, and leaves what it found in its place.
struct BlockEnd {
  net::ConvTail tail;
  Buffer feature;
  RifeTextures textures;
  std::array<std::vector<double>, 2> found;
};

BlockEnd block_end(NetRig& rig, int ci, int h, int w) {
  constexpr int co = kernels::kFusedOutChannels;
  std::mt19937 rng(static_cast<std::uint32_t>(20261215 + ci));
  std::uniform_real_distribution<double> value(-1.0, 1.0);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  net::ConvTail tail{.in_channels = ci, .out_channels = co};
  for (int i = 0; i < ci * co * 16; ++i) tail.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < co; ++i) tail.bias.push_back(static_cast<float>(half_of(small(rng))));
  std::vector<double> f(static_cast<std::size_t>(h * w * ci));
  for (double& v : f) v = half_of(value(rng));
  std::vector<double> found = z_of(conv_transpose_of(tail, f, h, w), 2 * h, 2 * w);
  std::vector<double> twice = found;
  for (std::size_t i = 0; i < twice.size(); ++i)
    if (i % 13 < 4) twice[i] *= 2.0;
  return {.tail = std::move(tail),
          .feature = upload_half(rig, f),
          .textures = require_value(RifeTextures::create(*rig.context, *rig.memory, 4 * h * 8, 4 * w * 8)),
          .found = {std::move(found), std::move(twice)}};
}

void check_block_end(NetRig& rig, const BlockEnd& end, const std::string& name,
                     const std::function<Done(Recorder&, const BlockTable&)>& record) {
  constexpr kernels::RifeFusedPlan kPlan{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  for (int k = 0; k < 2; ++k) {
    run_recorded(rig, [&](Recorder& r) { return record(r, end.textures.stored_table(kPlan, k)); });
    double worst = 0.0;
    const double score =
        psnr_of(read_table(rig, end.textures, 0), end.found[static_cast<std::size_t>(k)], worst);
    INFO("block " << k << ", " << end.tail.in_channels << " channels, " << name << ": PSNR " << score
                  << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
}

TEST_CASE("Fused RIFE: the end of a block by matrices follows the ConvTranspose in double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // F of 9 × 37: three strips of corners, the last one short; and of 5 × 16, whose second strip holds the
  // last corner alone.
  const int ci = GENERATE(64, 16);
  const auto [h, w] = GENERATE(std::pair{9, 37}, std::pair{5, 16});
  const BlockEnd end = block_end(rig, ci, h, w);
  for (const RifeEndCut& cut : end_cuts(rig, ci, false)) {
    const TakenWeights weights = uploaded(rig, rife_end_weights(end.tail, false, cut.weights_columns), ci);
    check_block_end(rig, end, name_of(cut), [&](Recorder& r, const BlockTable& table) {
      return record_rife_fused_tables_matrix(*rig.pipelines, r, table, end.feature.view(), weights, cut);
    });
  }
}

TEST_CASE("Fused RIFE: the end of a block that holds its weights follows the ConvTranspose in double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.matrix_lanes)
    SKIP("held-weight shaders require NVIDIA subgroup lane layout");
  if (!rig.target.f16_math || !rig.context->caps().subgroup_shuffle)
    SKIP("no packed halves, or no shuffle between the invocations of a subgroup");
  // A last strip that is short, or not; one group, several, more groups than rows.
  const int ci = GENERATE(64, 96, 128, 192);
  const auto [h, w] = GENERATE(std::pair{9, 14}, std::pair{5, 8});
  const std::optional<RifeHeldEndCut> own = rife_held_end_cut(holding(rig), ci);
  if (!own) SKIP(ci << " channels do not fit " << rig.context->caps().device_name);
  const BlockEnd end = block_end(rig, ci, h, w);
  const TakenWeights weights = uploaded(rig, rife_held_end_weights(end.tail), ci);
  for (const RifeHeldEndCut& cut :
       {RifeHeldEndCut{.fours = 2, .fives = 1}, RifeHeldEndCut{.fours = 14, .fives = 7},
        RifeHeldEndCut{.fours = 1000, .fives = 500}, *own})
    check_block_end(rig, end, std::format("{} and {} groups", cut.fours, cut.fives),
                    [&](Recorder& r, const BlockTable& table) {
                      return record_rife_fused_tables_held(*rig.pipelines, r, table, end.feature.view(),
                                                           weights, cut);
                    });
}

// The kernel for the other devices, on the same Y stored by phase.
TEST_CASE("Fused RIFE: what a block found reaches its table", "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  constexpr int h = 64;
  constexpr int w = 96;
  constexpr kernels::RifeFusedPlan kPlan{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  const kernels::ref::RifeFusedState state = random_state(kPlan, h, w, 11);
  const RifeTextures textures = require_value(RifeTextures::create(*rig.context, *rig.memory, h, w));
  std::vector<double> before;
  for (int k = 0; k < kPlan.blocks - 1; ++k) {
    INFO("block " << k);
    const std::vector<double>& y = state.y[static_cast<std::size_t>(k)];
    const kernels::FusedDims dims = kernels::rife_fused_y(kPlan, k, h, w);
    const Buffer stored = upload_half(rig, by_phase(y, dims.height, dims.width));
    const std::unique_ptr<Recording> recording = run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_tables(*rig.pipelines, r, textures.stored_table(kPlan, k), stored.view());
    });
    // Another lane waits for these images, not for all those of the device.
    CHECK(std::ranges::count(recording->writes(), textures.key()) == 1);
    CHECK(std::ranges::count(recording->writes(), Recording::kImageAccess) == 0);
    std::vector<double> want = z_of(y, dims.height, dims.width);
    if (rife_table_shared(kPlan, k)) {
      for (std::size_t i = 0; i < want.size(); ++i)
        if (i % 13 < 4) want[i] += before[i];
      want = halves_of(want);
    }
    const int table = rife_table(kPlan.reduce[static_cast<std::size_t>(k)]);
    CHECK(read_table(rig, textures, table) == want);
    before = std::move(want);
  }
}

// Nothing compares a glue with its FMA twin in playback: a chip outside the tables does not take the matrix
// ones, while its layers, which the autotuner checks, do.
TEST_CASE("Fused RIFE: the matrix glues are left to the listed families",
          "[vk_backend][rife_fused][no_device]") {
  net::Target target{.matrix_units = true, .matrix_first = true, .subgroup_min = 8, .subgroup_max = 64};
  CHECK(fused_glue_matrix_subgroup(target) == 32);
  target.matrix_first = false;
  CHECK(fused_glue_matrix_subgroup(target) == 0);
  target.matrix_first = true;
  target.subgroup_max = 16;
  CHECK(fused_glue_matrix_subgroup(target) == 0);
  CHECK(fused_glue_matrix_subgroup({.subgroup_min = 8, .subgroup_max = 64}) == 0);
}

TEST_CASE("Fused RIFE: the Vulkan artifact key reads back", "[vk_backend][rife_fused][no_device]") {
  const RifeFusedKey key{
      .height = 1088,
      .width = 1920,
      .motion = true,
      .plan = {.blocks = 4, .reduce = {8, 4, 2, 1}},
      .artifacts = {"C:/cache/vulkan/enc.ajpvk", "/c/b0.ajpvk", "/c/b1.ajpvk", "/c/b2.ajpvk", "/c/b3.ajpvk"}};
  const std::string text = rife_fused_artifact_key(key);
  CHECK(rife_fused_artifact_key_parse(text) == key);
  RifeFusedKey cubic = key;
  cubic.motion = false;
  cubic.warp = kernels::RifeWarp::CatmullRom;
  CHECK(rife_fused_artifact_key(cubic).find(":image-cubic:") != std::string::npos);
  CHECK(rife_fused_artifact_key_parse(rife_fused_artifact_key(cubic)) == cubic);
  RifeFusedKey fused = key;
  fused.fused_tail = true;
  CHECK(rife_fused_artifact_key(fused).find(":fin-fondue:") != std::string::npos);
  CHECK(rife_fused_artifact_key_parse(rife_fused_artifact_key(fused)) == fused);
  RifeFusedKey ends = fused;
  ends.fused_ends = true;
  CHECK(rife_fused_artifact_key(ends).find(":fins-fondues:") != std::string::npos);
  CHECK(rife_fused_artifact_key_parse(rife_fused_artifact_key(ends)) == ends);
  RifeFusedKey phases = ends;
  phases.matrix_blocks = true;
  phases.artifacts.erase(phases.artifacts.begin());  // without the encoder's
  CHECK(rife_fused_artifact_key(phases).find(":fin-matrices:") != std::string::npos);
  CHECK(rife_fused_artifact_key_parse(rife_fused_artifact_key(phases)) == phases);
  CHECK_FALSE(rife_fused_artifact_key_parse("0123456789abcdef"));
  CHECK_FALSE(rife_fused_artifact_key_parse("rife-fused-vk:1088x1920:image:8,4,2,1:fin:/a|/b"));
  CHECK_FALSE(rife_fused_artifact_key_parse("rife-fused-vk:1000x1920:image:8,4,2,1:fin:/a|/b|/c|/d|/e"));
}

}  // namespace kirari::gpu::vk::test
