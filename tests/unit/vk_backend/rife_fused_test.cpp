// Fused RIFE (kernels/spec/rife_fused.h) in the Vulkan backend: the GLSL glue kernels against the CPU
// reference in double (kernels/ref/rife_fused.h), on random data, for the two splits of the catalogue (4.25:
// 8, 8, 4, 2, 1; 4.22 lite: 8, 4, 2, 1); and the engine's artifact key. The glues sample colours on ten bits
// at weights in 256ths: on noise, the worst there is for both, the inputs of the blocks stay above 77 dB
// under lavapipe.
#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../vk_compute/storage_image.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/rife_fused.h"
#include "net_rig.h"
#include "worse.h"

namespace kirari::gpu::vk::test {
namespace {

using kirari::test::worse;

std::vector<double> rounded(const std::vector<double>& values) {
  std::vector<double> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    out[i] = static_cast<double>(
        kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(values[i]))));
  return out;
}

// Y (52 planes of h × w) stored by phase as its piece writes it (kRifeYHalves, output_by_phase): at pixel (y
// >> 1, x >> 1) of F, spatial phase 2 (y & 1) + (x & 1), then for each phase p of the DepthToSpace the
// channels 4 c + p, padded to 16 with zeros.
std::vector<double> by_phase(const std::vector<double>& planes, int h, int w) {
  std::vector<double> out(static_cast<std::size_t>(std::int64_t{h} * w * kRifeYHalves), 0.0);
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const auto f = static_cast<std::size_t>((y >> 1) * (w >> 1) + (x >> 1));
      const auto spatial = static_cast<std::size_t>((2 * (y & 1)) + (x & 1));
      const auto pixel =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
      for (std::size_t p = 0; p < 4; ++p) {
        for (std::size_t c = 0; c < 13; ++c)
          out[(((f * 4 + spatial) * 4 + p) * kRifeYPhaseGroup) + c] = planes[(4 * c + p) * plane + pixel];
      }
    }
  }
  return out;
}

Buffer half_buffer(NetRig& rig, std::size_t count) {
  return require_value(Buffer::create(*rig.context, *rig.memory, (count * 2 + 3) / 4 * 4, MemoryUse::Device));
}

Buffer upload_half(NetRig& rig, const std::vector<double>& values) {
  Buffer buffer = half_buffer(rig, values.size());
  std::vector<std::byte> bytes((values.size() * 2 + 3) / 4 * 4);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t h = kernels::ref::float_to_half(static_cast<float>(values[i]));
    std::memcpy(bytes.data() + i * 2, &h, 2);
  }
  require_ok(upload(*rig.context, *rig.memory, buffer, 0, bytes));
  return buffer;
}

std::vector<double> download_half(NetRig& rig, const Buffer& buffer, std::size_t count) {
  std::vector<std::byte> bytes((count * 2 + 3) / 4 * 4);
  require_ok(download(*rig.context, *rig.memory, buffer, 0, bytes));
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t h = 0;
    std::memcpy(&h, bytes.data() + i * 2, 2);
    out[i] = static_cast<double>(kernels::ref::half_to_float(h));
  }
  return out;
}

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

std::unique_ptr<Recording> run(NetRig& rig, const std::function<Done(Recorder&)>& body) {
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_ok(body(recorder));
  std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_ok(rig.context->submit(*recording));
  // 60 s: under lavapipe, with validation and the other tests in parallel, a RIFE glue at 160 × 96 exceeded
  // the default 10 s (CI run 49485950608; 4 s alone, without validation).
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
  return recording;
}

double psnr_of(const std::vector<double>& got, const std::vector<double>& want, double& worst) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - want[i];
    square += d * d;
    worst = worse(worst, std::abs(d));
    peak = std::max(peak, std::abs(want[i]));
  }
  const double mse = square / static_cast<double>(got.size());
  return mse == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak / mse);
}

// The first Conv of a block (3 × 3, stride 2, padding 1, LeakyRelu) in double on X in planes of h × w: output
// in Nhwc (head.out_channels channels) at h/2 × w/2.
std::vector<double> head_conv_of(const net::ConvHead& head, const std::vector<double>& x, int h, int w) {
  const int co = head.out_channels;
  const int ci = head.in_channels;
  const int oh = h / 2;
  const int ow = w / 2;
  std::vector<double> out(static_cast<std::size_t>(co * oh * ow));
  for (int oy = 0; oy < oh; ++oy) {
    for (int ox = 0; ox < ow; ++ox) {
      for (int o = 0; o < co; ++o) {
        double sum = head.bias[static_cast<std::size_t>(o)];
        for (int c = 0; c < ci; ++c) {
          for (int t = 0; t < 9; ++t) {
            const int iy = 2 * oy + t / 3 - 1;
            const int ix = 2 * ox + t % 3 - 1;
            if (iy < 0 || ix < 0 || iy >= h || ix >= w) continue;
            sum +=
                head.weights[static_cast<std::size_t>((o * ci + c) * 9 + t)] *
                x[(static_cast<std::size_t>(c) * static_cast<std::size_t>(h) + static_cast<std::size_t>(iy)) *
                      static_cast<std::size_t>(w) +
                  static_cast<std::size_t>(ix)];
          }
        }
        out[static_cast<std::size_t>((oy * ow + ox) * co + o)] = sum < 0.0 ? sum * head.alpha : sum;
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
  state.input = rounded(state.input);
  state.encode.resize(8 * area);
  for (double& v : state.encode) v = signed_unit(rng);
  state.encode = rounded(state.encode);
  for (int k = 0; k < plan.blocks; ++k) {
    std::vector<double> values(static_cast<std::size_t>(kernels::rife_fused_y(plan, k, h, w).elements()));
    for (double& v : values) v = 0.6 * signed_unit(rng);  // flows of a few pixels once multiplied by d
    state.y.push_back(rounded(values));
  }
  return state;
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
    tail.weights.push_back(static_cast<float>(rounded({small(rng)})[0]));
  for (int i = 0; i < kRifeLastYChannels; ++i)
    tail.bias.push_back(static_cast<float>(rounded({small(rng)})[0]));
  std::vector<double> feature(static_cast<std::size_t>(kF * fh * fw));
  for (double& v : feature) v = rounded({small(rng) * 5.0})[0];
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
  const Buffer feature_buffer = upload_half(rig, feature);
  // F stored in Nhwc16, as the last block's piece writes it for the matrix end (nhwc_output).
  std::vector<double> feature_hwc(feature.size());
  for (int c = 0; c < kF; ++c) {
    for (int i = 0; i < fh * fw; ++i)
      feature_hwc[static_cast<std::size_t>(i * kF + c)] = feature[static_cast<std::size_t>(c * fh * fw + i)];
  }
  const Buffer feature_hwc_buffer = upload_half(rig, feature_hwc);
  const Buffer y_buffer = upload_half(rig, y_tail);
  const std::vector<float> tail_params = require_value(rife_fused_tail_params(tail));
  const Buffer tail_buffer = require_value(
      Buffer::create(*rig.context, *rig.memory, tail_params.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, tail_buffer, 0, std::as_bytes(std::span(tail_params))));
  const Buffer fused_flow = half_buffer(rig, 4 * area);
  const Buffer fused_mask = half_buffer(rig, area);
  const RifeMatrixWeights matrix = require_value(rife_fused_tail_matrix(tail));
  const Buffer matrix_weights = require_value(Buffer::create(
      *rig.context, *rig.memory, matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, matrix_weights, 0, std::as_bytes(std::span(matrix.weights))));
  const Buffer matrix_bias = require_value(
      Buffer::create(*rig.context, *rig.memory, matrix.bias.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, matrix_bias, 0, std::as_bytes(std::span(matrix.bias))));
  for (const bool motion : {true, false}) {
    const Buffer& first = motion ? flow : image;
    const Buffer& fused_first = motion ? fused_flow : image;
    const RifeEnd end{.motion = motion, .first = first.view(), .mask = mask.view()};
    const RifeEnd fused_end{.motion = motion, .first = fused_first.view(), .mask = fused_mask.view()};
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_buffer.view(), end);
    });
    const std::size_t count = (motion ? 4 : 3) * area;
    const std::vector<double> wanted = download_half(rig, first, count);
    const std::vector<double> wanted_mask = download_half(rig, mask, area);
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_conv(*rig.pipelines, r, input.view(), textures, feature_buffer.view(),
                                           tail_buffer.view(), kF, fused_end);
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
    // The same end on cooperative matrices, on a device that has them (not lavapipe).
    const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
    if (!rig.target.matrix_units || subgroup == 0) continue;
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_matrix(*rig.pipelines, r, input.view(), textures, feature_buffer.view(),
                                             matrix_weights.view(), matrix_bias.view(), kF, fused_end,
                                             subgroup);
    });
    const std::vector<double> planes_first = download_half(rig, fused_first, count);
    const std::vector<double> planes_mask = download_half(rig, fused_mask, area);
    score = psnr_of(planes_first, wanted, worst);
    INFO("end by matrices, " << (motion ? "flow" : "frame") << ": PSNR " << score << " dB, maximal deviation "
                             << worst);
    CHECK(score >= 55.0);
    if (motion) {
      score = psnr_of(planes_mask, wanted_mask, worst);
      INFO("end by matrices, mask: PSNR " << score << " dB, maximal deviation " << worst);
      CHECK(score >= 55.0);
    }
    // F read in Nhwc16: the same sums, the same bytes.
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_matrix(*rig.pipelines, r, input.view(), textures,
                                             feature_hwc_buffer.view(), matrix_weights.view(),
                                             matrix_bias.view(), kF, fused_end, subgroup, true);
    });
    CHECK(download_half(rig, fused_first, count) == planes_first);
    if (motion) CHECK(download_half(rig, fused_mask, area) == planes_mask);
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
    run(rig, [&](Recorder& r) {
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
    run(rig, [&](Recorder& r) {
      return record_rife_fused_tables(*rig.pipelines, r, plan, k, textures, y.view());
    });
  };
  INFO("plan " << plan.reduce[0] << "…" << plan.blocks << " blocks, " << w << "x" << h << ", A in slot "
               << first);
  double worst = 0.0;
  const auto check_block = [&](int k) {
    const auto dims = kernels::rife_fused_x(plan, k, h, w);
    const std::vector<double> got =
        download_half(rig, x[static_cast<std::size_t>(k)], static_cast<std::size_t>(dims.elements()));
    const double score = psnr_of(got, kernels::ref::rife_fused_block_input(state, k), worst);
    INFO("X" << k << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  };
  run(rig, [&](Recorder& r) {
    return record_rife_fused_entry(*rig.pipelines, r, plan, input.view(), textures, first, x[0].view());
  });
  check_block(0);
  for (int k = 1; k < plan.blocks; ++k) {
    find(k - 1);
    run(rig, [&](Recorder& r) {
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
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_last.view(),
                                    {.first = image.view()});
  });
  double score = psnr_of(download_half(rig, image, want.image.size()), want.image, worst);
  INFO("frame: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  // The Catmull-Rom warp (RifeWarp, option): same flow, same mask, only the image changes.
  const kernels::ref::RifeFusedResult cubic =
      kernels::ref::rife_fused_finish(state, kernels::RifeWarp::CatmullRom);
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, input.view(), textures, y_last.view(),
                                    {.warp = kernels::RifeWarp::CatmullRom, .first = image.view()});
  });
  score = psnr_of(download_half(rig, image, cubic.image.size()), cubic.image, worst);
  INFO("frame, Catmull-Rom warp: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  run(rig, [&](Recorder& r) {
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
  std::mt19937 rng(seed + 7);
  std::uniform_real_distribution<double> small(-0.2, 0.2);
  net::ConvHead head{.out_channels = 16, .in_channels = 28, .alpha = 0.2F};
  for (int i = 0; i < 16 * 28 * 9; ++i) head.weights.push_back(static_cast<float>(rounded({small(rng)})[0]));
  for (int i = 0; i < 16; ++i) head.bias.push_back(static_cast<float>(rounded({small(rng)})[0]));
  const std::vector<float> params = require_value(rife_glue_conv_params(head));
  const Buffer params_buffer = require_value(
      Buffer::create(*rig.context, *rig.memory, params.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, params_buffer, 0, std::as_bytes(std::span(params))));
  const int oh = h / 2;
  const int ow = w / 2;
  const Buffer conv = half_buffer(rig, static_cast<std::size_t>(16 * oh * ow));
  run(rig, [&](Recorder& r) {
    return record_rife_fused_glue_conv(*rig.pipelines, r, plan, k, input.view(), textures, first,
                                       params_buffer.view(), 16, conv.view());
  });
  const std::vector<double> want_conv =
      head_conv_of(head, kernels::ref::rife_fused_block_input(state, k), h, w);
  score = psnr_of(download_half(rig, conv, want_conv.size()), want_conv, worst);
  INFO("fused glue, Conv: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  // The same on cooperative matrices, on a device that has them (not lavapipe).
  if (const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
      rig.target.matrix_units && subgroup != 0) {
    const RifeMatrixWeights matrix = require_value(rife_glue_conv_matrix(head));
    const Buffer weights = require_value(Buffer::create(
        *rig.context, *rig.memory, matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, weights, 0, std::as_bytes(std::span(matrix.weights))));
    const Buffer bias = require_value(
        Buffer::create(*rig.context, *rig.memory, matrix.bias.size() * sizeof(float), MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, bias, 0, std::as_bytes(std::span(matrix.bias))));
    const Buffer matrix_conv = half_buffer(rig, static_cast<std::size_t>(16 * oh * ow));
    run(rig, [&](Recorder& r) {
      return record_rife_fused_glue_conv_matrix(*rig.pipelines, r, plan, k, input.view(), textures, first,
                                                weights.view(), bias.view(), 16, matrix_conv.view(),
                                                subgroup);
    });
    score = psnr_of(download_half(rig, matrix_conv, want_conv.size()), want_conv, worst);
    INFO("glue fused by matrices, Conv: PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    // The second-to-last block, reduced by 2 (matrix_blocks): X averaged on the fly, its Conv with 32
    // outputs.
    const int before = plan.blocks - 2;
    REQUIRE(rife_glue_conv_block(plan, before, true));
    REQUIRE_FALSE(rife_glue_conv_block(plan, before));
    net::ConvHead wide{.out_channels = 32, .in_channels = 28, .alpha = 0.2F};
    for (int i = 0; i < 32 * 28 * 9; ++i)
      wide.weights.push_back(static_cast<float>(rounded({small(rng)})[0]));
    for (int i = 0; i < 32; ++i) wide.bias.push_back(static_cast<float>(rounded({small(rng)})[0]));
    const RifeMatrixWeights wide_matrix = require_value(rife_glue_conv_matrix(wide));
    const Buffer wide_weights = require_value(Buffer::create(
        *rig.context, *rig.memory, wide_matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
    require_ok(
        upload(*rig.context, *rig.memory, wide_weights, 0, std::as_bytes(std::span(wide_matrix.weights))));
    const Buffer wide_bias = require_value(Buffer::create(
        *rig.context, *rig.memory, wide_matrix.bias.size() * sizeof(float), MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, wide_bias, 0, std::as_bytes(std::span(wide_matrix.bias))));
    const std::vector<double> want_before =
        head_conv_of(wide, kernels::ref::rife_fused_block_input(state, before), h / 2, w / 2);
    const Buffer before_conv = half_buffer(rig, want_before.size());
    run(rig, [&](Recorder& r) {
      return record_rife_fused_glue_conv_matrix(*rig.pipelines, r, plan, before, input.view(), textures,
                                                first, wide_weights.view(), wide_bias.view(), 32,
                                                before_conv.view(), subgroup);
    });
    score = psnr_of(download_half(rig, before_conv, want_before.size()), want_before, worst);
    INFO("second-to-last block, glue fused by matrices, Conv: PSNR " << score << " dB, maximal deviation "
                                                                     << worst);
    CHECK(score >= 55.0);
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

TEST_CASE("Fused RIFE: the tail of a block made by phases follows the ConvTranspose in double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("device without cooperative matrices");
  // F of 9 × 37: the last tile of 16 columns and the one of four rows overflow. 40 channels are stored at
  // stride 48, NaNs in the padding, which the projection must ignore. Blocks 0 and 1 share a table: the
  // second adds its flow to that of the first, and leaves what it found in its place.
  const int ci = GENERATE(64, 40);
  const std::uint32_t pad = GENERATE(4U, 0U);  // without the words against the banks: the same values
  constexpr int h = 9;
  constexpr int w = 37;
  constexpr int co = kernels::kFusedOutChannels;
  const int pitch = kernels::rife_fused_nhwc16_pitch(ci);
  std::mt19937 rng(static_cast<std::uint32_t>(20261215 + ci));
  std::uniform_real_distribution<double> value(-1.0, 1.0);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  const auto half = [](double v) {
    return static_cast<double>(
        kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(v))));
  };
  net::ConvTail tail{.in_channels = ci, .out_channels = co};
  for (int i = 0; i < ci * co * 16; ++i) tail.weights.push_back(static_cast<float>(half(small(rng))));
  for (int i = 0; i < co; ++i) tail.bias.push_back(static_cast<float>(half(small(rng))));
  const RifeMatrixWeights matrix = require_value(rife_fused_phase_tail_matrix(tail));
  const Buffer weights = require_value(Buffer::create(
      *rig.context, *rig.memory, matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, weights, 0, std::as_bytes(std::span(matrix.weights))));
  const Buffer bias = require_value(
      Buffer::create(*rig.context, *rig.memory, matrix.bias.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, bias, 0, std::as_bytes(std::span(matrix.bias))));
  std::vector<double> f(static_cast<std::size_t>(h * w * ci));
  for (double& v : f) v = half(value(rng));
  std::vector<double> padded(static_cast<std::size_t>(h * w * pitch), std::nan(""));
  for (int p = 0; p < h * w; ++p)
    std::copy_n(f.begin() + static_cast<std::ptrdiff_t>(p * ci), ci,
                padded.begin() + static_cast<std::ptrdiff_t>(p * pitch));
  const Buffer feature = upload_half(rig, padded);
  constexpr kernels::RifeFusedPlan kPlan{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  const RifeTextures textures =
      require_value(RifeTextures::create(*rig.context, *rig.memory, 4 * h * 8, 4 * w * 8));
  std::vector<double> want = z_of(conv_transpose_of(tail, f, h, w), 2 * h, 2 * w);
  for (int k = 0; k < 2; ++k) {
    INFO("block " << k << ", " << ci << " channels");
    run(rig, [&](Recorder& r) {
      return record_rife_fused_project_matrix(*rig.pipelines, r, kPlan, k, textures, ci, feature.view(),
                                              weights.view(), bias.view(), subgroup, pad);
    });
    if (k == 1)
      for (std::size_t i = 0; i < want.size(); ++i)
        if (i % 13 < 4) want[i] *= 2.0;
    double worst = 0.0;
    const double score = psnr_of(read_table(rig, textures, 0), want, worst);
    INFO("PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
  }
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
    const std::unique_ptr<Recording> recording = run(rig, [&](Recorder& r) {
      return record_rife_fused_tables(*rig.pipelines, r, kPlan, k, textures, stored.view());
    });
    // Another lane waits for these images, not for all those of the device.
    CHECK(std::ranges::count(recording->writes(), textures.key()) == 1);
    CHECK(std::ranges::count(recording->writes(), Recording::kImageAccess) == 0);
    std::vector<double> want = z_of(y, dims.height, dims.width);
    if (rife_table_shared(kPlan, k)) {
      for (std::size_t i = 0; i < want.size(); ++i)
        if (i % 13 < 4) want[i] += before[i];
      want = rounded(want);
    }
    const int table = rife_table(kPlan.reduce[static_cast<std::size_t>(k)]);
    CHECK(read_table(rig, textures, table) == want);
    before = std::move(want);
  }
}

TEST_CASE("Fused RIFE: the projection of a block's tail fits the device's shared memory",
          "[vk_backend][rife_fused][no_device]") {
  constexpr std::uint32_t kAmdWindows = 32768;
  CHECK(rife_fused_project_shared_bytes(192, 4) == 34000);  // block 0 of RIFE 4.22 lite and 4.25
  CHECK(rife_fused_project_pad(192, 49152) == 4U);
  CHECK(rife_fused_project_pad(192, kAmdWindows) == 0U);
  CHECK(rife_fused_project_shared_bytes(192, 0) <= kAmdWindows);
  CHECK(rife_fused_project_pad(128, kAmdWindows) == 4U);
  CHECK_FALSE(rife_fused_project_pad(192, 16384));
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
  RifeFusedKey phases = fused;
  phases.matrix_blocks = true;
  CHECK(rife_fused_artifact_key(phases).find(":fin-matrices:") != std::string::npos);
  CHECK(rife_fused_artifact_key_parse(rife_fused_artifact_key(phases)) == phases);
  CHECK_FALSE(rife_fused_artifact_key_parse("0123456789abcdef"));
  CHECK_FALSE(rife_fused_artifact_key_parse("rife-fused-vk:1088x1920:image:8,4,2,1:fin:/a|/b"));
  CHECK_FALSE(rife_fused_artifact_key_parse("rife-fused-vk:1000x1920:image:8,4,2,1:fin:/a|/b|/c|/d|/e"));
}

}  // namespace kirari::gpu::vk::test
