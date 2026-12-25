// Fused DistilDRBA in the Vulkan backend: the glue of a block (drba_fused_glue.comp) against the CPU
// reference (kernels/ref/drba_fused.h), whatever the slots of the images. Then, on cooperative matrices, the
// head of block 2 computed by the glue (drba_fused_glue_conv_matrix.comp) against the reference followed by
// the Conv in double, and its fixed sums read again at another instant of the same images; its tail computed
// by the projection (drba_fused_project_matrix.comp) against the ConvTranspose in double. Without cooperative
// matrices (lavapipe), these are skipped; under Mesa's shims, they compile the kernels for the machine code
// audit.
#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <ranges>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/drba_fused.h"
#include "net_rig.h"
#include "worse.h"

namespace kirari::gpu::vk::test {
namespace {

using kirari::test::worse;

double half_of(double v) {
  return static_cast<double>(kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(v))));
}

Buffer upload_half(NetRig& rig, const std::vector<double>& values) {
  Buffer buffer = require_value(
      Buffer::create(*rig.context, *rig.memory, (values.size() * 2 + 3) / 4 * 4, MemoryUse::Device));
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

void run(NetRig& rig, const std::function<Done(Recorder&)>& body) {
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_ok(body(recorder));
  std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_ok(rig.context->submit(*recording));
  // 60 s: under lavapipe, with validation and the other tests in parallel, a RIFE glue at 160 × 96 exceeded
  // the default 10 s (CI run 49485950608; 4 s alone, without validation).
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
}

// PSNR relative to the largest |want|, and the maximum difference.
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

// The head (3 × 3 Conv with stride 2, padding 1, LeakyRelu) in double on X_2 in planes, output in Nhwc16.
std::vector<double> head_of(const net::ConvHead& head, const std::vector<double>& x, int h, int w) {
  const int oh = h / 2;
  const int ow = w / 2;
  const int ci = head.in_channels;
  const int co = head.out_channels;
  std::vector<double> out(static_cast<std::size_t>(oh * ow * co));
  for (int oy = 0; oy < oh; ++oy) {
    for (int ox = 0; ox < ow; ++ox) {
      for (int o = 0; o < co; ++o) {
        double sum = head.bias[static_cast<std::size_t>(o)];
        for (int c = 0; c < ci; ++c) {
          for (int t = 0; t < 9; ++t) {
            const int iy = 2 * oy + t / 3 - 1;
            const int ix = 2 * ox + t % 3 - 1;
            if (iy < 0 || ix < 0 || iy >= h || ix >= w) continue;
            sum += head.weights[static_cast<std::size_t>((o * ci + c) * 9 + t)] *
                   x[static_cast<std::size_t>((c * h + iy) * w + ix)];
          }
        }
        out[static_cast<std::size_t>((oy * ow + ox) * co + o)] = sum < 0.0 ? sum * head.alpha : sum;
      }
    }
  }
  return out;
}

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

// The input pair01, of which the glues only read the instant.
Buffer instant_of(NetRig& rig, const kernels::ref::DrbaFusedState& state) {
  const auto plane = static_cast<std::ptrdiff_t>(state.height) * state.width;
  std::vector<double> pair(static_cast<std::size_t>(7 * plane), 0.0);
  std::fill(pair.begin() + 6 * plane, pair.end(), state.instant);
  return upload_half(rig, pair);
}

// The first 57 channels of X_k as the engine keeps them: image n of the trio and its encoding in the slot
// (first + n) modulo 3.
Buffer kept_of(NetRig& rig, const std::vector<double>& x, std::size_t plane, std::uint32_t first) {
  std::vector<double> kept(57 * plane);
  const auto put = [&](std::size_t from, std::size_t to, std::size_t planes) {
    std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(from * plane), planes * plane,
                kept.begin() + static_cast<std::ptrdiff_t>(to * plane));
  };
  for (std::size_t n = 0; n < 3; ++n) {
    const std::size_t slot = (first + n) % 3;
    put(3 * n, 3 * slot, 3);
    put(9 + 16 * n, 9 + 16 * slot, 16);
  }
  return upload_half(rig, kept);
}

}  // namespace

TEST_CASE("Fused DistilDRBA: the glue follows the CPU reference, whatever the slots of the images",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  constexpr int full_h = 64;
  constexpr int full_w = 128;
  REQUIRE(kernels::drba_fused_size_valid(full_h, full_w));
  kernels::ref::DrbaFusedState state = random_state(full_h, full_w, 20261213);
  for (int k = 1; k < kernels::kDrbaFusedBlocks; ++k) {
    const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, full_h, full_w);
    const auto plane = static_cast<std::size_t>(x.height * x.width);
    const Buffer y = upload_half(rig, state.y[static_cast<std::size_t>(k - 1)]);
    for (std::uint32_t first = 0; first < 3; ++first) {
      state.instant = first == 1 ? 0.75 : 0.25;  // the last image, or the first one, is warped
      const std::vector<double> want = kernels::ref::drba_fused_block_input(state, k);
      const Buffer pair = instant_of(rig, state);
      const Buffer planes = kept_of(rig, want, plane, first);
      const Buffer x_fixed = upload_half(rig, std::vector<double>(48 * plane, 7.0));
      const Buffer x_time = upload_half(rig, std::vector<double>(64 * plane, 7.0));
      const auto glue = [&](bool skip_fixed) {
        run(rig, [&](Recorder& r) {
          return record_drba_fused_glue(*rig.pipelines, r, x.height, x.width, full_h, full_w, skip_fixed,
                                        y.view(), pair.view(), {.planes = planes.view(), .first = first},
                                        x_fixed.view(), x_time.view());
        });
      };
      // Another instant of the same images does not write the fixed channels.
      glue(true);
      const std::vector<double> untouched = download_half(rig, x_fixed, 48 * plane);
      CHECK(std::ranges::all_of(untouched, [](double v) { return v == 7.0; }));
      glue(false);
      const std::vector<double> fixed = download_half(rig, x_fixed, 48 * plane);
      const std::vector<double> time = download_half(rig, x_time, 64 * plane);
      std::vector<double> got(want.size());
      for (std::size_t c = 0; c < static_cast<std::size_t>(x.channels); ++c)
        for (std::size_t i = 0; i < plane; ++i)
          got[c * plane + i] = c < 48 ? fixed[i * 48 + c] : time[i * 64 + c - 48];
      double worst = 0.0;
      const double score = psnr_of(got, want, worst);
      INFO("X" << k << ", image 0 in slot " << first << ": PSNR " << score << " dB, maximal deviation "
               << worst);
      CHECK(score >= 55.0);
      CHECK(std::ranges::all_of(std::views::iota(std::size_t{0}, plane), [&](std::size_t i) {
        return time[i * 64 + 61] == 0.0 && time[i * 64 + 62] == 0.0 && time[i * 64 + 63] == 0.0;
      }));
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
  const RifeMatrixWeights matrix = require_value(rife_fused_tail_matrix(tail));
  const Buffer weights = require_value(Buffer::create(
      *rig.context, *rig.memory, matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, weights, 0, std::as_bytes(std::span(matrix.weights))));
  const Buffer bias = require_value(
      Buffer::create(*rig.context, *rig.memory, matrix.bias.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, bias, 0, std::as_bytes(std::span(matrix.bias))));
  std::vector<double> f(static_cast<std::size_t>(h * w * ci));
  for (double& v : f) v = half_of(value(rng));
  const Buffer feature = upload_half(rig, f);
  // Y_2 holds 52 planes; the projection only writes the first 20, and nothing beyond.
  const auto plane = static_cast<std::size_t>(4 * h * w);
  const Buffer y = upload_half(rig, std::vector<double>(52 * plane, 7.0));
  run(rig, [&](Recorder& r) {
    return record_drba_fused_project_matrix(*rig.pipelines, r, h, w, ci, feature.view(), y.view(),
                                            weights.view(), bias.view(), subgroup);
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
  // 16 columns overflows; Y_1 of 12 × 20.
  constexpr int full_h = 192;
  constexpr int full_w = 320;
  REQUIRE(kernels::drba_fused_size_valid(full_h, full_w));
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(2, full_h, full_w);
  const int h = x.height;
  const int w = x.width;
  const auto plane = static_cast<std::size_t>(h * w);
  kernels::ref::DrbaFusedState state = random_state(full_h, full_w, 20261214);
  std::mt19937 rng(20261216);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  net::ConvHead head{.out_channels = 48, .in_channels = kernels::kDrbaFusedNextChannels, .alpha = 0.2F};
  for (int i = 0; i < 48 * head.in_channels * 9; ++i)
    head.weights.push_back(static_cast<float>(half_of(small(rng))));
  for (int i = 0; i < 48; ++i) head.bias.push_back(static_cast<float>(half_of(small(rng))));
  const RifeMatrixWeights matrix = require_value(drba_glue_conv_matrix(head));
  const Buffer weights = require_value(Buffer::create(
      *rig.context, *rig.memory, matrix.weights.size() * sizeof(std::uint16_t), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, weights, 0, std::as_bytes(std::span(matrix.weights))));
  const Buffer bias = require_value(
      Buffer::create(*rig.context, *rig.memory, matrix.bias.size() * sizeof(float), MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, bias, 0, std::as_bytes(std::span(matrix.bias))));
  const int oh = h / 2;
  const int ow = w / 2;
  const Buffer cache = require_value(
      Buffer::create(*rig.context, *rig.memory,
                     static_cast<VkDeviceSize>(oh * drba_glue_conv_cache_width(ow) * 48) * sizeof(float),
                     MemoryUse::Device));
  const Buffer y_buffer = upload_half(rig, state.y[1]);
  const Buffer out = upload_half(rig, std::vector<double>(static_cast<std::size_t>(oh * ow * 48), 0.0));

  // One instant: the reference gives X_2, the Conv in double the expected head; the matrix glue computes it,
  // fixed sums computed (cold) or read again.
  const auto instant = [&](double tau, std::uint32_t first, bool cold, const char* what) {
    state.instant = tau / 2.0;
    const std::vector<double> x_2 = kernels::ref::drba_fused_block_input(state, 2);
    const std::vector<double> want = head_of(head, x_2, h, w);
    const Buffer pair = instant_of(rig, state);
    const Buffer planes = kept_of(rig, x_2, plane, first);
    run(rig, [&](Recorder& r) {
      return record_drba_fused_glue_conv_matrix(*rig.pipelines, r, h, w, full_h, full_w, cold,
                                                y_buffer.view(), pair.view(),
                                                {.planes = planes.view(), .first = first}, cache.view(),
                                                out.view(), weights.view(), bias.view(), subgroup);
    });
    const std::vector<double> got = download_half(rig, out, want.size());
    double worst = 0.0;
    const double score = psnr_of(got, want, worst);
    INFO(what << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    return got;
  };
  const std::vector<double> before = instant(0.5, 0, true, "tau 0.5, fixed sums computed");
  // The same inputs, sums read again, then the images in other slots: to the bit.
  CHECK(instant(0.5, 0, false, "tau 0.5, fixed sums read back") == before);
  CHECK(instant(0.5, 1, true, "tau 0.5, image 0 in slot 1") == before);
  CHECK(instant(0.5, 2, true, "tau 0.5, image 0 in slot 2") == before);
  // Another instant, on the other side (image 2): only the fixed sums are taken back.
  instant(1.25, 2, false, "tau 1.25, fixed sums read back");
}

}  // namespace kirari::gpu::vk::test
