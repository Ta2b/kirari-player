// Fused DistilDRBA in the Vulkan backend: the head of block 2 computed by the glue, on cooperative matrices
// (drba_fused_glue_conv_matrix.comp), against the glue in planes (drba_fused_glue.comp, which the hidden
// chain [.drba_fused] judges against the whole DistilDRBA) followed by the Conv in double; then the fixed
// sums read again at another instant of the same pair (times-only call). Its tail computed by the projection
// (drba_fused_project_matrix.comp) against the ConvTranspose in double. Without cooperative matrices
// (lavapipe), the tests are skipped; under Mesa's shims, they compile the kernels for the machine code audit.
#include "kernels/spec/drba_fused.h"

#include <algorithm>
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

#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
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

}  // namespace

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

TEST_CASE("Fused DistilDRBA: the block 2 head made by the glue follows the glue and the Conv in double",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("device without cooperative matrices");
  // A full image of 192 × 320 (reduction 4): X_2 of 48 × 80, the head's output of 24 × 40, whose last tile of
  // 16 columns overflows; Y_1 of 12 × 20.
  const kernels::DrbaFusedPlan plan{.tail = 4};
  constexpr int full_h = 192;
  constexpr int full_w = 320;
  REQUIRE(kernels::drba_fused_size_valid(plan, full_h, full_w));
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan, 2, full_h, full_w);
  const kernels::DrbaFusedDims y1 = kernels::drba_fused_y(plan, 1, full_h, full_w);
  const int h = x.height;
  const int w = x.width;
  const auto plane = static_cast<std::size_t>(h * w);
  std::mt19937 rng(20261214);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> flow(-3.0, 3.0);
  std::uniform_real_distribution<double> small(-0.1, 0.1);
  // Y_1: its first 16 planes make the flow (channels 0 to 3 of Z_1), in pixels of X_2 after doubling.
  const auto y_plane = static_cast<std::size_t>(y1.height * y1.width);
  std::vector<double> y(static_cast<std::size_t>(y1.elements()));
  for (std::size_t i = 0; i < y.size(); ++i) y[i] = half_of(i < 16 * y_plane ? flow(rng) : small(rng) * 10.0);
  std::vector<double> xs(static_cast<std::size_t>(x.elements()), 0.0);
  for (std::size_t i = 0; i < 57 * plane; ++i) xs[i] = half_of(unit(rng));
  const auto set_time = [&](double tau) {
    for (std::size_t i = 0; i < plane; ++i) xs[95 * plane + i] = half_of(tau);
  };
  const auto pair_of = [&](double tau) {
    std::vector<double> pair(static_cast<std::size_t>(7 * full_h * full_w), 0.0);
    std::fill(pair.begin() + 6 * full_h * full_w, pair.end(), half_of(tau / 2.0));
    return pair;
  };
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
  const Buffer y_buffer = upload_half(rig, y);
  const Buffer out = upload_half(rig, std::vector<double>(static_cast<std::size_t>(oh * ow * 48), 0.0));

  // One instant: the glue in planes writes X_2 (channels 57 to 108), the Conv in double gives the expected
  // head from it; the matrix glue computes it, fixed sums computed (cold) or read again.
  const auto instant = [&](double tau, bool cold, const char* what) {
    set_time(tau);
    const Buffer x_buffer = upload_half(rig, xs);
    const Buffer pair = upload_half(rig, pair_of(tau));
    run(rig, [&](Recorder& r) {
      return record_drba_fused_glue(*rig.pipelines, r, h, w, full_h, full_w, false, false, y_buffer.view(),
                                    pair.view(), x_buffer.view(), x_buffer.view(), x_buffer.view());
    });
    const std::vector<double> want = head_of(head, download_half(rig, x_buffer, xs.size()), h, w);
    run(rig, [&](Recorder& r) {
      return record_drba_fused_glue_conv_matrix(*rig.pipelines, r, h, w, full_h, full_w, cold,
                                                y_buffer.view(), pair.view(), x_buffer.view(), cache.view(),
                                                out.view(), weights.view(), bias.view(), subgroup);
    });
    const std::vector<double> got = download_half(rig, out, want.size());
    double worst = 0.0;
    const double score = psnr_of(got, want, worst);
    INFO(what << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    return got;
  };
  const std::vector<double> first = instant(0.5, true, "tau 0.5, fixed sums computed");
  // The same inputs, sums read again: to the bit.
  CHECK(instant(0.5, false, "tau 0.5, fixed sums read back") == first);
  // Another instant of the pair, on the other side (image 2): only the fixed sums are taken back.
  instant(1.25, false, "tau 1.25, fixed sums read back");
}

}  // namespace kirari::gpu::vk::test
