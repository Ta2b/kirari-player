// DistilDRBA fusionné dans le backend Vulkan : la tête du bloc 2 faite par la colle, par matrices
// coopératives (drba_fused_glue_conv_matrix.comp), contre la colle en plans (drba_fused_glue.comp, que la
// chaîne cachée
// [.drba_fused] juge contre le DistilDRBA entier) suivie de la Conv en double ; puis les sommes fixes relues
// à un autre instant de la même paire (D6). Sa queue faite par la projection (drba_fused_project_matrix.comp)
// contre la ConvTranspose en double. Sans matrices coopératives (lavapipe), les tests sont sautés ; sous
// les cales de Mesa, ils compilent les noyaux pour l'audit du code machine.
#include "kernels/spec/drba_fused.h"

#include <algorithm>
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

namespace kirari::gpu::vk::test {
namespace {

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
  require_ok(rig.context->wait_on_host(recording->last_run()));
}

// PSNR rapporté au plus grand |want|, et l'écart maximal.
double psnr_of(const std::vector<double>& got, const std::vector<double>& want, double& worst) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - want[i];
    square += d * d;
    worst = std::max(worst, std::abs(d));
    peak = std::max(peak, std::abs(want[i]));
  }
  const double mse = square / static_cast<double>(got.size());
  return mse == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak / mse);
}

// La tête (Conv 3 × 3 de pas 2, marge 1, LeakyRelu) en double sur X_2 en plans, sortie en Nhwc16.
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

// La ConvTranspose 4 × 4 de pas 2, marge 1, en double sur F en Nhwc16 : Y en plans de 2 h × 2 w.
std::vector<double> tail_of(const net::ConvTail& tail, const std::vector<double>& f, int h, int w) {
  const int ci = tail.in_channels;
  const int co = tail.out_channels;
  const int oh = 2 * h;
  const int ow = 2 * w;
  std::vector<double> out(static_cast<std::size_t>(co * oh * ow));
  for (int o = 0; o < co; ++o) {
    for (int oy = 0; oy < oh; ++oy) {
      for (int ox = 0; ox < ow; ++ox) {
        double sum = tail.bias[static_cast<std::size_t>(o)];
        for (int ky = 0; ky < 4; ++ky) {
          for (int kx = 0; kx < 4; ++kx) {
            if ((oy + 1 - ky) % 2 != 0 || (ox + 1 - kx) % 2 != 0) continue;
            const int iy = (oy + 1 - ky) / 2;
            const int ix = (ox + 1 - kx) / 2;
            if (oy + 1 - ky < 0 || ox + 1 - kx < 0 || iy >= h || ix >= w) continue;
            for (int c = 0; c < ci; ++c)
              sum += tail.weights[static_cast<std::size_t>(((c * co + o) * 4 + ky) * 4 + kx)] *
                     f[static_cast<std::size_t>((iy * w + ix) * ci + c)];
          }
        }
        out[static_cast<std::size_t>((o * oh + oy) * ow + ox)] = sum;
      }
    }
  }
  return out;
}

}  // namespace

TEST_CASE("DistilDRBA fusionné : la queue du bloc 2 faite par la projection suit la ConvTranspose en double",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("appareil sans matrices coopératives");
  // F de 9 × 37 : la dernière tuile de 16 colonnes et celle de deux lignes débordent.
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
  // Y_2 tient 52 plans ; la projection n'écrit que les 20 premiers, et rien au-delà.
  const auto plane = static_cast<std::size_t>(4 * h * w);
  const Buffer y = upload_half(rig, std::vector<double>(52 * plane, 7.0));
  run(rig, [&](Recorder& r) {
    return record_drba_fused_project_matrix(*rig.pipelines, r, h, w, ci, feature.view(), y.view(),
                                            weights.view(), bias.view(), subgroup);
  });
  const std::vector<double> all = download_half(rig, y, 52 * plane);
  const std::vector<double> got(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(co * plane));
  double worst = 0.0;
  const double score = psnr_of(got, tail_of(tail, f, h, w), worst);
  INFO("PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
  CHECK(std::all_of(all.begin() + static_cast<std::ptrdiff_t>(co * plane), all.end(),
                    [](double v) { return v == 7.0; }));
}

TEST_CASE("DistilDRBA fusionné : la tête du bloc 2 faite par la colle suit la colle et la Conv en double",
          "[vk_backend][drba_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("appareil sans matrices coopératives");
  // Une image pleine de 160 × 288 (réduction 4) : X_2 de 40 × 72, la sortie de la tête de 20 × 36, dont la
  // dernière tuile de 16 colonnes déborde ; Y_1 de 10 × 18.
  const kernels::DrbaFusedPlan plan{.tail = 4};
  constexpr int full_h = 160;
  constexpr int full_w = 288;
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
  // Y_1 : ses 16 premiers plans font le flot (canaux 0 à 3 de Z_1), en pixels de X_2 après doublement.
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

  // Un instant : la colle en plans écrit X_2 (canaux 57 à 108), la Conv en double en donne la tête attendue ;
  // la colle par matrices la calcule, sommes fixes calculées (cold) ou relues.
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
    INFO(what << " : PSNR " << score << " dB, écart maximal " << worst);
    CHECK(score >= 55.0);
    return got;
  };
  const std::vector<double> first = instant(0.5, true, "tau 0,5, sommes fixes calculées");
  // Les mêmes entrées, sommes relues : au bit près.
  CHECK(instant(0.5, false, "tau 0,5, sommes fixes relues") == first);
  // Un autre instant de la paire, de l'autre côté (image 2) : seules les sommes fixes sont reprises.
  instant(1.25, false, "tau 1,25, sommes fixes relues");
}

}  // namespace kirari::gpu::vk::test
