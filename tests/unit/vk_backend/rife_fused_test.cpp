// RIFE fusionné (kernels/spec/rife_fused.h) dans le backend Vulkan : les trois noyaux de colle GLSL contre la
// référence CPU en double (kernels/ref/rife_fused.h), sur des données aléatoires, pour les deux découpages du
// catalogue (4.25 : 8, 8, 4, 2, 1 ; 4.22 lite : 8, 4, 2, 1) ; et la clé d'artefact du moteur.
#include "kernels/ref/rife_fused.h"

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
#include <catch2/generators/catch_generators.hpp>

#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/rife_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

std::vector<double> rounded(const std::vector<double>& values) {
  std::vector<double> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    out[i] = static_cast<double>(
        kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(values[i]))));
  return out;
}

// Y (52 plans de h × w) rangé par phase comme l'écrit son morceau (kRifeYHalves, output_by_phase) : au pixel
// (y >> 1, x >> 1) de F, phase spatiale 2 (y & 1) + (x & 1), puis pour chaque phase p du DepthToSpace les
// canaux 4 c + p, complétés à 16 de zéros.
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

void run(NetRig& rig, const std::function<Done(Recorder&)>& body) {
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_ok(body(recorder));
  std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_ok(rig.context->submit(*recording));
  // 60 s : sous lavapipe, avec la validation et les autres tests en parallèle, une colle de RIFE en 160 × 96
  // a dépassé les 10 s par défaut (lancement 49485950608 ; 4 s seule, sans validation).
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
}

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

// La première Conv d'un bloc (3 × 3, pas 2, marge 1, LeakyRelu) en double sur X en plans de h × w : sortie en
// Nhwc (head.out_channels canaux) à h/2 × w/2.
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
    for (double& v : values)
      v = 0.6 * signed_unit(rng);  // des flots de quelques pixels une fois multipliés par d
    state.y.push_back(rounded(values));
  }
  return state;
}

// La fin fondue à la ConvTranspose finale (rife_fused_finish_conv) : sur F et des poids aléatoires, contre la
// fin sur Y calculé en double depuis les mêmes, arrondi en FP16 (ses 20 canaux). compact : le flot accumulé
// du dernier bloc, quatre valeurs par pixel (rife_fused_glue_conv).
void compare_finish_conv(NetRig& rig, const kernels::RifeFusedPlan& plan, int h, int w, const Buffer& input,
                         const Buffer& compact, std::mt19937& rng) {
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
  // F rangé en Nhwc16, comme l'écrit le morceau du dernier bloc pour la fin par matrices (nhwc_output).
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
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish(*rig.pipelines, r, plan, h, w, motion, input.view(), compact.view(),
                                      y_buffer.view(), first.view(), mask.view(), kernels::RifeWarp::Bilinear,
                                      false, true);
    });
    const std::size_t count = (motion ? 4 : 3) * area;
    const std::vector<double> wanted = download_half(rig, first, count);
    const std::vector<double> wanted_mask = download_half(rig, mask, area);
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_conv(*rig.pipelines, r, h, w, motion, input.view(), compact.view(),
                                           feature_buffer.view(), tail_buffer.view(), kF, fused_first.view(),
                                           fused_mask.view(), kernels::RifeWarp::Bilinear, false, true);
    });
    score = psnr_of(download_half(rig, fused_first, count), wanted, worst);
    INFO("fin fondue, " << (motion ? "flot" : "image") << " : PSNR " << score << " dB, écart maximal "
                        << worst);
    CHECK(score >= 55.0);
    if (motion) {
      score = psnr_of(download_half(rig, fused_mask, area), wanted_mask, worst);
      INFO("fin fondue, masque : PSNR " << score << " dB, écart maximal " << worst);
      CHECK(score >= 55.0);
    }
    // La même fin par matrices coopératives, sur un appareil qui en a (pas lavapipe).
    const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
    if (!rig.target.matrix_units || subgroup == 0) continue;
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_matrix(*rig.pipelines, r, h, w, motion, input.view(), compact.view(),
                                             feature_buffer.view(), matrix_weights.view(), matrix_bias.view(),
                                             kF, fused_first.view(), fused_mask.view(),
                                             kernels::RifeWarp::Bilinear, false, true, subgroup);
    });
    const std::vector<double> planes_first = download_half(rig, fused_first, count);
    const std::vector<double> planes_mask = download_half(rig, fused_mask, area);
    score = psnr_of(planes_first, wanted, worst);
    INFO("fin par matrices, " << (motion ? "flot" : "image") << " : PSNR " << score << " dB, écart maximal "
                              << worst);
    CHECK(score >= 55.0);
    if (motion) {
      score = psnr_of(planes_mask, wanted_mask, worst);
      INFO("fin par matrices, masque : PSNR " << score << " dB, écart maximal " << worst);
      CHECK(score >= 55.0);
    }
    // F lu en Nhwc16 : les mêmes sommes, les mêmes octets.
    run(rig, [&](Recorder& r) {
      return record_rife_fused_finish_matrix(*rig.pipelines, r, h, w, motion, input.view(), compact.view(),
                                             feature_hwc_buffer.view(), matrix_weights.view(),
                                             matrix_bias.view(), kF, fused_first.view(), fused_mask.view(),
                                             kernels::RifeWarp::Bilinear, false, true, subgroup, true);
    });
    CHECK(download_half(rig, fused_first, count) == planes_first);
    if (motion) CHECK(download_half(rig, fused_mask, area) == planes_mask);
  }
}

void compare_kernels(NetRig& rig, const kernels::RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  REQUIRE(kernels::rife_fused_size_valid(plan, h, w));
  const kernels::ref::RifeFusedState state = random_state(plan, h, w, seed);
  const Buffer input = upload_half(rig, state.input);
  const Buffer encode = upload_half(rig, state.encode);
  std::vector<Buffer> y;
  std::vector<Buffer> x;
  std::vector<BufferView> y_views;
  // La colle lit les sources du warp rangées par pixel (rife_fused_pack.comp) et les Y rangés par phase.
  const Buffer sources = half_buffer(rig, std::size_t{16} * static_cast<std::size_t>(h * w));
  run(rig, [&](Recorder& r) {
    return record_rife_fused_pack_sources(*rig.pipelines, r, h, w, input.view(), encode.view(),
                                          sources.view());
  });
  for (int k = 0; k < plan.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims dims = kernels::rife_fused_y(plan, k, h, w);
    // Y_{N-1}, que seule lit la fin, reste en plans.
    y.push_back(
        upload_half(rig, k + 1 < plan.blocks ? by_phase(state.y[i], dims.height, dims.width) : state.y[i]));
    y_views.push_back(y.back().view());
    x.push_back(half_buffer(rig, static_cast<std::size_t>(kernels::rife_fused_x(plan, k, h, w).elements())));
  }
  INFO("plan " << plan.reduce[0] << "…" << plan.blocks << " blocs, " << w << "x" << h);
  double worst = 0.0;
  const auto check_block = [&](int k) {
    const auto dims = kernels::rife_fused_x(plan, k, h, w);
    const std::vector<double> got =
        download_half(rig, x[static_cast<std::size_t>(k)], static_cast<std::size_t>(dims.elements()));
    const double score = psnr_of(got, kernels::ref::rife_fused_block_input(state, k), worst);
    INFO("X" << k << " : PSNR " << score << " dB, écart maximal " << worst);
    CHECK(score >= 55.0);
  };
  run(rig, [&](Recorder& r) {
    return record_rife_fused_entry(*rig.pipelines, r, plan, h, w, input.view(), encode.view(), x[0].view());
  });
  check_block(0);
  for (int k = 1; k < plan.blocks; ++k) {
    run(rig, [&](Recorder& r) {
      return record_rife_fused_glue(*rig.pipelines, r, plan, h, w, k, input.view(), sources.view(),
                                    x[static_cast<std::size_t>(k)].view(),
                                    std::span<const BufferView>(y_views).first(static_cast<std::size_t>(k)));
    });
    check_block(k);
  }
  const kernels::ref::RifeFusedResult want = kernels::ref::rife_fused_finish(state);
  const auto last = static_cast<std::size_t>(plan.blocks - 1);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const Buffer image = half_buffer(rig, 3 * area);
  const Buffer flow = half_buffer(rig, 4 * area);
  const Buffer mask = half_buffer(rig, area);
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, plan, h, w, false, input.view(), x[last].view(),
                                    y[last].view(), image.view(), image.view());
  });
  double score = psnr_of(download_half(rig, image, want.image.size()), want.image, worst);
  INFO("image : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
  // Le warp de Catmull-Rom (RifeWarp, option) : même flot, même masque, l'image seule change.
  const kernels::ref::RifeFusedResult cubic =
      kernels::ref::rife_fused_finish(state, kernels::RifeWarp::CatmullRom);
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, plan, h, w, false, input.view(), x[last].view(),
                                    y[last].view(), image.view(), image.view(),
                                    kernels::RifeWarp::CatmullRom);
  });
  score = psnr_of(download_half(rig, image, cubic.image.size()), cubic.image, worst);
  INFO("image, warp Catmull-Rom : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, plan, h, w, true, input.view(), x[last].view(),
                                    y[last].view(), flow.view(), mask.view());
  });
  score = psnr_of(download_half(rig, flow, want.flow.size()), want.flow, worst);
  INFO("flot : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
  score = psnr_of(download_half(rig, mask, want.mask.size()), want.mask, worst);
  INFO("masque : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);

  // Le dernier bloc par la colle fondue (rife_fused_glue_conv) : sa première Conv sur X calculé à la volée,
  // contre la même Conv en double sur le X de référence ; puis la fin sur le flot compact qu'elle écrit.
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
  const Buffer compact = half_buffer(rig, 4 * area);
  run(rig, [&](Recorder& r) {
    return record_rife_fused_glue_conv(
        *rig.pipelines, r, plan, h, w, k, input.view(), sources.view(),
        std::span<const BufferView>(y_views).first(static_cast<std::size_t>(k)), params_buffer.view(), 16,
        conv.view(), compact.view());
  });
  const std::vector<double> want_conv =
      head_conv_of(head, kernels::ref::rife_fused_block_input(state, k), h, w);
  score = psnr_of(download_half(rig, conv, want_conv.size()), want_conv, worst);
  INFO("colle fondue, Conv : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
  // La même par matrices coopératives, sur un appareil qui en a (pas lavapipe) : même X, même flot écrit.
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
    const Buffer matrix_flow = half_buffer(rig, 4 * area);
    run(rig, [&](Recorder& r) {
      return record_rife_fused_glue_conv_matrix(
          *rig.pipelines, r, plan, h, w, k, input.view(), sources.view(),
          std::span<const BufferView>(y_views).first(static_cast<std::size_t>(k)), weights.view(),
          bias.view(), 16, matrix_conv.view(), matrix_flow.view(), subgroup);
    });
    score = psnr_of(download_half(rig, matrix_conv, want_conv.size()), want_conv, worst);
    INFO("colle fondue par matrices, Conv : PSNR " << score << " dB, écart maximal " << worst);
    CHECK(score >= 55.0);
    const std::vector<double> fma_flow = download_half(rig, compact, 4 * area);
    score = psnr_of(download_half(rig, matrix_flow, 4 * area), fma_flow, worst);
    INFO("colle fondue par matrices, flot : écart maximal " << worst);
    CHECK(worst == 0.0);
    // L'avant-dernier bloc, réduit de 2 (matrix_blocks) : X moyenné à la volée, sa Conv de 32 sorties.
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
      return record_rife_fused_glue_conv_matrix(
          *rig.pipelines, r, plan, h, w, before, input.view(), sources.view(),
          std::span<const BufferView>(y_views).first(static_cast<std::size_t>(before)), wide_weights.view(),
          wide_bias.view(), 32, before_conv.view(), matrix_flow.view(), subgroup);
    });
    score = psnr_of(download_half(rig, before_conv, want_before.size()), want_before, worst);
    INFO("avant-dernier bloc, colle fondue par matrices, Conv : PSNR " << score << " dB, écart maximal "
                                                                       << worst);
    CHECK(score >= 55.0);
  }
  run(rig, [&](Recorder& r) {
    return record_rife_fused_finish(*rig.pipelines, r, plan, h, w, true, input.view(), compact.view(),
                                    y[last].view(), flow.view(), mask.view(), kernels::RifeWarp::Bilinear,
                                    false, true);
  });
  score = psnr_of(download_half(rig, flow, want.flow.size()), want.flow, worst);
  INFO("flot compact : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);

  compare_finish_conv(rig, plan, h, w, input, compact, rng);
}

}  // namespace

TEST_CASE("RIFE fusionné : les noyaux de colle Vulkan suivent la référence CPU en double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kernels::RifeFusedPlan v425{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  const kernels::RifeFusedPlan v422{.blocks = 4, .reduce = {8, 4, 2, 1}};
  SECTION("4.25, 96x160") {
    compare_kernels(rig, v425, 96, 160, 1);
  }
  SECTION("4.22 lite, 96x160") {
    compare_kernels(rig, v422, 96, 160, 2);
  }
  // Y, deux fois F, rangé par pixel de F (kRifeYHalves) : une taille que le moteur prend
  // (rife_fused_size_valid), aux lignes et colonnes impaires de F au bloc 0.
  SECTION("4.25, taille non carrée et lignes impaires de blocs") {
    compare_kernels(rig, v425, 160, 224, 3);
  }
  SECTION("4.22 lite, 64x128") {
    compare_kernels(rig, v422, 64, 128, 4);
  }
}

TEST_CASE("RIFE fusionné : la queue d'un bloc faite par phases suit la ConvTranspose en double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::uint32_t subgroup = rife_fused_finish_matrix_subgroup(rig.target);
  if (!rig.target.matrix_units || subgroup == 0) SKIP("appareil sans matrices coopératives");
  // F de 9 × 37 : la dernière tuile de 16 colonnes et celle de quatre lignes débordent. 40 canaux sont rangés
  // au pas de 48, des NaN dans le bourrage, que la projection doit ignorer.
  const int ci = GENERATE(64, 40);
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
  const auto count = static_cast<std::size_t>(4 * h * w * kRifeYHalves);
  const Buffer y = upload_half(rig, std::vector<double>(count, 7.0));
  run(rig, [&](Recorder& r) {
    return record_rife_fused_project_matrix(*rig.pipelines, r, h, w, ci, feature.view(), y.view(),
                                            weights.view(), bias.view(), subgroup);
  });
  double worst = 0.0;
  const double score =
      psnr_of(download_half(rig, y, count), by_phase(conv_transpose_of(tail, f, h, w), 2 * h, 2 * w), worst);
  INFO(ci << " canaux : PSNR " << score << " dB, écart maximal " << worst);
  CHECK(score >= 55.0);
}

TEST_CASE("RIFE fusionné : la clé d'artefact Vulkan se relit", "[vk_backend][rife_fused]") {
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
