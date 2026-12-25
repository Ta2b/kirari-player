#include "fused_rig.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "worse.h"

namespace kirari::gpu::vk::test {

using kirari::test::worse;

double half_of(double v) {
  return static_cast<double>(kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(v))));
}

std::vector<double> halves_of(const std::vector<double>& values) {
  std::vector<double> out;
  out.reserve(values.size());
  for (const double v : values) out.push_back(half_of(v));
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

std::unique_ptr<Recording> run_recorded(NetRig& rig, const std::function<Done(Recorder&)>& body) {
  dirty_shared_memory(rig);
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_ok(body(recorder));
  std::unique_ptr<Recording> recording = require_value(recorder.finish());
  require_ok(rig.context->submit(*recording));
  // 60 s: under lavapipe, with validation and the other tests in parallel, a RIFE glue at 160 × 96 exceeded
  // the default 10 s (CI run 49485950608; 4 s alone, without validation).
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
  return recording;
}

namespace {

void copy_zone(NetRig& rig, const BufferView& from, const BufferView& to) {
  run_recorded(rig, [&](Recorder& r) {
    return r.commands([&](VkCommandBuffer cb) {
      const VkBufferCopy range{.srcOffset = from.offset, .dstOffset = to.offset, .size = to.size};
      rig.context->fn().vkCmdCopyBuffer(cb, from.buffer, to.buffer, 1, &range);
    });
  });
}

}  // namespace

void write_half(NetRig& rig, const BufferView& to, const std::vector<double>& values) {
  REQUIRE(to.size == 2 * values.size());
  copy_zone(rig, upload_half(rig, values).view(), to);
}

std::vector<double> read_half(NetRig& rig, const BufferView& from) {
  const Buffer copy = half_buffer(rig, from.size / 2);
  copy_zone(rig, from, copy.view());
  return download_half(rig, copy, from.size / 2);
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

std::vector<double> head_conv_of(const net::ConvHead& head, const std::vector<double>& x, int h, int w) {
  const int co = head.out_channels;
  const int ci = head.in_channels;
  const int oh = (h + 1) / 2;
  const int ow = (w + 1) / 2;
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

net::ConvHead random_conv(int in, int out, float alpha, std::mt19937& rng) {
  net::ConvHead conv{.out_channels = out, .in_channels = in, .weights = {}, .bias = {}, .alpha = alpha};
  std::normal_distribution<float> weight(0.F, 0.5F / std::sqrt(static_cast<float>(in))), bias(0.F, 0.2F);
  conv.weights.resize(static_cast<std::size_t>(in) * static_cast<std::size_t>(out) * 9);
  std::ranges::generate(conv.weights, [&] { return weight(rng); });
  conv.bias.resize(static_cast<std::size_t>(out));
  std::ranges::generate(conv.bias, [&] { return bias(rng); });
  return conv;
}

std::vector<double> convolved(const net::ConvHead& conv, const std::vector<double>& x, int h, int w,
                              int stride) {
  const auto in = static_cast<std::size_t>(conv.in_channels), wide = static_cast<std::size_t>(w);
  const std::size_t area = static_cast<std::size_t>(h) * wide;
  std::vector<double> y;
  for (std::size_t o = 0; o < static_cast<std::size_t>(conv.out_channels); ++o)
    for (int row = 0; row < h; row += stride)
      for (int column = 0; column < w; column += stride) {
        double sum = static_cast<double>(conv.bias[o]);
        for (int tap = 0; tap < 9; ++tap) {
          const int r = row - 1 + tap / 3, c = column - 1 + tap % 3;
          if (r < 0 || r >= h || c < 0 || c >= w) continue;
          const std::size_t at = static_cast<std::size_t>(r) * wide + static_cast<std::size_t>(c);
          for (std::size_t i = 0; i < in; ++i)
            sum += static_cast<double>(conv.weights[(o * in + i) * 9 + static_cast<std::size_t>(tap)]) *
                   x[i * area + at];
        }
        y.push_back(sum < 0. ? sum * static_cast<double>(conv.alpha) : sum);
      }
  return y;
}

TakenWeights uploaded(NetRig& rig, const std::expected<KernelWeights, Refusal>& matrix, int channels) {
  return require_value(take_weights(*rig.context, *rig.memory, matrix, channels));
}

}  // namespace kirari::gpu::vk::test
