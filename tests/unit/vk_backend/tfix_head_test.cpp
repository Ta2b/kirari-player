// The confidence head of fused TemporalFix in one launch (nets/tfix/head.h), without a model: random weights
// and inputs, against its three Convs in double. Images cut anywhere by the strips and by the cells of the
// kernel, and rows shared between any number of groups.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fused_rig.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/tfix/head.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/compute/buffer.h"
#include "kernels/spec/tfix_fused.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr std::size_t kSeen = kernels::kTfixSeen, kSupports = kernels::kTfixSupports;

net::ConvHead random_conv(int in, int out, float alpha, std::mt19937& rng) {
  net::ConvHead conv{.out_channels = out, .in_channels = in, .weights = {}, .bias = {}, .alpha = alpha};
  std::normal_distribution<float> weight(0.F, 0.5F / std::sqrt(static_cast<float>(in))), bias(0.F, 0.2F);
  conv.weights.resize(static_cast<std::size_t>(in) * static_cast<std::size_t>(out) * 9);
  std::ranges::generate(conv.weights, [&] { return weight(rng); });
  conv.bias.resize(static_cast<std::size_t>(out));
  std::ranges::generate(conv.bias, [&] { return bias(rng); });
  return conv;
}

// A 3 × 3 Conv in double, zeros outside, and its LeakyRelu, on planes of h × w.
std::vector<double> convolved(const net::ConvHead& conv, const std::vector<double>& x, int h, int w) {
  const auto in = static_cast<std::size_t>(conv.in_channels), wide = static_cast<std::size_t>(w);
  const std::size_t area = static_cast<std::size_t>(h) * wide;
  std::vector<double> y;
  for (std::size_t o = 0; o < static_cast<std::size_t>(conv.out_channels); ++o)
    for (int row = 0; row < h; ++row)
      for (int column = 0; column < w; ++column) {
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

// The head on six supports of a height × width network, by the kernel that the cut names.
void check_head(NetRig& rig, int height, int width, TfixHeadCut cut, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const net::ConvConfidence head{random_conv(kernels::kTfixConf, 32, 0.1F, rng),
                                 random_conv(32, 32, 0.1F, rng), random_conv(32, 1, 1.F, rng)};
  TfixWindow window{.size = {.height = height, .width = width},
                    .layout = kernels::tfix_layout(height, width, kernels::kTfixOwnHead),
                    .hwc = kernels::kTfixOwnHead,
                    .zone = {},
                    .frames = {}};
  REQUIRE(kernels::tfix_head_supports(height, width, window.hwc) == kernels::kTfixSupports);
  const kernels::TfixDims dims = kernels::tfix_level(2, height, width);
  const auto points = static_cast<std::size_t>(dims.plane());
  std::uniform_real_distribution<double> value(-1.5, 1.5);
  std::vector<double> zone(window.layout.elements, 1e4), want;
  for (std::size_t k = 0; k < kSupports; ++k) {
    std::vector<double> planes((kSeen + 1) * points, static_cast<double>(kernels::kTfixTime[k]));
    for (std::size_t c = 0; c < kSeen; ++c)
      for (std::size_t i = 0; i < points; ++i)
        planes[c * points + i] = zone[window.layout.conf_in + (k * points + i) * kSeen + c] =
            half_of(value(rng));
    for (const net::ConvHead& conv : head) planes = convolved(conv, planes, dims.height, dims.width);
    want.insert(want.end(), planes.begin(), planes.end());
  }
  const Buffer buffer = upload_half(rig, zone);
  window.zone = buffer.view();
  std::optional<Buffer> scratch;
  if (cut.matrices && cut.form == net::MatrixForm::Emulated) {
    scratch.emplace(require_value(
        Buffer::create(*rig.context, *rig.memory, cut.groups * kTfixHeadScratch, MemoryUse::Device)));
    cut.scratch = scratch->view();
  }
  const TakenWeights weights = uploaded(rig, tfix_head_weights(head, cut), 1);
  run_recorded(
      rig, [&](Recorder& r) { return record_tfix_fused_head(*rig.pipelines, r, window, 0, weights, cut); });
  const std::vector<double> after = download_half(rig, buffer, window.layout.elements);
  std::vector<double> got;
  const std::size_t next = kernels::tfix_conf_out(height, width);
  for (std::size_t k = 0; k < kSupports; ++k)
    for (std::size_t i = 0; i < next; ++i) {
      const std::size_t at = window.layout.conf_out + k * next + i;
      if (i < points)
        got.push_back(after[at]);
      else
        CHECK(after[at] == zone[at]);
    }
  // The rest of the zone is left as it was.
  CHECK(std::equal(after.begin(), after.begin() + static_cast<std::ptrdiff_t>(window.layout.conf_out),
                   zone.begin()));
  double worst = 0.;
  const double score = psnr_of(got, want, worst);
  INFO(std::format("{}x{}, {} groups, {}: PSNR {:.1f} dB, maximal deviation {:.5f}", dims.width, dims.height,
                   cut.groups, cut.matrices ? form_name(cut.form) : "halves", score, worst));
  // The sums stay in halves, the first two layers' through a Winograd: 56 to 60 dB here on packed halves, 66
  // to 70 on matrices.
  CHECK(score >= 54.);
}

}  // namespace

TEST_CASE("Fused TemporalFix: the head in one launch follows its three Convs in double",
          "[vk_backend][nets][tfix_fused][tfix_head][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  struct Size {
    int height, width;
    std::uint32_t groups;
  };
  // 67 × 101 points; smaller than a strip and than what a group reads ahead; the strips of a kernel exactly;
  // a column in the last strip, more groups than rows.
  const std::array sizes{Size{64, 96, 4},  Size{134, 202, 64}, Size{16, 16, 1},  Size{18, 104, 7},
                         Size{18, 112, 7}, Size{20, 54, 500},  Size{22, 114, 90}};
  std::uint32_t seed = 0;
  for (const Size& size : sizes) {
    check_head(rig, size.height, size.width, {.groups = size.groups}, ++seed);
    for (const net::MatrixForm form : matrix_forms(rig))
      check_head(rig, size.height, size.width,
                 {.matrices = true, .weights_columns = seed % 2 == 0, .groups = size.groups, .form = form},
                 seed);
  }
}

TEST_CASE("Fused TemporalFix: the head refuses layers that its kernels do not know",
          "[vk_backend][nets][tfix_head]") {
  std::mt19937 rng(1);
  const net::ConvConfidence head{random_conv(kernels::kTfixConf, 32, 0.1F, rng),
                                 random_conv(32, 32, 0.1F, rng), random_conv(32, 1, 1.F, rng)};
  net::Target target{
      .f16_storage = true, .f16_math = true, .max_shared_memory = 49152, .max_workgroup_invocations = 1024};
  auto cut = tfix_head_cut(target, head);
  REQUIRE(cut);
  CHECK_FALSE(cut->matrices);
  target.matrix_units = target.matrix_first = target.matrix_f16_acc = true;
  cut = tfix_head_cut(target, head);
  REQUIRE(cut);
  CHECK(cut->matrices);
  net::ConvConfidence wide = head;
  wide[1] = random_conv(32, 48, 0.1F, rng);
  CHECK_FALSE(tfix_head_cut(target, wide));
  CHECK_FALSE(tfix_head_weights(wide, *cut));
  net::ConvConfidence steep = head;
  steep[0].alpha = 2.F;
  CHECK_FALSE(tfix_head_cut(target, steep));
  // Too little shared memory for the matrices, then for any of them.
  target.max_shared_memory = 32768;
  cut = tfix_head_cut(target, head);
  REQUIRE(cut);
  CHECK_FALSE(cut->matrices);
  target.max_shared_memory = 16384;
  CHECK_FALSE(tfix_head_cut(target, head));
}

}  // namespace kirari::gpu::vk::test
