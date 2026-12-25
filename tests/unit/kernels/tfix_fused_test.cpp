// The buffers of fused TemporalFix (spec/tfix_fused.h) and its reference (ref/tfix_fused.h).
#include "kernels/ref/tfix_fused.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/tfix_fused.h"

namespace kirari::kernels {
namespace {

// --- The buffers ---

constexpr int kH = 544;  // a half-size 1080p network
constexpr int kW = 960;

// The space of a buffer: from its start to the next one, alignment included.
std::size_t span_of(std::size_t begin, std::size_t next) {
  return next - begin;
}

TEST_CASE("TemporalFix: an input stored per pixel takes the stride of 16 or 32 channels",
          "[kernels][tfix_fused]") {
  constexpr TfixLayout planes = tfix_layout(kH, kW);
  // X_1 alone per pixel: 26 → 32 channels; X_0 and X_2 stay in planes, the head's input too.
  constexpr TfixLayout x1 = tfix_layout(kH, kW, 1U << 1);
  const auto points = [](int b) { return static_cast<std::size_t>(tfix_block_x(b, kH, kW).plane()); };
  CHECK(span_of(planes.x[1], planes.y[1]) == tfix_align(std::size_t{kTfixSupports} * kTfixX * points(1)));
  CHECK(span_of(x1.x[1], x1.y[1]) == tfix_align(std::size_t{kTfixSupports} * 32 * points(1)));
  CHECK(span_of(x1.x[0], x1.y[0]) == span_of(planes.x[0], planes.y[0]));
  CHECK(span_of(x1.x[2], x1.y[2]) == span_of(planes.x[2], planes.y[2]));
  CHECK(span_of(x1.conf_in, x1.moved) == span_of(planes.conf_in, planes.moved));

  // All inputs per pixel, outputs in planes.
  constexpr TfixLayout all = tfix_layout(kH, kW, 0b111U | kTfixHwcConf);
  CHECK(span_of(all.x[0], all.y[0]) == tfix_align(std::size_t{kTfixSupports} * 16 * points(0)));
  CHECK(span_of(all.x[2], all.y[2]) == tfix_align(std::size_t{kTfixSupports} * 32 * points(2)));
  // The head's input: one support.
  CHECK(span_of(all.conf_in, all.moved) == tfix_align(std::size_t{32} * points(2)));
  CHECK(span_of(all.y[2], all.conf_in) == span_of(planes.y[2], planes.conf_in));
}

TEST_CASE("TemporalFix: the texels of a kept frame follow one another where a texture may start",
          "[kernels][tfix_fused]") {
  for (const auto& [h, w] :
       {std::pair{1080, 1920}, std::pair{540, 960}, std::pair{38, 54}, std::pair{16, 16}}) {
    INFO(w << "x" << h);
    const TfixTexels t = tfix_texels(h, w);
    CHECK(t.image == 0);
    std::size_t end = tfix_texel_bytes(h, w);
    for (int i = 0; i < 2; ++i) {
      const auto at = static_cast<std::size_t>(i);
      const TfixDims level = tfix_level(i + 1, h, w);
      const std::size_t bytes = tfix_texel_bytes(level.height, level.width);
      CHECK(bytes >= static_cast<std::size_t>(level.plane()) * 4U);
      CHECK(t.colours[at] == end);
      CHECK(t.traits[at] == end + bytes);  // the two images of the features
      CHECK((t.colours[at] % kTfixTexelBase == 0 && t.traits[at] % kTfixTexelBase == 0));
      end += 3 * bytes;
    }
    CHECK(t.coarse == end);
    CHECK(t.bytes >= end + 2U * static_cast<std::size_t>(tfix_level(0, h, w).elements()));
    // The kept buffer, in planes of the working size, holds them wherever it starts.
    for (const bool half : {false, true}) {
      const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * (half ? 8U : 2U);
      const auto planes = static_cast<std::size_t>(tfix_packed_planes(h, w, half, true));
      CHECK(planes * plane >= t.bytes + kTfixTexelBase);
      CHECK((planes - 1) * plane < t.bytes + kTfixTexelBase);
    }
  }
  CHECK(tfix_packed_planes(1080, 1920, false, true) == 5);
  CHECK(tfix_packed_planes(540, 960, true, true) == 2);
  // Under Vulkan, level 8 alone.
  for (const auto& [h, w, half] :
       {std::tuple{1080, 1920, false}, {540, 960, true}, {16, 16, false}, {38, 54, true}})
    CHECK(tfix_packed_planes(h, w, half, false) == 1);
}

// --- The reference ---

constexpr int kHeight = 32, kWidth = 48;

// Frames that differ, features that vary, outputs of the blocks at zero.
ref::TfixFusedState state_of(int height, int width) {
  ref::TfixFusedState s{.height = height, .width = width, .images = {}, .traits = {}, .y = {}};
  const auto plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  for (std::size_t f = 0; f < s.images.size(); ++f) {
    const auto wave = [&](std::size_t i, double step) {
      return 0.5 + 0.3 * std::sin(step * static_cast<double>(i) + static_cast<double>(f));
    };
    for (std::size_t i = 0; i < kTfixImage * plane; ++i) s.images[f].push_back(wave(i, 0.21));
    for (std::size_t i = 0; i < kTfixTraits * plane; ++i) s.traits[f].push_back(wave(i, 0.13) - 0.5);
  }
  for (int b = 0; b < kTfixLevels; ++b)
    s.y.emplace_back(static_cast<std::size_t>(kTfixSupports * tfix_block_y(b, height, width).elements()),
                     0.0);
  return s;
}

// The last block returns this flow and this mask everywhere.
void returns(ref::TfixFusedState& s, double across, double down, double mask) {
  const auto points = static_cast<std::size_t>(tfix_block_y(2, s.height, s.width).plane());
  for (std::size_t k = 0; k < kTfixSupports; ++k)
    for (std::size_t i = 0; i < points; ++i) {
      double* const y = s.y[2].data() + k * kTfixY * points;
      y[i] = across;
      y[points + i] = down;
      y[2 * points + i] = mask;
    }
}

TEST_CASE("TemporalFix's reference: supports equal to the middle frame leave it as it is",
          "[kernels][tfix_fused]") {
  ref::TfixFusedState s = state_of(kHeight, kWidth);
  for (std::size_t f = 0; f < s.images.size(); ++f) {
    s.images[f] = s.images[kTfixCenter];
    s.traits[f] = s.traits[kTfixCenter];
  }
  const ref::TfixFusedConfidence seen = ref::tfix_fused_confidence(s);
  // Of the 25 channels of the head's input, the differences between the two and the flow are zero.
  const auto plane = static_cast<std::size_t>(tfix_level(2, kHeight, kWidth, 1).plane());
  for (const std::size_t c : {6U, 7U, 8U, 17U, 18U, 19U, 20U, 21U, 22U, 23U}) {
    INFO("channel " << c);
    CHECK(std::ranges::all_of(std::span(seen.input).subspan(c * plane, plane),
                              [](double v) { return std::abs(v) < 1e-12; }));
  }
  for (const double confidence : {-8.0, 0.0, 8.0}) {
    INFO("confidence " << confidence);
    const std::vector<double> image =
        ref::tfix_fused_image(s, std::vector<double>(kTfixSupports * plane, confidence));
    REQUIRE(image.size() == s.images[kTfixCenter].size());
    double worst = 0.0;
    for (std::size_t i = 0; i < image.size(); ++i)
      worst = std::max(worst, std::abs(image[i] - s.images[kTfixCenter][i]));
    CHECK(worst < 1e-9);
  }
}

TEST_CASE("TemporalFix's reference: a flow of whole pixels finds the frame it was moved by",
          "[kernels][tfix_fused]") {
  // Each support is the middle frame moved by two pixels: a flow of one point at half size.
  ref::TfixFusedState s = state_of(kHeight, kWidth);
  const std::vector<double> middle = s.images[kTfixCenter];
  for (std::size_t f = 0; f < s.images.size(); ++f) {
    if (f == kTfixCenter) continue;
    for (int c = 0; c < kTfixImage; ++c)
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) {
          const auto at = [&](int column) {
            return static_cast<std::size_t>((c * kHeight + y) * kWidth + std::clamp(column, 0, kWidth - 1));
          };
          s.images[f][at(x)] = middle[at(x - 2)];
        }
  }
  returns(s, 1.0, 0.0, 0.0);
  const auto plane = static_cast<std::size_t>(tfix_level(2, kHeight, kWidth, 1).plane());
  const std::vector<double> image = ref::tfix_fused_image(s, std::vector<double>(kTfixSupports * plane, 8.0));
  for (int c = 0; c < kTfixImage; ++c)
    for (int y = 0; y < kHeight; ++y)
      for (int x = 0; x < kWidth - 4; ++x) {
        const auto i = static_cast<std::size_t>((c * kHeight + y) * kWidth + x);
        REQUIRE(std::abs(image[i] - middle[i]) < 1e-9);
      }
}

}  // namespace
}  // namespace kirari::kernels
