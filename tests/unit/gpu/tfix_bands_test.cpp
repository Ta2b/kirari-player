// The turns and the bands of a TemporalFix window (nets/tfix/bands.h), without CUDA, for other cards than the
// ones that the parity tests run on: the launches of each band replayed, for what they write and what they
// read.
#include <algorithm>
#include <cstdint>
#include <format>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/tfix/bands.h"

namespace kirari::gpu::cuda::tfix {
namespace {

struct Card {
  int sms;
  std::int64_t megabytes;
};

// An RTX 2080, an RTX 3080, an RTX 4060, an RTX 4070 Ti, an RTX 4090, an RTX 5090.
constexpr Card kCards[] = {{46, 4}, {68, 5}, {24, 24}, {60, 48}, {128, 72}, {170, 96}};

std::vector<Band> bands_on(const Card& card, int height, int width) {
  return bands_of(height, width, card.sms, card.megabytes << 20);
}

// Whether each strip of the head and of the blend is done once, in order, after what it reads.
bool complete(const std::vector<Band>& bands, int height, int width) {
  int strips = 0, blended = 0;
  bool good = height > 0;
  for (const Band& band : bands) {
    good = good && band.first == strips && band.strips > 0 && band.blend_first == blended &&
           band.blend_strips >= 0 && band.left >= -1 && band.left + band.columns <= width + 1;
    for (int s = band.first; s < band.first + band.strips; ++s)
      for (int x = s * kHeadStrip - kHeadAround; x < (s + 1) * kHeadStrip + kHeadAround; ++x) {
        const int column = std::clamp(x, -1, width);  // as the head's kernel reads them
        good = good && column >= band.left && column < band.left + band.columns;
      }
    strips += band.strips;
    blended += band.blend_strips;
    // The confidences are there up to the last strip of the head.
    if (band.blend_strips > 0)
      good = good && std::min(blended * kBlendStrip, width - 1) < strips * kHeadStrip;
  }
  return good && strips == (width + kHeadStrip - 1) / kHeadStrip &&
         blended == (width + kBlendStrip - 1) / kBlendStrip;
}

TEST_CASE("TemporalFix: a turn of supports leaves what the L2 holds, or takes them all",
          "[gpu][tfix_bands]") {
  constexpr int kAll = kernels::kTfixSupports;
  for (const Card& card : kCards)
    for (std::int64_t bytes = 1 << 16; bytes < 1 << 27; bytes += bytes / 8) {
      const std::int64_t cache = card.megabytes << 20;
      const int supports = supports_at_once(1 << 20, bytes, card.sms, cache);
      INFO(std::format("{} MB, {} bytes, {} supports", card.megabytes, bytes, supports));
      REQUIRE((supports > 0 && kAll % supports == 0));
      CHECK((supports * bytes <= cache || supports == 1 || supports == kAll));
      // A turn too small for the card.
      CHECK(supports_at_once(64, bytes, card.sms, cache) == kAll);
    }
}

TEST_CASE("TemporalFix: the turns of block 2 by card", "[gpu][tfix_bands]") {
  // At full size, 720p, 1080p and 1440p.
  const auto turns = [](const Card& card) {
    std::vector<int> supports;
    for (const std::int64_t height : {720, 1080, 1440}) {
      const std::int64_t pixels = height * height * 16 / 9;
      supports.push_back(supports_at_once(pixels / 64, 6 * pixels, card.sms, card.megabytes << 20));
    }
    return supports;
  };
  CHECK(turns({.sms = 46, .megabytes = 4}) == std::vector{6, 6, 6});    // RTX 2080
  CHECK(turns({.sms = 68, .megabytes = 5}) == std::vector{6, 6, 6});    // RTX 3080
  CHECK(turns({.sms = 24, .megabytes = 24}) == std::vector{3, 1, 1});   // RTX 4060
  CHECK(turns({.sms = 60, .megabytes = 48}) == std::vector{6, 2, 1});   // RTX 4070 Ti
  CHECK(turns({.sms = 128, .megabytes = 72}) == std::vector{6, 3, 2});  // RTX 4090
  CHECK(turns({.sms = 170, .megabytes = 96}) == std::vector{6, 6, 3});  // RTX 5090
}

TEST_CASE("TemporalFix: the bands do every strip once, after what it reads", "[gpu][tfix_bands]") {
  for (const Card& card : kCards)
    for (int height = 8; height <= 1080; height += 67)
      for (int width = 8; width <= 1920; width += 13) {
        INFO(std::format("{} SMs, {}x{}", card.sms, width, height));
        REQUIRE(complete(bands_on(card, height, width), height, width));
      }
}

TEST_CASE("TemporalFix: a band writes less than half of the L2, or the image is whole", "[gpu][tfix_bands]") {
  // 720p, 1080p and 1440p, at full size.
  for (const Card& card : kCards)
    for (const int height : {360, 540, 720}) {
      const std::vector<Band> bands = bands_on(card, height, height * 16 / 9);
      INFO(std::format("{} SMs, {} rows, {} bands", card.sms, height, bands.size()));
      CHECK((bands.size() == 1) == (card.megabytes < 24));
      if (bands.size() == 1) continue;
      const auto widest = std::ranges::max(bands, {}, &Band::columns).columns;
      CHECK(std::int64_t{2} * kPlanes * kernels::kTfixSupports * height * widest < card.megabytes << 20);
    }
}

}  // namespace
}  // namespace kirari::gpu::cuda::tfix
