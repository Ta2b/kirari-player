// The light the flash limiter judges, in the cells of the pre-analysis (media/flash_cells.h) and in the zones
// of the analysis at ingestion (media/shot_cutter.h): that of the whole image, whatever the black bars the
// measure finds, and never under the real one.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "kernels/image.h"
#include "kernels/ref/frame_stats.h"
#include "kernels/ref/transfer.h"
#include "kernels/spec/frame_stats.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"
#include "media/live_scenes.h"
#include "media/shot_cutter.h"

namespace {

namespace fs = kirari::kernels::frame_stats;
namespace ref = kirari::kernels::ref;
using Catch::Approx;
using kirari::kernels::FrameStats;
using kirari::kernels::FrameTransfer;
using kirari::kernels::Rgb;
using kirari::kernels::RgbImage;
using kirari::media::FlashCells;
using kirari::media::FlashGuard;
using kirari::media::LiveScenes;

constexpr std::int64_t kFrameUs = 41'667;  // 24 fps

// The code of a gray of `nits` cd/m², on IRIS's sRGB curve in SDR.
float code_of(float nits, FrameTransfer transfer) {
  switch (transfer) {
    case FrameTransfer::Pq:
      return ref::pq_inverse_eotf(nits);
    case FrameTransfer::Hlg:
      return ref::hlg_oetf(std::pow(nits / fs::kHlgPeakNits, 1.0F / 1.2F));
    case FrameTransfer::Sdr:
      break;
  }
  return ref::srgb_inverse_eotf(nits / fs::kSdrWhiteNits);
}

// An image of the analysis grid, each point from its place.
RgbImage image_of(const std::function<Rgb(int, int)>& at) {
  RgbImage image(fs::kGridW, fs::kGridH);
  for (int y = 0; y < fs::kGridH; ++y) {
    for (int x = 0; x < fs::kGridW; ++x) {
      const Rgb c = at(x, y);
      image.planes[0].at(x, y) = c.r;
      image.planes[1].at(x, y) = c.g;
      image.planes[2].at(x, y) = c.b;
    }
  }
  return image;
}

RgbImage gray_of(FrameTransfer transfer, const std::function<float(int, int)>& nits) {
  return image_of([&](int x, int y) {
    const float v = code_of(nits(x, y), transfer);
    return Rgb{.r = v, .g = v, .b = v};
  });
}

FrameStats stats_of(const RgbImage& image, FrameTransfer transfer) {
  const auto counts = ref::frame_counts(image, transfer);
  REQUIRE(counts);
  return ref::frame_stats_of(*counts);
}

FlashCells cells_of(const RgbImage& image, FrameTransfer transfer) {
  return kirari::media::flash_cells_of(image.planes[0].data, image.planes[1].data, image.planes[2].data,
                                       transfer);
}

double mean_of(const FlashCells& cells) {
  REQUIRE_FALSE(cells.empty());
  return std::accumulate(cells.nits.begin(), cells.nits.end(), 0.0) / static_cast<double>(cells.nits.size());
}

// The mean light of an image, point by point.
double light_of(const RgbImage& image, FrameTransfer transfer) {
  const bool sdr = transfer == FrameTransfer::Sdr;
  const Rgb weight =
      sdr ? Rgb{.r = 0.2126F, .g = 0.7152F, .b = 0.0722F} : Rgb{.r = 0.2627F, .g = 0.6780F, .b = 0.0593F};
  double sum = 0.0;
  for (int y = 0; y < fs::kGridH; ++y) {
    for (int x = 0; x < fs::kGridW; ++x) {
      const Rgb e = image.at(x, y);
      const Rgb n = sdr ? Rgb{.r = fs::kSdrWhiteNits * ref::srgb_eotf(e.r),
                              .g = fs::kSdrWhiteNits * ref::srgb_eotf(e.g),
                              .b = fs::kSdrWhiteNits * ref::srgb_eotf(e.b)}
                        : ref::frame_nits(e, transfer);
      sum += (weight.r * n.r) + (weight.g * n.g) + (weight.b * n.b);
    }
  }
  return sum / (fs::kGridW * fs::kGridH);
}

double zones_mean_of(const RgbImage& image, FrameTransfer transfer) {
  return mean_of(
      kirari::media::zone_cells_of(kirari::media::shot_frame_of(0, stats_of(image, transfer), transfer)));
}

// The character: a still rectangle in the middle, a third of the image.
bool on_subject(int x, int y) {
  return x >= 40 && x < 88 && y >= 6 && y < 70;
}

// Points of light that drift around it, smaller than a step of the grid: each shows or not on an image.
bool on_ember(int x, int y, int image, int embers) {
  for (int k = 0; k < embers; ++k) {
    const double u = std::fmod((0.137 * (k + 1)) + (0.0031 * (k + 2) * image), 1.0);
    const double v = std::fmod((0.311 * (k + 1)) + (0.0047 * (k + 1) * image), 1.0);
    const double dx = (u * fs::kGridW) - (x + 0.5);
    const double dy = (v * fs::kGridH) - (y + 0.5);
    if (std::abs(dx) < 0.3 && std::abs(dy) < 0.3) return true;
  }
  return false;
}

RgbImage embers_at(int image, int embers, float nits, FrameTransfer transfer) {
  return gray_of(transfer, [&](int x, int y) {
    if (on_subject(x, y)) return nits;
    return on_ember(x, y, image, embers) ? 80.0F : 0.0F;
  });
}

}  // namespace

TEST_CASE("flash light: a point of light at the edge does not move the light of the picture",
          "[flash_light]") {
  const FrameTransfer transfer = GENERATE(FrameTransfer::Sdr, FrameTransfer::Pq, FrameTransfer::Hlg);
  CAPTURE(static_cast<int>(transfer));
  const auto scene = [&](bool spark) {
    return gray_of(transfer, [&](int x, int y) {
      if (on_subject(x, y)) return 100.0F;
      return spark && x == 2 && y == 3 ? 100.0F : 0.0F;
    });
  };
  const RgbImage alone = scene(false);
  const RgbImage with = scene(true);
  // The bars the measure finds do change.
  REQUIRE(stats_of(alone, transfer).left > stats_of(with, transfer).left);
  const FlashCells before = cells_of(alone, transfer);
  const FlashCells after = cells_of(with, transfer);
  const std::size_t middle = (4 * static_cast<std::size_t>(kirari::media::kFlashCellsW)) + 8;
  CHECK(before.nits.at(middle) == Approx(100.0F).epsilon(0.01));
  CHECK(after.nits.at(middle) == Approx(100.0F).epsilon(0.01));
  // At ingestion, the light of the whole image, with the bars its zones leave out.
  CHECK(zones_mean_of(alone, transfer) == Approx(mean_of(before)).epsilon(0.02));
  CHECK(zones_mean_of(with, transfer) == Approx(mean_of(after)).epsilon(0.02));
}

TEST_CASE("flash light: embers drifting around a still character on black are not flashes", "[flash_light]") {
  const FrameTransfer transfer = GENERATE(FrameTransfer::Sdr, FrameTransfer::Pq, FrameTransfer::Hlg);
  const int embers = GENERATE(3, 6, 12);
  const float nits = GENERATE(40.0F, 160.0F);
  CAPTURE(static_cast<int>(transfer), embers, nits);
  FlashGuard ahead;
  LiveScenes live;
  int flashing = 0, flashing_live = 0;
  std::vector<float> lefts;
  for (int i = 0; i < 240; ++i) {
    const RgbImage image = embers_at(i, embers, nits, transfer);
    const FrameStats stats = stats_of(image, transfer);
    lefts.push_back(stats.left);
    flashing += ahead.push(i * kFrameUs, cells_of(image, transfer)) ? 1 : 0;
    live.push(i * kFrameUs, stats, transfer);
    flashing_live += live.at(i * kFrameUs)->flashing || live.dim_at(i * kFrameUs) ? 1 : 0;
  }
  REQUIRE(std::ranges::min(lefts) < std::ranges::max(lefts));  // the bars found do move
  CHECK(flashing == 0);
  CHECK(flashing_live == 0);
}

TEST_CASE("flash light: a flash is judged on the whole image, within black bars too", "[flash_light]") {
  const FrameTransfer transfer = GENERATE(FrameTransfer::Sdr, FrameTransfer::Pq, FrameTransfer::Hlg);
  const int bar = GENERATE(0, 9, 18);  // rows of the grid, out of 72: the last one, half of the image
  CAPTURE(static_cast<int>(transfer), bar);
  const auto flashes = [&](float step_nits) {
    const float shown = step_nits * fs::kGridH / static_cast<float>(fs::kGridH - (2 * bar));
    FlashGuard ahead;
    LiveScenes live;
    bool found = false, found_live = false;
    for (int i = 0; i < 48; ++i) {
      const float nits = 5.0F + ((i / 2) % 2 == 1 ? shown : 0.0F);  // 6 Hz
      const RgbImage image =
          gray_of(transfer, [&](int, int y) { return y >= bar && y < fs::kGridH - bar ? nits : 0.0F; });
      found = ahead.push(i * kFrameUs, cells_of(image, transfer)) || found;
      live.push(i * kFrameUs, stats_of(image, transfer), transfer);
      found_live = live.at(i * kFrameUs)->flashing || found_live;
    }
    return std::pair(found, found_live);
  };
  CHECK(flashes(14.5F) == std::pair(true, true));
  CHECK(flashes(60.0F) == std::pair(true, true));
  CHECK(flashes(13.0F) == std::pair(false, false));
}

TEST_CASE("flash light: no measurement sees less light than the image has", "[flash_light]") {
  const FrameTransfer transfer = GENERATE(FrameTransfer::Sdr, FrameTransfer::Pq, FrameTransfer::Hlg);
  const float peak = GENERATE(20.0F, 100.0F, 203.0F);
  const float level = code_of(peak, transfer);
  CAPTURE(static_cast<int>(transfer), peak);
  const auto check = [&](std::string_view what, const std::function<Rgb(int, int)>& at) {
    CAPTURE(what);
    const RgbImage image = image_of(at);
    const double light = light_of(image, transfer);
    CHECK(mean_of(cells_of(image, transfer)) >= 0.99 * light);
    // The ingestion leaves out the edges it takes for black bars, a dark blue among them.
    CHECK(zones_mean_of(image, transfer) >= (0.97 * light) - 0.5);
  };
  const auto gray = [&](float v) { return Rgb{.r = v * level, .g = v * level, .b = v * level}; };
  check("a gradient", [&](int x, int) { return gray(static_cast<float>(x) / fs::kGridW); });
  check("a checkerboard", [&](int x, int y) { return gray((x + y) % 2 == 0 ? 1.0F : 0.0F); });
  check("the same between bars",
        [&](int x, int y) { return gray(y >= 9 && y < 63 && (x + y) % 2 == 0 ? 1.0F : 0.0F); });
  check("a dark scene", [&](int x, int y) { return gray(on_subject(x, y) ? 1.0F : 0.2F); });
  check("red", [&](int, int) { return Rgb{.r = level, .g = 0.0F, .b = 0.0F}; });
  check("green", [&](int, int) { return Rgb{.r = 0.0F, .g = level, .b = 0.0F}; });
  check("blue on white",
        [&](int x, int) { return x < 64 ? Rgb{.r = 0.0F, .g = 0.0F, .b = level} : gray(1.0F); });
}
