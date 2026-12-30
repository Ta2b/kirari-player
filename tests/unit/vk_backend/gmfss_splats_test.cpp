// The splats of GMFSS's fusion in pieces (nets/gmfss/splats.h) against the reference (kernels/ref/gmfss.h):
// the images and the features of both sides at the three levels, where the GridNet reads them; two instants
// through the same recording; an image that stays still, motions that leave the image or are not numbers,
// hundreds of sources on one pixel, and more than the index follows.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/gmfss/splats.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/image.h"
#include "kernels/ref/gmfss.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

using kernels::PlaneF;

constexpr int kWidth = 96, kHeight = 64;
constexpr std::size_t kLevels = GmfssSplats::kLevels;
constexpr std::array<int, kLevels> kChannels{64, 128, 192};

enum class Moves { Drawn, Still, Together, All };

// What a side pushes at a level, for the reference.
struct Source {
  std::vector<PlaneF> planes;
  kernels::ref::SplatMotion motion;
};

struct Side {
  std::vector<PlaneF> image;
  std::array<Source, kLevels> levels;
};

PlaneF drawn_plane(std::mt19937& draw, int width, int height, float low, float high) {
  PlaneF plane(width, height);
  std::uniform_real_distribution<float> values(low, high);
  for (float& v : plane.data) v = kernels::ref::round_to_half(values(draw));
  return plane;
}

kernels::ref::SplatMotion motion_of(std::mt19937& draw, Moves moves, int width, int height) {
  if (moves == Moves::Still)
    return {.planes = {PlaneF(width, height), PlaneF(width, height),
                       drawn_plane(draw, width, height, -10.0F, 10.0F)}};
  // By up to a quarter of the image, some of them out of it.
  const float far_x = static_cast<float>(width) / 4.0F, far_y = static_cast<float>(height) / 4.0F;
  kernels::ref::SplatMotion motion{.planes = {drawn_plane(draw, width, height, -far_x, far_x),
                                              drawn_plane(draw, width, height, -far_y, far_y),
                                              drawn_plane(draw, width, height, -12.0F, 12.0F)}};
  // A block of 28 × 28 pixels, or the whole image, around a single place.
  const int block = moves == Moves::Together ? 28 : moves == Moves::All ? width : 0;
  for (int y = 0; y < std::min(block, height); ++y)
    for (int x = 0; x < std::min(block, width); ++x) {
      motion.planes[0].at(x, y) = static_cast<float>(width / 2 - x) + 0.25F;
      motion.planes[1].at(x, y) = static_cast<float>(height / 2 - y) + 0.5F;
    }
  if (moves != Moves::Drawn) return motion;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN(),
                  kInfinite = std::numeric_limits<float>::infinity();
  motion.planes[0].at(3, 2) = kNan;
  motion.planes[1].at(4, 2) = -kInfinite;
  motion.planes[2].at(5, 2) = kNan;
  motion.planes[2].at(6, 2) = kInfinite;
  return motion;
}

Side drawn_side(std::mt19937& draw, Moves moves) {
  Side side;
  for (int c = 0; c < kernels::kGmfssImagePlanes; ++c)
    side.image.push_back(drawn_plane(draw, kWidth, kHeight, 0.0F, 1.0F));
  for (std::size_t level = 0; level < kLevels; ++level) {
    const int width = kWidth >> level, height = kHeight >> level;
    side.levels[level].motion = motion_of(draw, moves, width, height);
    for (int c = 0; c < kChannels[level]; ++c)
      side.levels[level].planes.push_back(drawn_plane(draw, width, height, -2.0F, 2.0F));
  }
  return side;
}

// Planes one after the other, or by pixel, `stride` channels to a pixel.
std::vector<double> laid(const auto& planes, std::size_t stride) {
  const std::size_t area = planes[0].data.size();
  std::vector<double> out(std::max(stride, planes.size()) * area);
  for (std::size_t c = 0; c < planes.size(); ++c)
    for (std::size_t i = 0; i < area; ++i)
      out[stride == 0 ? c * area + i : i * stride + c] = static_cast<double>(planes[c].data[i]);
  return out;
}

struct Gap {
  double worst = 0.0;
  std::size_t wrong = 0;
};

// The sums are done in float in any order, then rounded to float16.
void compare(Gap& gap, double got, float want) {
  const double w = static_cast<double>(want), off = std::abs(got - w);
  gap.worst = std::max(gap.worst, off);
  if (!(off <= 0x1p-11 * std::abs(w) + 4e-6)) ++gap.wrong;
}

// What a rig pushes: the buffers of both sides, and the splats.
struct Pushed {
  std::vector<Buffer> buffers;
  std::array<GmfssSplats::Side, 2> sides;
  std::unique_ptr<GmfssSplats> splats;
};

Pushed pushed(NetRig& rig, const std::array<Side, 2>& sides, bool by_pixel) {
  Pushed out;
  const auto view = [&](const std::vector<double>& values) {
    out.buffers.push_back(upload_half(rig, values));
    return out.buffers.back().view();
  };
  for (std::size_t k = 0; k < 2; ++k) {
    out.sides[k].image = view(laid(sides[k].image, 0));
    for (std::size_t level = 0; level < kLevels; ++level) {
      const Source& source = sides[k].levels[level];
      out.sides[k].features[level] = view(laid(source.planes, source.planes.size()));
      out.sides[k].motions[level] = view(laid(source.motion.planes, 0));
    }
  }
  out.splats = require_value(GmfssSplats::create(*rig.context, *rig.memory, kHeight, kWidth, by_pixel));
  return out;
}

void play(NetRig& rig, const Pushed& pushed, const std::vector<double>& middle, float t) {
  const GmfssSplats& splats = *pushed.splats;
  write_half(rig, splats.middle(), middle);
  run_recorded(rig, [&](Recorder& r) {
    const auto word = r.parameter(std::bit_cast<std::uint32_t>(t));
    return word ? splats.record_instant(r, *rig.pipelines, *word) : Done(std::unexpected(word.error()));
  });
  run_recorded(rig, [&](Recorder& r) -> Done {
    r.beside(splats.pieces(*rig.pipelines, pushed.sides));
    if (auto ok = r.settle(); !ok) return ok;
    return splats.record_images(r, *rig.pipelines, pushed.sides);
  });
}

std::vector<PlaneF> splatted(const std::vector<PlaneF>& planes, const kernels::ref::SplatMotion& motion,
                             int side, float t) {
  auto out = kernels::ref::soft_splat(planes, motion, kernels::gmfss_side_time(side, t));
  if (!out) FAIL(out.error().detail);
  return std::move(*out);
}

// The three images, then the features at each level, against the reference.
void check_images(NetRig& rig, const Pushed& pushed, const std::array<Side, 2>& sides,
                  const std::vector<PlaneF>& middle, float t, bool by_pixel) {
  const std::vector<double> got = read_half(rig, pushed.splats->grid()[0]);
  const std::size_t area = static_cast<std::size_t>(kWidth) * kHeight, stride = by_pixel ? 16 : 9;
  REQUIRE(got.size() == stride * area);
  std::vector<PlaneF> want;
  for (std::size_t k = 0; k < 2; ++k) {
    const auto image = splatted(sides[k].image, sides[k].levels[0].motion, static_cast<int>(k), t);
    want.insert(want.end(), image.begin(), image.end());
    if (k == 0) want.insert(want.end(), middle.begin(), middle.end());
  }
  Gap gap;
  for (std::size_t c = 0; c < stride; ++c)
    for (std::size_t i = 0; i < area; ++i)
      compare(gap, got[by_pixel ? stride * i + c : c * area + i], c < want.size() ? want[c].data[i] : 0.0F);
  INFO("images: largest gap " << gap.worst);
  CHECK(gap.wrong == 0);
}

void check_features(NetRig& rig, const Pushed& pushed, const std::array<Side, 2>& sides, float t) {
  for (std::size_t level = 0; level < kLevels; ++level) {
    const std::vector<double> got = read_half(rig, pushed.splats->grid()[1 + level]);
    const auto channels = static_cast<std::size_t>(kChannels[level]);
    const std::size_t area = sides[0].levels[level].planes[0].data.size();
    REQUIRE(got.size() == 2 * channels * area);
    Gap gap;
    for (std::size_t k = 0; k < 2; ++k) {
      const Source& source = sides[k].levels[level];
      const auto want = splatted(source.planes, source.motion, static_cast<int>(k), t);
      for (std::size_t c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < area; ++i)
          compare(gap, got[2 * channels * i + k * channels + c], want[c].data[i]);
    }
    INFO("features at level " << level + 1 << ": largest gap " << gap.worst);
    CHECK(gap.wrong == 0);
  }
}

}  // namespace

TEST_CASE("GMFSS in pieces: the splats against the reference", "[vk_backend][gmfss][splats]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  std::mt19937 draw(23);
  const std::pair<Moves, const char*> kCases[]{
      {Moves::Drawn, "drawn"}, {Moves::Still, "still"}, {Moves::Together, "784 sources together"}};
  for (const auto& [moves, name] : kCases) {
    const std::array sides{drawn_side(draw, moves), drawn_side(draw, moves)};
    std::vector<PlaneF> middle;
    for (int c = 0; c < kernels::kGmfssImagePlanes; ++c)
      middle.push_back(drawn_plane(draw, kWidth, kHeight, 0.0F, 1.0F));
    for (const bool by_pixel : {false, true}) {
      const Pushed all = pushed(rig, sides, by_pixel);
      // The end of an instant is where the images arrive: all the sources that go together are there.
      for (const float t : {0.375F, 1.0F}) {
        INFO(name << ", t = " << t << (by_pixel ? ", images by pixel" : ", images in planes"));
        play(rig, all, laid(middle, 0), t);
        check_images(rig, all, sides, middle, t, by_pixel);
        check_features(rig, all, sides, t);
      }
    }
  }
}

TEST_CASE("GMFSS in pieces: a pixel that more sources reach than are followed keeps a mean of them",
          "[vk_backend][gmfss][splats]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  std::mt19937 draw(29);
  const std::array sides{drawn_side(draw, Moves::All), drawn_side(draw, Moves::All)};
  static_assert(kWidth * kHeight > kernels::kGmfssFollowed);
  const Pushed all = pushed(rig, sides, true);
  play(rig, all, laid(sides[0].image, 0), 1.0F);
  const std::vector<double> got = read_half(rig, all.splats->grid()[1]);
  // The four pixels around the place where the first side goes.
  for (const int down : {0, 1})
    for (const int right : {0, 1}) {
      const auto pixel = static_cast<std::size_t>((kHeight / 2 + down) * kWidth + kWidth / 2 + right);
      double low = 2.0, high = -2.0;
      for (std::size_t c = 0; c < 64; ++c) {
        low = std::min(low, got[128 * pixel + c]);
        high = std::max(high, got[128 * pixel + c]);
      }
      INFO("from " << low << " to " << high);
      CHECK(low > -2.0);
      CHECK(high < 2.0);
      CHECK(high > low);
    }
}

}  // namespace kirari::gpu::vk::test
