// Shot rhythm (media/shot_rhythm.h): the pair measured on the grid, the stream, a shot's sums in the cutter,
// and their passage through the shot cache.
#include "media/shot_rhythm.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "media/shot_cache.h"
#include "media/shot_cutter.h"

using namespace kirari::media;
using Catch::Approx;

namespace {

constexpr int kW = 128;
constexpr int kH = 72;
constexpr std::int64_t kFrame = 41'667;  // 24 im/s

std::vector<float> plane(float value) {
  return std::vector<float>(static_cast<std::size_t>(kW) * kH, value);
}

// An image of the same shot for the cutter: same light, only its rhythm changes.
ShotFrame frame(std::int64_t index, std::optional<RhythmPair> rhythm) {
  ShotFrame f;
  f.pts_us = index * kFrame;
  f.histogram.at(32) = 1.0F;
  f.grid.fill(0.5F);
  f.mean = 0.5F;
  f.rhythm = rhythm;
  return f;
}

// An image of another light (another shot for the cutter): histogram and grid at level level.
ShotFrame lit(std::int64_t index, float level, std::optional<RhythmPair> rhythm) {
  ShotFrame f = frame(index, rhythm);
  f.histogram.fill(0.0F);
  f.histogram.at(static_cast<std::size_t>(level * 63.0F)) = 1.0F;
  f.grid.fill(level);
  f.mean = level;
  return f;
}

}  // namespace

TEST_CASE("rythme : paire, plan en deux et cache", "[media][shots]") {
  // A pair: the left half moves by 20 codes, the right keeps a grain of 1 code.
  std::vector<float> a = plane(0.5F);
  std::vector<float> b = a;
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x)
      b[static_cast<std::size_t>(y * kW + x)] += (x < kW / 2 ? 20.0F : 1.0F) / 255.0F;
  }
  const std::optional<RhythmPair> pair = rhythm_pair_of(a, b, kW, kH);
  REQUIRE(pair);
  CHECK(pair->changed == Approx(0.5F));
  CHECK(pair->grain == Approx(1.0F).margin(0.01));
  CHECK_FALSE(held_pair(*pair));
  CHECK(strong_pair(*pair));  // half the image: a big change, without flow
  CHECK_FALSE(rhythm_pair_of(a, std::vector<float>(3, 0.0F), kW, kH));

  // The probe: nothing for the first image nor after a jump.
  RhythmProbe probe;
  CHECK_FALSE(probe.push(a, kW, kH));
  CHECK(probe.push(b, kW, kH));
  probe.reset();
  CHECK_FALSE(probe.push(a, kW, kH));

  // A shot on twos: a new drawing every other image. The shot's first pair (that of its first image) does not
  // enter: it straddles the cut.
  const RhythmPair drawn{.changed = 0.2F, .grain = 0.5F};
  const RhythmPair held{.changed = 0.0F, .grain = 0.5F};
  ShotCutter cutter;
  std::vector<Shot> shots;
  const RhythmPair crossing{.changed = 1.0F, .grain = 9.0F};
  for (std::int64_t i = 0; i < 48; ++i) {
    const std::optional<RhythmPair> r =
        i == 0 ? std::optional(crossing) : std::optional(i % 2 == 0 ? drawn : held);
    if (auto s = cutter.push(frame(i, r))) shots.push_back(*s);
  }
  for (const Shot& s : cutter.finish(48 * kFrame)) shots.push_back(s);
  REQUIRE(shots.size() == 1);
  const ShotRhythm& rhythm = shots.front().rhythm;
  CHECK(rhythm.pairs == 47);
  CHECK(rhythm.held == 24);
  CHECK(drawing_cadence(rhythm) == Approx(47.0F / 23.0F));
  CHECK(rhythm.changed == Approx(0.2F));
  CHECK(rhythm.grain == Approx(0.5F));
  CHECK(rhythm.strong == 0);

  // The cache keeps the rhythm.
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-rhythm";
  std::filesystem::remove_all(dir);
  const std::string key = "dddddddddddddddd";
  REQUIRE(save_shot_cache(dir, key, shots, true));
  const std::optional<CachedShots> back = load_shot_cache(dir, key);
  REQUIRE(back);
  REQUIRE(back->shots.size() == 1);
  CHECK(back->shots.front().rhythm == rhythm);
  std::filesystem::remove_all(dir);
}

TEST_CASE("rythme : bandes noires et plan court fondu", "[media][shots]") {
  // A 2.39:1 source: a quarter of the lines in black bars. The grain is read on the image alone, not diluted
  // by the bars; an all-black pair changes nothing.
  std::vector<float> a = plane(0.5F);
  for (int y = 0; y < kH; ++y) {
    if (y >= 8 && y < kH - 8) continue;
    for (int x = 0; x < kW; ++x) a[static_cast<std::size_t>(y * kW + x)] = 0.0F;
  }
  std::vector<float> b = a;
  for (int y = 8; y < kH - 8; ++y) {
    for (int x = 0; x < kW; ++x) b[static_cast<std::size_t>(y * kW + x)] += 2.0F / 255.0F;
  }
  const std::optional<RhythmPair> boxed = rhythm_pair_of(a, b, kW, kH);
  REQUIRE(boxed);
  CHECK(boxed->changed == Approx(0.0F));
  CHECK(boxed->grain == Approx(2.0F).margin(0.01));
  const std::optional<RhythmPair> black = rhythm_pair_of(plane(0.0F), plane(0.0F), kW, kH);
  REQUIRE(black);
  CHECK(black->changed == 0.0F);
  CHECK(black->grain == 0.0F);

  // A (24 images), B (3 images, too short: merged into A), then C (24 images). B's pairs do not pass to C:
  // its pair marked strong counts nowhere in C.
  const RhythmPair calm{.changed = 0.0F, .grain = 0.5F};
  const RhythmPair loud{.changed = 1.0F, .grain = 0.5F};
  ShotCutter cutter;
  std::vector<Shot> shots;
  std::int64_t i = 0;
  const auto push = [&](float level, const RhythmPair& r) {
    if (auto s = cutter.push(lit(i, level, r))) shots.push_back(*s);
    ++i;
  };
  for (int k = 0; k < 24; ++k) push(0.5F, calm);
  for (int k = 0; k < 3; ++k) push(0.2F, loud);
  for (int k = 0; k < 24; ++k) push(0.9F, calm);
  for (const Shot& s : cutter.finish(i * kFrame)) shots.push_back(s);
  REQUIRE(shots.size() == 2);
  CHECK(shots.back().start_us == 27 * kFrame);
  CHECK(shots.back().rhythm.pairs == 23);
  CHECK(shots.back().rhythm.strong == 0);
}
