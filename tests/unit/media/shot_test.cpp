// The shot pre-analysis: percentiles, cutting (cuts, flashes, fades), timeline, measurement of an image and
// analysis of the shipped calibration video (eight still shots of 6 s).
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavutil/error.h>
}

#include "../../support/scratch_dir.h"
#include "clips.h"
#include "kernels/ref/frame_stats.h"
#include "media/demuxer.h"
#include "media/flash_guard.h"
#include "media/live_scenes.h"
#include "media/shot_cache.h"
#include "media/shot_cutter.h"
#include "media/shot_probe.h"
#include "media/shot_timeline.h"
#include "media/telecine.h"
#include "media/video_decoder.h"

using namespace kirari::media;
using Catch::Approx;

namespace {

constexpr std::int64_t kFrame = 41'667;  // 24 im/s

// An image of average luminance luma, its points spread over nine bins around it as in a real shot, with a
// grid pattern specific to the "framing".
ShotFrame flat(std::int64_t index, float luma, int framing = 0) {
  ShotFrame f;
  f.pts_us = index * kFrame;
  const float center = luma * kShotBins;
  float total = 0.0F;
  for (int b = 0; b < kShotBins; ++b) {
    const float w = std::max(0.0F, 5.0F - std::abs(static_cast<float>(b) + 0.5F - center));
    f.histogram.at(static_cast<std::size_t>(b)) = w;
    total += w;
  }
  for (float& part : f.histogram) part /= total;
  for (std::size_t i = 0; i < f.grid.size(); ++i)
    f.grid.at(i) = luma + (framing != 0 && (i + static_cast<std::size_t>(framing)) % 2 == 0 ? 0.3F : 0.0F);
  f.mean = luma;
  return f;
}

std::vector<Shot> cut(const std::vector<ShotFrame>& frames) {
  ShotCutter cutter;
  std::vector<Shot> shots;
  for (const ShotFrame& f : frames)
    if (auto s = cutter.push(f)) shots.push_back(*s);
  for (const Shot& s : cutter.finish(frames.back().pts_us + kFrame)) shots.push_back(s);
  return shots;
}

}  // namespace

TEST_CASE("shots: the light the grade reads of an image and of its shot", "[media][shots]") {
  // Every code once: the large bright flat areas are those above 70 % of white in light, code 0.862.
  ShotFrame even = flat(0, 0.5F);
  even.histogram.fill(1.0F / kShotBins);
  even.apl_nits = 80.0F;
  const ShotStats s = stats_of(even);
  CHECK(s.mean == 0.5F);
  CHECK(s.lit == Approx(1.0F - std::pow(0.7F, 1.0F / 2.4F)).margin(0.002));
  CHECK(s.apl_nits == 80.0F);
  // A shot has the average of its images.
  std::vector<ShotFrame> frames(48, even);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    frames.at(i).pts_us = static_cast<std::int64_t>(i) * kFrame;
    if (i % 2 == 1) frames.at(i).apl_nits = 100.0F;
  }
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 1);
  CHECK(shots.at(0).first.lit == Approx(s.lit));
  CHECK(shots.at(0).first.apl_nits == Approx(90.0F));
  CHECK(shots.at(0).apl_mean_nits == Approx(90.0F));
}

TEST_CASE("shots: a hard cut separates two shots, to the frame", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 48; ++i) frames.push_back(flat(i, 0.12F));
  for (int i = 48; i < 96; ++i) frames.push_back(flat(i, 0.65F, 1));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(0).start_us == 0);
  CHECK(shots.at(0).end_us == 48 * kFrame);
  CHECK(shots.at(1).start_us == 48 * kFrame);
  CHECK(shots.at(1).end_us == 96 * kFrame);
  CHECK_FALSE(shots.at(0).fade);
  CHECK(shots.at(0).first.mean == Approx(0.12F));
  CHECK(shots.at(1).first.mean == Approx(0.65F));
}

TEST_CASE("shots: two shots of the same brightness, framed differently, are cut", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 40; ++i) frames.push_back(flat(i, 0.4F, 0));
  for (int i = 40; i < 80; ++i) frames.push_back(flat(i, 0.4F, 1));
  REQUIRE(cut(frames).size() == 2);
}

TEST_CASE("shots: shot-reverse-shot of the same brightness and framing, other colors (P3.31)",
          "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 80; ++i) {
    ShotFrame f = flat(i, 0.4F);
    f.blue = i < 40 ? 0.02F : 0.15F;  // a red background, then a blue sky
    f.chroma = i < 40 ? 0.30F : 0.25F;
    frames.push_back(f);
  }
  REQUIRE(cut(frames).size() == 2);
}

TEST_CASE("shots: a one-frame flash is not a cut", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 60; ++i) frames.push_back(flat(i, i == 30 ? 0.95F : 0.15F));
  REQUIRE(cut(frames).size() == 1);
}

TEST_CASE("shots: a flash held two or three frames is not a cut (A42-02)", "[media][shots]") {
  for (const int held : {2, 3}) {
    CAPTURE(held);
    std::vector<ShotFrame> frames;
    for (int i = 0; i < 60; ++i) frames.push_back(flat(i, i >= 30 && i < 30 + held ? 0.95F : 0.15F));
    REQUIRE(cut(frames).size() == 1);
  }
  // Four images: a short shot, not a flash.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 60; ++i) frames.push_back(flat(i, i >= 30 && i < 34 ? 0.95F : 0.15F));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 3);
  CHECK(shots.at(1).start_us == 30 * kFrame);
  CHECK(shots.at(1).end_us == 34 * kFrame);
}

TEST_CASE("shots: a burst of cuts two frames apart keeps only one", "[media][shots]") {
  // A flash that opens over two images, then the next shot: two cuts two images apart (Re:Zero, 170 and 173).
  // The two-image shot merges into a neighbor; on a tie, the second cut remains.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 48; ++i) frames.push_back(flat(i, 0.15F));
  for (int i = 48; i < 50; ++i) frames.push_back(flat(i, 0.5F, 1));
  for (int i = 50; i < 100; ++i) frames.push_back(flat(i, 0.9F));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(0).end_us == 50 * kFrame);
  CHECK(shots.at(1).start_us == 50 * kFrame);
  CHECK(shots.at(1).end_us == 100 * kFrame);
}

TEST_CASE("shots: a montage of two-image shots keeps its erased cuts for the cut book", "[media][shots]") {
  // 50 calm images, two shots of two images, then a shot: the grade gets one boundary, but the shot that
  // swallowed the cuts at 50 and 52 says so, and the interpolation does not read "same shot" there.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 50; ++i) frames.push_back(flat(i, 0.3F));
  for (int i = 50; i < 52; ++i) frames.push_back(flat(i, 0.6F, 1));
  for (int i = 52; i < 54; ++i) frames.push_back(flat(i, 0.9F));
  for (int i = 54; i < 100; ++i) frames.push_back(flat(i, 0.2F, 1));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE_FALSE(shots.empty());
  bool erased_seen = false;
  for (const Shot& s : shots) {
    if (s.start_us <= 51 * kFrame && 52 * kFrame < s.end_us) CHECK(s.cut_inside);
    erased_seen = erased_seen || s.cut_inside;
  }
  CHECK(erased_seen);
  // A long shot without an erased cut does not say so.
  std::vector<ShotFrame> calm;
  for (int i = 0; i < 48; ++i) calm.push_back(flat(i, 0.15F));
  for (int i = 48; i < 100; ++i) calm.push_back(flat(i, 0.85F));
  for (const Shot& s : cut(calm)) CHECK_FALSE(s.cut_inside);
}

TEST_CASE("shots: a short first shot of the file keeps its cut", "[media][shots]") {
  // A logo of three images, then the episode: two shots, the logo is not swallowed by what follows.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 3; ++i) frames.push_back(flat(i, 0.5F));
  for (int i = 3; i < 60; ++i) frames.push_back(flat(i, 0.9F, 1));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(0).end_us == 3 * kFrame);
  CHECK(shots.at(1).start_us == 3 * kFrame);
}

TEST_CASE("shots: a short shot merges on the side of its weakest cut", "[media][shots]") {
  // A hard cut (0.15 → 0.85), two images, then a weak framing cut: the hard cut remains and the two images
  // join the next shot.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 48; ++i) frames.push_back(flat(i, 0.15F));
  for (int i = 48; i < 50; ++i) frames.push_back(flat(i, 0.85F));
  for (int i = 50; i < 100; ++i) frames.push_back(flat(i, 0.85F, 1));
  REQUIRE(frame_distance(frames.at(49), frames.at(50)) < frame_distance(frames.at(47), frames.at(48)));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(1).start_us == 48 * kFrame);
}

// A background scrolling on the grid: `speed` columns per drawing seen, each drawing held `held` images.
std::vector<ShotFrame> pan(int count, float speed, int held, int first = 0) {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < count; ++i) {
    ShotFrame f = flat(first + i, 0.4F);
    const float position = speed * static_cast<float>(i / held * held);
    for (std::size_t cell = 0; cell < f.grid.size(); ++cell) {
      const float x = (static_cast<float>(cell % kShotGrid) + position) / static_cast<float>(kShotGrid);
      f.grid.at(cell) = 0.25F + 0.3F * std::abs(2.0F * (x - std::floor(x)) - 1.0F);
    }
    frames.push_back(f);
  }
  return frames;
}

TEST_CASE("shots: a pan animated on ones, twos or threes stays one shot (A42-01)", "[media][shots]") {
  for (const float speed : {0.25F, 0.35F}) {
    for (const int held : {1, 2, 3}) {
      CAPTURE(speed, held);
      CHECK(cut(pan(96, speed, held)).size() == 1);
    }
  }
}

TEST_CASE("shots: a hard cut in held animation stays a cut, to the frame", "[media][shots]") {
  std::vector<ShotFrame> frames = pan(48, 0.25F, 3);
  for (int i = 48; i < 96; ++i) frames.push_back(flat(i, 0.85F, 1));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(0).end_us == 48 * kFrame);
  CHECK(shots.at(1).start_us == 48 * kFrame);
}

TEST_CASE("shots: a still shot forgets the threshold of the pan before it", "[media][shots]") {
  // Two seconds of still shot after a fast pan, then a modest cut (0.3 to 0.34 of distance): the threshold
  // raised by the pan no longer hides it.
  std::vector<ShotFrame> frames = pan(48, 0.35F, 1);
  const ShotFrame still = frames.back();
  for (int i = 48; i < 96; ++i) {
    ShotFrame f = still;
    f.pts_us = i * kFrame;
    frames.push_back(f);
  }
  for (int i = 96; i < 144; ++i) {
    ShotFrame f = still;
    f.pts_us = i * kFrame;
    for (float& cell : f.grid) cell += 0.13F;
    frames.push_back(f);
  }
  CHECK(frame_distance(frames.at(95), frames.at(96)) < 0.35F);
  REQUIRE(cut(frames).size() == 2);
}

// A cut's jump does not enter the threshold's median: in still shots, it would bring it to 0.6 for a second
// and a half and hide the less sharp cut that follows.
TEST_CASE("shots: a sharp cut does not hide a weaker one a second later", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 48; ++i) frames.push_back(flat(i, 0.12F, 0));
  for (int i = 48; i < 74; ++i) frames.push_back(flat(i, 0.65F, 1));   // 26 images, barely more than a second
  for (int i = 74; i < 122; ++i) frames.push_back(flat(i, 0.65F, 0));  // same light, other framing
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 3);
  CHECK(shots.at(1).start_us == 48 * kFrame);
  CHECK(shots.at(2).start_us == 74 * kFrame);
}

TEST_CASE("shots: a fade to black stays one shot, followed from start to end", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 72; ++i) frames.push_back(flat(i, 0.6F * (1.0F - static_cast<float>(i) / 72.0F)));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 1);
  CHECK(shots.at(0).fade);
  CHECK(shots.at(0).first.mean > shots.at(0).last.mean + 0.3F);
}

TEST_CASE("shots: a fight that speeds up stays one shot, the cut that follows it is seen", "[media][shots]") {
  // A calm shot, then a fight where each drawing changes color (0.21 of distance), one livelier (0.33): the
  // median of the last twenty-four distances stayed at the calm one and the lively drawing opened a shot
  // (Re:Zero, 451); the trend of the last eight follows the fight. A real cut ends it.
  std::vector<ShotFrame> frames = pan(48, 0.1F, 1);  // the calm: 0.04 from one drawing to the next
  for (ShotFrame& f : frames) f.chroma = 0.3F;
  float blue = 0.0F;
  for (int i = 48; i < 72; ++i) {
    blue += i == 55 ? 0.075F : 0.035F;  // the blue rises, the white of the bursts comes and goes
    ShotFrame f = frames.at(47);
    f.pts_us = i * kFrame;
    f.blue = blue;
    f.chroma = i % 2 == 0 ? 0.335F : 0.3F;
    frames.push_back(f);
  }
  CHECK(frame_distance(frames.at(54), frames.at(55)) > 0.3F);
  for (int i = 72; i < 120; ++i) frames.push_back(flat(i, 0.85F, 1));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(1).start_us == 72 * kFrame);
}

TEST_CASE("shots: a lively drawing just before a cut does not hide it", "[media][shots]") {
  // A least-squares line, pulled by this single drawing after seven calm ones, raised the threshold above the
  // following cut (Re:Zero, 649): the trend takes the median slope.
  std::vector<ShotFrame> frames = pan(40, 0.1F, 1);
  ShotFrame vivid = frames.back();
  vivid.pts_us = 40 * kFrame;
  vivid.chroma = 0.08F;  // 0.24 of distance
  frames.push_back(vivid);
  for (int i = 41; i < 80; ++i) {
    ShotFrame f = vivid;
    f.pts_us = i * kFrame;
    for (float& cell : f.grid) cell += 0.13F;  // 0.325 of distance
    frames.push_back(f);
  }
  CHECK(frame_distance(frames.at(40), frames.at(41)) < 0.35F);
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(1).start_us == 41 * kFrame);
}

TEST_CASE("shots: the first frame coming out of black opens a shot", "[media][shots]") {
  // A shot that fades out in two seconds, six black images, then another shot that fades in over two seconds:
  // each step stays under the threshold, and the whole made a single shot.
  const auto lit = [](int index, float light, int framing) {
    ShotFrame f = flat(index, 0.6F * light);
    for (std::size_t i = 0; i < f.grid.size(); ++i)
      f.grid.at(i) = light * (0.6F + ((i + static_cast<std::size_t>(framing)) % 2 == 0 ? 0.3F : 0.0F));
    return f;
  };
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 72; ++i)
    frames.push_back(lit(i, std::min(1.0F, 1.0F - static_cast<float>(i - 23) / 48.0F), 0));
  for (int i = 72; i < 78; ++i) frames.push_back(lit(i, 0.0F, 0));
  for (int i = 78; i < 150; ++i)
    frames.push_back(lit(i, std::min(1.0F, static_cast<float>(i - 77) / 48.0F), 1));
  REQUIRE(blank_frame(frames.at(74)));
  CHECK_FALSE(blank_frame(frames.at(30)));
  std::size_t opened = 78;
  while (blank_frame(frames.at(opened))) ++opened;
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 2);
  CHECK(shots.at(0).fade);
  CHECK(shots.at(1).start_us == static_cast<std::int64_t>(opened) * kFrame);
  CHECK(shots.at(1).fade);
}

TEST_CASE("shots: a one-frame black flash stays in the shot", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 60; ++i) frames.push_back(flat(i, i == 30 ? 0.0F : 0.5F, 1));
  REQUIRE(cut(frames).size() == 1);
}

TEST_CASE("shots: the timeline renders the shot of an instant, and interpolates a fade", "[media][shots]") {
  ShotTimeline timeline;
  Shot a{.start_us = 0, .end_us = 1'000'000};
  a.first.mean = 0.2F;
  a.last = a.first;
  Shot b{.start_us = 1'000'000, .end_us = 3'000'000, .fade = true};
  b.first.mean = 0.6F;
  b.last.mean = 0.0F;
  timeline.add(b);
  timeline.add(a);
  REQUIRE(timeline.at(500'000));
  CHECK(timeline.at(500'000)->stats.mean == Approx(0.2F));
  REQUIRE(timeline.at(2'000'000));
  CHECK(timeline.at(2'000'000)->stats.mean == Approx(0.3F));
  CHECK(timeline.at(999'999)->serial != timeline.at(1'000'000)->serial);
  CHECK_FALSE(timeline.at(3'000'000));
  CHECK(timeline.analyzed_until(0) == 3'000'000);
  // A shot cut by a start mid-video does not replace a whole shot.
  Shot partial{.start_us = 500'000, .end_us = 900'000, .cut_before = false};
  timeline.add(partial);
  CHECK(timeline.at(600'000)->start_us == 0);
}

TEST_CASE("shots: a shot resumed after a jump fills the gap instead of being thrown away (A42-03)",
          "[media][shots]") {
  // Playback jumps during the analysis: the current shot is closed at 210 s, which is not a cut. Back there,
  // the analysis starts again from the 208 s keyframe and returns the shot [208, 215), without a known cut
  // before it.
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 205'000'000});
  timeline.add(Shot{.start_us = 205'000'000, .end_us = 210'000'000});
  timeline.add(Shot{.start_us = 215'000'000, .end_us = 300'000'000});
  REQUIRE(timeline.first_gap_us() == 210'000'000);
  const std::uint64_t before = timeline.version();
  timeline.add(Shot{.start_us = 208'000'000, .end_us = 215'000'000, .cut_before = false});
  CHECK(timeline.first_gap_us() == 300'000'000);
  REQUIRE(timeline.at(212'000'000));
  CHECK(timeline.at(212'000'000)->start_us == 210'000'000);
  CHECK_FALSE(timeline.at(212'000'000)->cut_before);
  CHECK(timeline.at(209'000'000)->start_us == 205'000'000);  // the already known shot stays whole
  CHECK(timeline.version() != before);
}

// The images after the stop are in a shot analysed already: nothing else tells that it opens on a cut.
TEST_CASE("shots: an analysis stopped on a pending jump gives its cut", "[media][shots]") {
  // Three images still wait; the fourth has confirmed the cut, and the shot it opens is the known one.
  for (int after = 1; after <= 4; ++after) {
    CAPTURE(after);
    ShotCutter cutter;
    for (int i = 0; i < 50 + after; ++i) REQUIRE_FALSE(cutter.push(flat(i, i < 50 ? 0.2F : 0.7F)));
    const ShotCutter::Stopped stopped = cutter.stop((50 + after) * kFrame);
    CHECK(stopped.cut_us == 50 * kFrame);
    REQUIRE(stopped.shots.size() == 1);
    CHECK(stopped.shots.front().end_us == 50 * kFrame);
    CHECK_FALSE(stopped.shots.front().cut_inside);
  }
  // Nothing pending: the shot closes where the analysis stops.
  ShotCutter still;
  for (int i = 0; i < 50; ++i) REQUIRE_FALSE(still.push(flat(i, 0.2F)));
  const ShotCutter::Stopped stopped = still.stop(50 * kFrame);
  CHECK_FALSE(stopped.cut_us);
  REQUIRE(stopped.shots.size() == 1);
  CHECK(stopped.shots.front().end_us == 50 * kFrame);
}

TEST_CASE("shots: the shot that starts where a pass saw a cut opens on it", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 9'916'667});
  timeline.add(Shot{.start_us = 10'000'000, .end_us = 15'000'000, .cut_before = false});
  const std::uint64_t before = timeline.shots_version();
  timeline.open_on_cut(9'000'000, 9'500'000);  // no shot starts there
  CHECK(timeline.shots_version() == before);
  // Two images of the shot come before the keyframe its own pass started from: it starts with them.
  timeline.open_on_cut(9'916'667, 10'041'667);
  CHECK(timeline.shots_version() != before);
  REQUIRE(timeline.at(9'950'000));
  CHECK(timeline.at(9'950'000)->start_us == 9'916'667);
  CHECK(timeline.at(12'000'000)->start_us == 9'916'667);
  CHECK(timeline.at(12'000'000)->cut_before);
  CHECK_FALSE(timeline.shots().back().cut_inside);
  const std::uint64_t known = timeline.shots_version();
  timeline.open_on_cut(9'916'667, 10'041'667);  // known already
  timeline.open_on_cut(9'900'000, 10'041'667);  // the same cut, seen by another pass over a telecined film
  CHECK(timeline.shots_version() == known);
  // A cut already known just after this one ends up inside the shot.
  timeline.add(Shot{.start_us = 15'000'000, .end_us = 19'958'333});
  timeline.add(Shot{.start_us = 20'000'000, .end_us = 25'000'000});
  timeline.open_on_cut(19'958'333, 20'041'667);
  CHECK(timeline.at(20'000'000)->start_us == 19'958'333);
  CHECK(timeline.shots().back().cut_inside);
}

TEST_CASE("shots: the timeline version follows a replacement of equal count (A42-11)", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 1'000'000});
  timeline.add(Shot{.start_us = 1'200'000, .end_us = 2'000'000, .cut_before = false});
  const std::uint64_t before = timeline.version();
  timeline.add(Shot{.start_us = 1'000'000, .end_us = 2'000'000});  // the whole shot replaces the partial one
  CHECK(timeline.size() == 2);
  CHECK(timeline.version() != before);
  CHECK(timeline.at(1'500'000)->cut_before);
}

TEST_CASE("shots: the flash sequences of the timeline merge", "[media][shots]") {
  ShotTimeline timeline;
  CHECK_FALSE(timeline.flashing(500'000));
  timeline.add_flash({.from_us = 1'000'000, .until_us = 2'000'000});
  timeline.add_flash({.from_us = 5'000'000, .until_us = 6'000'000});
  timeline.add_flash({.from_us = 1'500'000, .until_us = 2'500'000});  // the same sequence, which extends
  CHECK(timeline.flashes() == std::vector<FlashSpan>{{1'000'000, 2'500'000}, {5'000'000, 6'000'000}});
  CHECK(timeline.flashing(1'000'000));
  CHECK(timeline.flashing(2'400'000));
  CHECK_FALSE(timeline.flashing(2'500'000));
  CHECK_FALSE(timeline.flashing(900'000));
  timeline.add_flash({.from_us = 3'000'000, .until_us = 3'000'000});  // empty: ignored
  CHECK(timeline.flashes().size() == 2);  // The dimming gains modify the timeline too.
  const std::uint64_t before = timeline.version();
  timeline.add_dims(std::vector<FlashDim>{{.pts_us = 1'200'000, .gain = 0.5F}});
  CHECK(timeline.version() != before);
}

TEST_CASE("shots: a pass over a known zone keeps the darker flash gain (F29-06)", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add_dims(std::vector<FlashDim>{{.pts_us = 1'000'000, .gain = 0.3F}});
  // Redecoded from the middle of the series, without the limiter's history: a weaker gain.
  timeline.add_dims(std::vector<FlashDim>{{.pts_us = 1'000'000, .gain = 0.7F}});
  REQUIRE(timeline.dim_at(1'000'000));
  CHECK(timeline.dim_at(1'000'000)->gain == Approx(0.3F));
}

TEST_CASE("shots: the pre-analysis marks a flash sequence from its first transition", "[media][shots]") {
  // What ShotProbe does image by image: the limiter on the image's zones, its sequences in the timeline. Two
  // calm seconds, one second of alternation at 6 Hz, then calm.
  ShotTimeline timeline;
  FlashGuard guard;
  for (int i = 0; i < 120; ++i) {
    const bool storm = i >= 48 && i < 72;
    ShotFrame frame = flat(i, 0.3F);
    frame.screen_nits = storm && (i / 2) % 2 == 1 ? 180.0F : 30.0F;
    guard.push(frame.pts_us, zone_cells_of(frame));
    if (const auto danger = guard.danger())
      timeline.add_flash({.from_us = danger->from_us, .until_us = danger->until_us});
  }
  REQUIRE(timeline.flashes().size() == 1);
  CHECK(timeline.flashes().front().from_us <= 51 * kFrame);  // the first transition, not the seventh
  CHECK(timeline.flashing(60 * kFrame));
  CHECK_FALSE(timeline.flashing(40 * kFrame));
  CHECK_FALSE(timeline.flashing(110 * kFrame));  // one second after the last transition, the ceiling goes
}

TEST_CASE("shots: the zones of a frame in cd/m² keep the light of the image", "[media][shots]") {
  // The zones' shape by the source's transfer, brought to the light of the whole image.
  for (const auto transfer : {kirari::kernels::FrameTransfer::Pq, kirari::kernels::FrameTransfer::Hlg}) {
    ShotFrame frame = flat(0, 0.5F);
    frame.transfer = transfer;
    frame.screen_nits = 40.0F;
    for (std::size_t i = 0; i < frame.grid.size(); ++i) frame.grid.at(i) = i < 4 ? 0.8F : 0.2F;
    const auto zones = zone_nits_of(frame);
    float sum = 0.0F;
    for (const float z : zones) sum += z;
    CHECK(sum / static_cast<float>(zones.size()) == Approx(40.0F));
    CHECK(zones.at(0) > 10.0F * zones.at(15));  // the bright quarter carries almost all the light
  }
  // SDR: the shape by IRIS's sRGB curve; the light of the image only sets the scale (texture and saturated
  // colors that a mean code underestimates).
  ShotFrame frame = flat(0, 0.1F);
  frame.grid.at(0) = 0.3F;
  frame.screen_nits = 5.0F;
  const auto zones = zone_nits_of(frame);
  CHECK(zones.at(0) / zones.at(1) == Approx(std::pow(0.355F / 0.155F, 2.4F)));
  frame.screen_nits *= 2.0F;
  CHECK(zone_nits_of(frame).at(0) == Approx(2.0F * zones.at(0)));
}

// The wait for a whole pre-analysis, in 100 ms steps: 5 min. Usually, it finishes in a few seconds. Under
// ASan, with the whole player in CI (ctest -j 3), it exceeded the previous minute. The loop exits as soon as
// it ends: nothing is slower when all goes well.
constexpr int kProbeWait = 3000;

TEST_CASE("shots: eighteen still shots of 6 s split into eighteen shots", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const auto shared = std::make_shared<ShotTimeline>();
  ShotTimeline& timeline = *shared;
  const auto probe = ShotProbe::start(clip, shared, 0);
  for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  REQUIRE(timeline.size() == 18);
  for (int i = 0; i < 18; ++i) {
    const auto shot = timeline.at(static_cast<std::int64_t>(i) * 6'000'000 + 3'000'000);
    REQUIRE(shot);
    // A cut at 6 s within one image (24 fps).
    CHECK(std::abs(shot->start_us - static_cast<std::int64_t>(i) * 6'000'000) <= 42'000);
    CHECK_FALSE(shot->fade);
  }
  // The first shot is a night, the fifth a bright scene.
  CHECK(timeline.at(3'000'000)->stats.mean < timeline.at(27'000'000)->stats.mean);
}

TEST_CASE("shots: the analysis that started from a jump comes back to fill the start", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const auto shared = std::make_shared<ShotTimeline>();
  ShotTimeline& timeline = *shared;
  const auto probe =
      ShotProbe::start(clip, shared, 30'000'000, ShotProbeOptions{.lead_us = 120'000'000, .pace = 0.0});
  for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  REQUIRE(timeline.at(40'000'000));
  CHECK(timeline.at(40'000'000)->start_us == Approx(36'000'000).margin(42'000));
  // The start, skipped at the beginning, is analyzed once the end is reached: the video is known whole.
  REQUIRE(timeline.at(10'000'000));
  CHECK(timeline.at(10'000'000)->start_us == Approx(6'000'000).margin(42'000));
  CHECK(timeline.first_gap_us() == timeline.end_us());
}

// A resume starts from the keyframe before it, often a cut: the pass that comes back to the start meets that
// cut on its last image.
TEST_CASE("shots: the cut where an analysis started from a jump is known in the end", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::ClipSpec{
      .name = "shots-resumed.mkv",
      .width = 160,
      .height = 90,
      .frames = 6 * 120,
      .frame_rate = {24, 1},
      .gop = 120,
      .shot_frames = 120,
      .shot_lumas = {30, 110, 205, 85, 45, 190},
  });
  const auto timeline = std::make_shared<ShotTimeline>();
  const auto probe = ShotProbe::start(clip, timeline, 12'000'000, ShotProbeOptions{.pace = 0.0});
  for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  REQUIRE(timeline->size() == 6);
  for (int i = 0; i < 6; ++i) {
    CAPTURE(i);
    const auto shot = timeline->at(i * 5'000'000 + 2'500'000);
    REQUIRE(shot);
    CHECK(shot->start_us == Approx(i * 5'000'000).margin(2'000));
    CHECK(shot->cut_before);
  }
  CHECK(timeline->first_gap_us() == timeline->end_us());
}

// The encoder puts a keyframe on a flash as on a cut: the pass that comes back to the start meets the flash
// where the known part begins, and has to see what follows to tell the two apart.
TEST_CASE("shots: a flash where an analysis started from a jump is not a cut", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::ClipSpec{
      .name = "shots-resumed-on-flash.mkv",
      .width = 160,
      .height = 90,
      .frames = 480,
      .frame_rate = {24, 1},
      .gop = 120,
      .shot_frames = 480,
      .shot_lumas = {70},
      .flash_images = {120, 121},
  });
  const auto analyse = [&](std::int64_t from_us) {
    const auto timeline = std::make_shared<ShotTimeline>();
    const auto probe = ShotProbe::start(clip, timeline, from_us, ShotProbeOptions{.pace = 0.0});
    for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE(probe->finished());
    REQUIRE_FALSE(probe->failure());
    CHECK(timeline->first_gap_us() == timeline->end_us());
    return timeline->shots();
  };
  CHECK(analyse(0).size() == 1);
  const std::vector<Shot> resumed = analyse(6'000'000);
  REQUIRE_FALSE(resumed.empty());
  CHECK(resumed.front().start_us == 0);
  for (std::size_t i = 1; i < resumed.size(); ++i) {
    CAPTURE(i, resumed.at(i).start_us);
    CHECK_FALSE(resumed.at(i).cut_before);
  }
}

// A network share that stops answering: playback starts again at the next jump, the analysis too.
TEST_CASE("shots: an analysis whose file stops answering resumes at the next jump", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const auto timeline = std::make_shared<ShotTimeline>();
  std::atomic<int> kept_whole = -1;
  ShotProbeOptions options{.pace = 0.0};
  options.read_fault = {.after_packets = 1000, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 100};
  options.on_stop = [&](const ShotTimeline&, bool complete) { kept_whole = complete ? 1 : 0; };
  auto probe = ShotProbe::start(clip, timeline, 0, options);
  const auto wait = [&](const auto& done) {
    for (int i = 0; i < kProbeWait && !done(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE(done());
  };
  wait([&] { return probe->finished(); });
  REQUIRE(probe->failure());
  CHECK(probe->failure()->recoverable);
  // Everything read before is known, the shot in progress included.
  const std::int64_t lost_us = timeline->first_gap_us();
  CHECK(lost_us == timeline->end_us());
  CHECK(lost_us > 41'000'000);
  CHECK(lost_us < 42'000'000);
  // The user goes back a little and plays on: the rest of the video follows.
  SECTION("in the known part") {
    probe->seek(20'000'000);
  }
  SECTION("beyond the place the file was lost at") {
    probe->seek(60'000'000);
  }
  SECTION("closed there") {
    probe.reset();
    CHECK(kept_whole == 0);  // the cache must not take this part for the whole video
    return;
  }
  wait([&] { return probe->finished() && timeline->first_gap_us() > 100'000'000; });
  CHECK_FALSE(probe->failure());
  CHECK(timeline->first_gap_us() == timeline->end_us());
  probe.reset();
  CHECK(kept_whole == 1);
}

// Ahead of playback, the analysis waits most of the time: a file lost meanwhile is only noticed at the jump.
TEST_CASE("shots: an analysis whose file is lost during a jump resumes at the next one", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const auto until = [](const auto& done) {
    for (int i = 0; i < kProbeWait && !done(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return done();
  };
  int lost_in_a_jump = 0;
  // The packets read for the lead, one more at each turn: the first turns lose the file before the wait, the
  // next ones in the jump, the last ones in what it reads.
  for (std::uint64_t packets = 240; packets < 248; ++packets) {
    CAPTURE(packets);
    const auto timeline = std::make_shared<ShotTimeline>();
    ShotProbeOptions options{.threads = 1, .lead_us = 10'000'000, .pace = 0.0};
    options.read_fault = {.after_packets = packets, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 50};
    const auto probe = ShotProbe::start(clip, timeline, 0, options);
    REQUIRE(until([&] { return probe->finished() || probe->frontier_us() > 10'000'000; }));
    if (probe->finished()) continue;
    probe->seek(60'000'000);
    REQUIRE(until([&] { return probe->finished(); }));
    REQUIRE(probe->failure());
    CHECK(probe->failure()->recoverable);
    CHECK(probe->frontier_us() == -1);
    ++lost_in_a_jump;
    probe->seek(62'000'000);  // the file answers again
    CHECK(until([&] { return probe->frontier_us() > 65'000'000; }));
    CHECK_FALSE(probe->failure());
  }
  CHECK(lost_in_a_jump > 0);
}

// An export reads the whole video before its first frame: no playhead comes to release the lead or the pace.
TEST_CASE("shots: a hurried analysis reaches the end without a playhead", "[media][shots]") {
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const auto shared = std::make_shared<ShotTimeline>();
  const auto probe = ShotProbe::start(clip, shared, 0, ShotProbeOptions{.lead_us = 10'000'000});
  for (int i = 0; i < kProbeWait && probe->frontier_us() <= 10'000'000; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->frontier_us() > 10'000'000);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  REQUIRE(probe->frontier_us() < 11'000'000);  // the lead is taken: it waits for the playhead
  probe->hurry(true);
  for (int i = 0; i < kProbeWait && probe->frontier_us() <= 20'000'000; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  REQUIRE(probe->frontier_us() > 20'000'000);
  // Given back to a playhead (the export left on the way): it waits again.
  probe->hurry(false);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const std::int64_t held = probe->frontier_us();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK(probe->frontier_us() == held);
  REQUIRE_FALSE(probe->finished());
  probe->hurry(true);
  for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  CHECK(shared->size() == 18);
  CHECK(shared->first_gap_us() == shared->end_us());
}

// The key names the file on disk: another value would analyse every known video again.
TEST_CASE("shots: the key of a video does not change with the version", "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-key-test";
  std::filesystem::create_directories(dir);
  const std::filesystem::path video = dir / "video.mkv";
  std::ofstream(video, std::ios::binary) << "video";
  using Clock = std::filesystem::file_time_type;
  std::filesystem::last_write_time(video, Clock(Clock::duration(132'000'000'000'000'000)));
  CHECK(shot_cache_key(video) == "119cc88a9b97fc0f");
  std::filesystem::remove_all(dir);
}

TEST_CASE("shots: the cache renders the kept shots, and nothing for another video", "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-cache-test";
  std::filesystem::remove_all(dir);
  const std::filesystem::path clip = test::require_clip(test::shots_clip());
  const std::string key = shot_cache_key(clip);
  REQUIRE(key.size() == 16);
  CHECK(key == shot_cache_key(clip));
  std::vector<Shot> shots(2);
  shots.at(0) = Shot{.start_us = 0, .end_us = 1'000'000};
  shots.at(0).first.lit = 0.9F;
  shots.at(1) = Shot{.start_us = 1'000'000, .end_us = 3'000'000, .fade = true, .cut_inside = true};
  shots.at(1).last.mean = 0.4F;
  shots.at(0).impacts = {{.from_us = 500'000, .until_us = 541'708},
                         {.from_us = 700'000, .until_us = 800'000}};
  shots.at(1).last.apl_nits = 20.5F;
  shots.at(1).apl_mean_nits = 81.5F;
  shots.at(1).rhythm = {
      .pairs = 40, .held = 20, .strong = 3, .changed = 0.5F, .grain = 0.25F, .still = 0.125F};
  const std::vector<FlashSpan> flashes{{.from_us = 400'000, .until_us = 1'900'000}};
  // The dimming gains: one byte, gain × 255.
  const std::vector<FlashDim> dims{{.pts_us = 500'000, .gain = 51.0F / 255.0F},
                                   {.pts_us = 541'708, .gain = 5.0F / 255.0F}};
  REQUIRE(save_shot_cache(dir, key, shots, true, kShotCacheKeep, flashes, 1, dims));
  // Another decoding path (software against reduced NVDEC) does not measure the same image: redone.
  CHECK_FALSE(load_shot_cache(dir, key));
  const auto loaded = load_shot_cache(dir, key, 1);
  REQUIRE(loaded);
  CHECK(loaded->flashes == flashes);
  CHECK(loaded->dims == dims);
  CHECK(loaded->complete);
  REQUIRE(loaded->shots.size() == 2);
  CHECK(loaded->shots.at(0).first.lit == 0.9F);
  CHECK(loaded->shots.at(1).fade);
  CHECK(loaded->shots.at(1).cut_inside);
  CHECK_FALSE(loaded->shots.at(0).cut_inside);
  CHECK(loaded->shots.at(0).impacts == shots.at(0).impacts);
  CHECK(loaded->shots.at(1).impacts.empty());
  CHECK(loaded->shots.at(1).last.mean == 0.4F);
  CHECK(loaded->shots.at(1).last.apl_nits == 20.5F);
  CHECK(loaded->shots.at(1).apl_mean_nits == 81.5F);
  CHECK(loaded->shots.at(1).rhythm == shots.at(1).rhythm);
  CHECK(loaded->shots.at(1).end_us == 3'000'000);
  {
    // A file from another analysis version (or from the earlier format, without a version) is redone.
    const std::filesystem::path file = dir / (key + "-00000001.shots");  // one file per variant
    std::string bytes;
    {
      std::ifstream in(file, std::ios::binary);
      bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    REQUIRE(bytes.size() > 16);
    std::string other = bytes;
    other.at(8) = static_cast<char>(other.at(8) + 1);  // the analysis version, after the eight bytes of magic
    std::ofstream(file, std::ios::binary | std::ios::trunc) << other;
    CHECK_FALSE(load_shot_cache(dir, key, 1));
    std::string old = bytes;
    old.at(7) = '3';
    std::ofstream(file, std::ios::binary | std::ios::trunc) << old;
    CHECK_FALSE(load_shot_cache(dir, key, 1));
  }
  // An analysis stopped along the way is kept too, marked incomplete.
  REQUIRE(save_shot_cache(dir, key, shots, false));
  CHECK_FALSE(load_shot_cache(dir, key)->complete);
  CHECK_FALSE(load_shot_cache(dir, "0123456789abcdef"));
  // Beyond the limit, the oldest go.
  REQUIRE(save_shot_cache(dir, "aaaaaaaaaaaaaaaa", shots, true, 1));
  CHECK_FALSE(load_shot_cache(dir, key));
  CHECK(load_shot_cache(dir, "aaaaaaaaaaaaaaaa"));
  // A NaN measurement (damaged file) refuses the whole cache.
  shots.at(0).last.lit = std::numeric_limits<float>::quiet_NaN();
  REQUIRE(save_shot_cache(dir, "bbbbbbbbbbbbbbbb", shots, true));
  CHECK_FALSE(load_shot_cache(dir, "bbbbbbbbbbbbbbbb"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("shots: scenes seen at ingestion, cuts and jumps", "[media][shots]") {
  const auto gray = [](float v) {
    const auto counts = kirari::kernels::ref::frame_counts(kirari::kernels::RgbImage(64, 36, v),
                                                           kirari::kernels::FrameTransfer::Sdr);
    REQUIRE(counts);
    return kirari::kernels::ref::frame_stats_of(*counts);
  };
  LiveScenes live;
  CHECK_FALSE(live.at(0));
  for (int i = 0; i < 5; ++i) live.push(i * kFrame, gray(0.2F));
  const auto dark = live.at(4 * kFrame + 1000);
  REQUIRE(dark);
  CHECK(dark->stats.mean == Approx(0.2F));
  CHECK(dark->stats.apl_nits == Approx(std::pow(0.2F, 2.4F) * 203.0F).epsilon(1e-4));
  for (int i = 5; i < 8; ++i) live.push(i * kFrame, gray(0.8F));
  const auto bright = live.at(7 * kFrame);
  REQUIRE(bright);
  CHECK(bright->serial != dark->serial);  // a cut
  CHECK(bright->stats.mean == Approx(0.8F));
  CHECK(live.at(2 * kFrame)->serial == dark->serial);  // the image before the cut keeps its scene
  CHECK_FALSE(live.at(7 * kFrame + 600'000));          // too far from the last analyzed one
  // A repeated or slightly late timestamp (a badly stamped stream) is not a jump: the image is skipped.
  live.push(6 * kFrame, gray(0.2F));
  CHECK(live.at(7 * kFrame)->serial == bright->serial);
  CHECK(live.at(2 * kFrame)->serial == dark->serial);
  for (int i = 8; i < 30; ++i) live.push(i * kFrame, gray(0.8F));
  live.push(kFrame, gray(0.8F));  // a backward jump of more than half a second: everything starts over
  CHECK_FALSE(live.at(0));
  CHECK(live.at(kFrame)->serial != bright->serial);
}

namespace {

// The width the pre-analysis decodes the images of this clip at.
int probed_width(const std::filesystem::path& clip) {
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer);
  settle_fields(*demuxer, 0);
  auto decoder = VideoDecoder::open(
      *demuxer->track(0), {.attempts = {HwApi::Software}, .threads = 1, .cuvid_resize = kProbeCuvidSize});
  REQUIRE(decoder);
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame);
    if (*frame) return (*frame)->width;
    auto packet = demuxer->read();
    REQUIRE(packet);
    if (*packet)
      REQUIRE(decoder->send(**packet));
    else
      REQUIRE(decoder->send_end());
  }
  return 0;
}

std::vector<Shot> analysed(const std::filesystem::path& clip, ShotProbeOptions options) {
  const auto timeline = std::make_shared<ShotTimeline>();
  const auto probe = ShotProbe::start(clip, timeline, 0, std::move(options));
  for (int i = 0; i < kProbeWait && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  return timeline->shots();
}

// A film of five shots at 23.976 in a hard 2:3 pulldown, in a codec NVDEC takes.
test::ClipSpec telecined_shots() {
  return {.name = "telecined-shots-mpeg4.mkv",
          .codec = test::VideoCodec::Mpeg4,
          .width = 320,
          .height = 192,
          .frames = 255,
          .frame_rate = {30'000, 1'001},
          .gop = 15,
          .shot_frames = 41,
          .shot_lumas = {40, 110, 180, 75, 145},
          .fields = test::Fields::Telecined};
}

}  // namespace

// Reduced, two woven fields no longer have their lines: such a track keeps the software decoder, and the
// shots it gives. Without an NVIDIA card, both analyses are the software one anyway.
TEST_CASE("shots: a telecined video is analysed at full size", "[media][telecine][shots]") {
  const std::filesystem::path clip = test::require_clip(telecined_shots());
  CHECK(probed_width(clip) == 320);
  const std::vector<Shot> software = analysed(clip, {});
  const std::vector<Shot> asked_reduced = analysed(clip, ShotProbeOptions{.cuvid_resize = kProbeCuvidSize});
  REQUIRE(software.size() == 5);
  REQUIRE(asked_reduced.size() == software.size());
  for (std::size_t i = 0; i < software.size(); ++i) {
    CAPTURE(i);
    CHECK(asked_reduced[i].start_us == software[i].start_us);
    CHECK(asked_reduced[i].apl_mean_nits == software[i].apl_mean_nits);
  }
}

// To run on an NVIDIA machine (ctest -R shot_nvdec or the binary with "[.shot_nvdec]"): the pre-analysis
// decoded by NVDEC at 256 × 144 finds the eighteen shots of the software one, within one image, and their APL
// within 3%. In H.264: NVDEC does not decode FFV1, the clip's usual codec.
TEST_CASE("shots: reduced NVDEC finds the software shots", "[.shot_nvdec][media][shots]") {
  test::ClipSpec spec = test::shots_clip();
  spec.name = "shots-h264.mkv";
  spec.encoder = "h264_nvenc";
  const std::filesystem::path clip = test::require_gpu_clip(spec);
  REQUIRE(probed_width(clip) == 256);  // reduced: otherwise this compares the software decoder with itself
  const std::vector<Shot> software = analysed(clip, {});
  const std::vector<Shot> reduced = analysed(clip, ShotProbeOptions{.cuvid_resize = kProbeCuvidSize});
  REQUIRE(software.size() == 18);
  REQUIRE(reduced.size() == software.size());
  for (std::size_t i = 0; i < software.size(); ++i) {
    INFO("plan " << i);
    CHECK(std::abs(reduced[i].start_us - software[i].start_us) <= 42'000);
    CHECK(reduced[i].apl_mean_nits == Approx(software[i].apl_mean_nits).epsilon(0.03));
  }
}
