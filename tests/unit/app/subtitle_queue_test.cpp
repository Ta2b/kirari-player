// Queue of rendered subtitles: each presented frame keeps its own (the flicker when early answers chased away
// the on-screen frame's).
#include "app/play/session/subtitle_queue.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "chain/plan/chain_shape.h"
#include "core/frame.h"

namespace kirari::app::play {
namespace {

// An answer for the subtitles of its own pts (an atlas of generation pts); same: those of the given
// generation.
subs::SubtitleFrame response(std::int64_t pts_us, std::int64_t generation = -1) {
  auto atlas = std::make_shared<subs::SubtitleAtlas>();
  atlas->generation = static_cast<std::uint64_t>(generation >= 0 ? generation : pts_us);
  return subs::SubtitleFrame{.pts_us = pts_us, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}};
}

}  // namespace

TEST_CASE("Subtitles: the frame on screen keeps its answer when the ring fills ahead", "[app][subtitles]") {
  // Ring of 4: frame 0 is on screen, frames 41, 83 and 125 ms wait behind; their answers arrive while 0 is
  // shown, one vsync after the other. As many answers kept as frames.
  constexpr std::size_t kCapacity = 4;
  SubtitleQueue queue(kCapacity);
  const std::int64_t shown = 0;
  queue.push(response(0), kNoPts);
  for (const std::int64_t ahead : {41'000, 83'000, 125'000}) {
    queue.push(response(ahead), shown);
    const subs::SubtitleFrame* frame = queue.for_pts(shown);
    REQUIRE(frame != nullptr);
    CHECK(frame->pts_us == shown);
  }
  // One answer too many: the furthest ahead goes, never the shown frame's.
  queue.push(response(166'000), shown);
  CHECK(queue.size() == kCapacity);
  REQUIRE(queue.for_pts(shown) != nullptr);
  CHECK(queue.for_pts(shown)->pts_us == shown);
  // Frame 166 ms takes the previous answer: one frame early, never none.
  REQUIRE(queue.for_pts(166'000) != nullptr);
  CHECK(queue.for_pts(166'000)->pts_us == 125'000);
}

TEST_CASE("Subtitles: a frame without its own answer takes the last one before", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  queue.push(response(0), kNoPts);
  queue.push(response(83'000), 0);
  // 41 ms had no request (too many requests in flight): it keeps 0's answer.
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->pts_us == 0);
  REQUIRE(queue.for_pts(83'000) != nullptr);
  CHECK(queue.for_pts(83'000)->pts_us == 83'000);
  CHECK(queue.size() == 1);  // 0 will no longer be used
}

TEST_CASE("Subtitles: late answer filed in its place, nothing before the first", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  CHECK(queue.for_pts(0) == nullptr);
  queue.push(response(83'000), kNoPts);
  queue.push(response(41'000), kNoPts);
  CHECK(queue.for_pts(0) == nullptr);  // no answer from before 0
  CHECK(queue.for_pts(kNoPts) == nullptr);
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->pts_us == 41'000);
  queue.clear();
  CHECK(queue.size() == 0);
}

TEST_CASE("Subtitles: the kept answers cover the ring and the frame on screen", "[app][subtitles]") {
  // Render never holds more than kMaxAtlasesInFlight − 1 atlases with the requests in flight
  // (subs/subtitle_frame.h).
  STATIC_CHECK(kMaxKeptSubtitles + kMaxSubtitleRequests < subs::kMaxAtlasesInFlight);
  // The deepest ring (kMaxRingSlots) at ×6 of 23.976 fps, frame 0 on screen, with three subtitle changes
  // inside it: every frame of the ring finds the answer of its own subtitle.
  constexpr std::int64_t kStepUs = 1'001'000 / 24 / 6;
  constexpr std::size_t kFrames = kMaxRingSlots;
  const auto generation_of = [](std::size_t frame) {
    return static_cast<std::int64_t>(1 + (frame * 3 / kFrames));
  };
  SubtitleQueue queue(kMaxKeptSubtitles);
  for (std::size_t i = 0; i < kFrames; ++i)
    queue.push(response(static_cast<std::int64_t>(i) * kStepUs, generation_of(i)), 0);
  for (std::size_t i = 0; i < kFrames; ++i) {
    INFO("ring frame " << i);
    const subs::SubtitleFrame* answer = queue.for_pts(static_cast<std::int64_t>(i) * kStepUs);
    REQUIRE(answer != nullptr);
    CHECK(answer->atlas->generation == static_cast<std::uint64_t>(generation_of(i)));
  }
}

// A moving sign, a karaoke: the subtitles change at every frame, no answer covers two of them.
TEST_CASE("Subtitles: every frame of a full ring finds its own answer", "[app][subtitles]") {
  // The deepest ring of all the engines, factors and displays.
  std::size_t deepest = 0;
  for (const MotionEngine engine : {MotionEngine::Rife, MotionEngine::DistilDrba, MotionEngine::Gmfss}) {
    for (int factor = 2; factor <= 8; ++factor) {
      for (const bool automatic : {false, true}) {
        const ChainSettings settings{.rife_factor = factor, .rife_auto = automatic, .motion_engine = engine};
        for (const double hz : {0.0, 60.0, 165.0, 360.0})
          deepest = std::max<std::size_t>(
              deepest, ring_depth(settings, Factor{.num = factor, .den = 1}, hz, 24000.0 / 1001.0));
      }
    }
  }
  REQUIRE(deepest >= kGmfssRingSlots);
  constexpr std::int64_t kStepUs = 1'001'000 / 48;
  SubtitleQueue queue(kMaxKeptSubtitles);
  for (std::size_t i = 0; i < deepest; ++i) queue.push(response(static_cast<std::int64_t>(i) * kStepUs), 0);
  for (std::size_t i = 0; i < deepest; ++i) {
    INFO("ring frame " << i);
    const std::int64_t pts = static_cast<std::int64_t>(i) * kStepUs;
    REQUIRE(queue.for_pts(pts) != nullptr);
    CHECK(queue.for_pts(pts)->pts_us == pts);
  }
}

// Each frame ahead names the same next change of the track, asked again each time: only the last answer of
// an instant can be shown, the others would take the room of a frame.
TEST_CASE("Subtitles: an answer replaces the one of the same instant", "[app][subtitles]") {
  SubtitleQueue queue(2);
  queue.push(response(0, 1), 0);
  queue.push(response(41'000, 2), 0);
  queue.push(response(41'000, 3), 0);
  CHECK(queue.size() == 2);
  REQUIRE(queue.for_pts(0) != nullptr);
  CHECK(queue.for_pts(0)->atlas->generation == 1);
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->atlas->generation == 3);
}

TEST_CASE("Subtitles: identical answers merge, the ring can be deeper", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  // Eight ring frames under the same subtitle, then a change: two answers kept.
  for (int i = 0; i < 8; ++i) queue.push(response(i * 41'000, 7), 0);
  queue.push(response(8 * 41'000, 9), 0);
  CHECK(queue.size() == 2);
  for (int i = 0; i < 8; ++i) {
    REQUIRE(queue.for_pts(i * 41'000) != nullptr);
    CHECK(queue.for_pts(i * 41'000)->atlas->generation == 7);
  }
  CHECK(queue.for_pts(8 * 41'000)->atlas->generation == 9);
  // A late answer, identical to the next one, replaces it: it covers earlier.
  SubtitleQueue late(kMaxKeptSubtitles);
  late.push(response(83'000, 5), kNoPts);
  late.push(response(41'000, 5), kNoPts);
  CHECK(late.size() == 1);
  REQUIRE(late.for_pts(41'000) != nullptr);
  CHECK(late.for_pts(41'000)->pts_us == 41'000);
}

// During a silence, every answer is the same empty image; the next line, read meanwhile, is only in the later
// ones.
TEST_CASE("Subtitles: an identical image that names another next line is kept", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  queue.push(subs::SubtitleFrame{.pts_us = 0}, kNoPts);
  queue.push(subs::SubtitleFrame{.pts_us = 41'000, .next_line_us = 5'000'000}, 0);
  queue.push(subs::SubtitleFrame{.pts_us = 83'000, .next_line_us = 5'000'000}, 0);
  CHECK(queue.size() == 2);
  REQUIRE(queue.for_pts(0) != nullptr);
  CHECK_FALSE(queue.for_pts(0)->next_line_us);
  REQUIRE(queue.for_pts(83'000) != nullptr);
  CHECK(queue.for_pts(83'000)->next_line_us == 5'000'000);
}

// The same frame rendered with dialogue raised is not discarded as a duplicate.
TEST_CASE("Subtitles: an answer rendered with the raise is not thrown away as identical",
          "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  auto first = response(0, 1);
  first.line_lift = 0.0F;
  auto lifted = response(41'000, 1);  // same atlas, same rectangles: a \pos sign libass does not raise
  lifted.atlas = first.atlas;
  lifted.line_lift = 0.12F;
  queue.push(std::move(first), kNoPts);
  queue.push(std::move(lifted), 0);
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->line_lift == 0.12F);
}

}  // namespace kirari::app::play
