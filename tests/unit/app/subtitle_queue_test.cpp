// Queue of rendered subtitles: each presented frame keeps its own (the flicker when early answers chased away
// the on-screen frame's).
#include "app/play/session/subtitle_queue.h"

#include <cstdint>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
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

TEST_CASE("Sous-titres : l'image à l'écran garde sa réponse quand le ring se remplit en avance",
          "[app][subtitles]") {
  // Ring of 4: frame 0 is on screen, frames 41, 83 and 125 ms wait behind; their answers arrive while 0 is
  // shown, one vsync after the other.
  SubtitleQueue queue(kMaxKeptSubtitles);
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
  CHECK(queue.size() == kMaxKeptSubtitles);
  REQUIRE(queue.for_pts(shown) != nullptr);
  CHECK(queue.for_pts(shown)->pts_us == shown);
  // Frame 166 ms takes the previous answer: one frame early, never none.
  REQUIRE(queue.for_pts(166'000) != nullptr);
  CHECK(queue.for_pts(166'000)->pts_us == 125'000);
}

TEST_CASE("Sous-titres : une image sans réponse à elle prend la dernière d'avant", "[app][subtitles]") {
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

TEST_CASE("Sous-titres : réponse en retard rangée à sa place, rien avant la première", "[app][subtitles]") {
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

TEST_CASE("Sous-titres : les réponses gardées couvrent le ring et l'image à l'écran", "[app][subtitles]") {
  // The player's ring (player.cpp) has 4 slots; render never holds more than kMaxAtlasesInFlight − 1 atlases
  // with the requests in flight.
  STATIC_CHECK(kMaxKeptSubtitles >= 4);
  STATIC_CHECK(kMaxKeptSubtitles + kMaxSubtitleRequests < subs::kMaxAtlasesInFlight);
}

TEST_CASE("Sous-titres : les réponses identiques se fondent, le ring peut être plus profond",
          "[app][subtitles]") {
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

// The same frame rendered with dialogue raised is not discarded as a duplicate.
TEST_CASE("Sous-titres : une réponse rendue avec la montée n'est pas jetée comme identique",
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
