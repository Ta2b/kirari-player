// The reopening of a chain whose source changed size (player/source_resize.h): where playback resumes, when
// it gives up.
#include "app/play/player/source_resize.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

constexpr std::int64_t kFrameUs = 41'708;

DecodedFrame seen_at(std::int64_t pts_us, std::uint32_t epoch = 1) {
  return {.width = 1280, .height = 720, .pts_us = pts_us, .duration_us = kFrameUs, .epoch = epoch};
}

TEST_CASE("Size change: playback resumes on the refused frame, not on the one on screen", "[app][resize]") {
  // The exact seek drops what ends before its target and takes the frame that covers it.
  const std::int64_t resume = resize_resume_us(seen_at(10'000'000), 1, 9'958'292);
  CHECK(resume > 10'000'000);
  CHECK(resume < 10'000'000 + kFrameUs);
  CHECK(resume - 9'958'292 > kFrameUs);  // the frame before the change ends before the target
}

TEST_CASE("Size change: a frame from before a seek does not move the target", "[app][resize]") {
  CHECK(resize_resume_us(seen_at(10'000'000, 1), 2, 3'000'000) == 3'000'000);
  CHECK(resize_resume_us(seen_at(kNoPts), 1, 3'000'000) == 3'000'000);
  CHECK(resize_resume_us(seen_at(kNoPts), 1, kNoPts) == 0);
}

TEST_CASE("Size change: timestamps that start over do not lead back to what was played", "[app][resize]") {
  CHECK(timestamps_start_over(seen_at(0), 1, 60'000'000));
  CHECK_FALSE(timestamps_start_over(seen_at(60'041'708), 1, 60'000'000));  // the usual change
  CHECK_FALSE(timestamps_start_over(seen_at(59'800'000), 1, 60'000'000));  // disordered, on one timeline
  CHECK_FALSE(timestamps_start_over(seen_at(0), 1, kNoPts));               // a seek under way
  CHECK_FALSE(timestamps_start_over(seen_at(0, 1), 2, 60'000'000));        // a frame from before a seek
}

TEST_CASE("Size change: four in a minute at most", "[app][resize]") {
  std::deque<std::int64_t> resizes;
  for (int i = 0; i < 4; ++i) CHECK_FALSE(resizes_too_often(resizes, i * 1'000'000));
  CHECK(resizes_too_often(resizes, 5'000'000));
  CHECK_FALSE(resizes_too_often(resizes, 60'500'000));  // the first one is over a minute old
}

}  // namespace
}  // namespace kirari::app::play
