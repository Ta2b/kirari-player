// The session's frame queue (frame_queue.h): choice by the clock or by vblank number, frames not yet written,
// epochs. Moved out of options_test.cpp, through the product's path: pick with ready, and pick_by.
#include "app/play/session/frame_queue.h"

#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "doubles.h"

namespace kirari::app::play {
namespace {

const auto kWritten = [](const RingFrame&) { return true; };

TEST_CASE("Frame queue: choice by the clock, delays, epochs", "[app][frames]") {
  FrameQueue queue;
  for (std::uint32_t i = 0; i < 4; ++i) queue.push(test::ring_frame(i, i * 40'000));
  std::vector<RingFrame> late;
  CHECK_FALSE(queue.pick(-10'000, 0, late, kWritten));  // the head is not reached
  const auto picked = queue.pick(85'000, 0, late, kWritten);
  REQUIRE(picked);
  CHECK(picked->pts_us == 80'000);
  CHECK(late.size() == 2);
  CHECK(queue.size() == 1);

  queue.push(test::ring_frame(5, kNoPts, 1));
  queue.push(test::ring_frame(6, 0, 1));
  CHECK(queue.first_of(1)->slot == 5);
  const auto stale = queue.take_stale(1);
  REQUIRE(stale.size() == 1);
  CHECK(stale[0].slot == 3);
  late.clear();
  // A frame without a pts goes as soon as it is at the head, and alone.
  CHECK(queue.pick(-1'000'000, 0, late, kWritten)->slot == 5);
  CHECK(queue.take_all().size() == 1);
}

TEST_CASE("Frame queue: the frame without pts stops the choice, deque block after block", "[app][frames]") {
  // Enough frames for pop_front to free several blocks of the deque: the choice never reads again the frame
  // it just removed (ASan would see it).
  FrameQueue queue;
  constexpr std::uint32_t kCount = 999;
  for (std::uint32_t i = 0; i < kCount; ++i)
    queue.push(test::ring_frame(i, i % 3 == 2 ? kNoPts : std::int64_t{i} * 1'000));
  std::vector<RingFrame> late;
  for (std::uint32_t i = 2; i < kCount; i += 3) {
    late.clear();
    const auto picked = queue.pick(std::int64_t{kCount} * 1'000, 0, late, kWritten);
    REQUIRE(picked);
    CHECK(picked->slot == i);
    CHECK(late.size() == 2);
  }
  CHECK(queue.empty());
}

TEST_CASE("Frame queue: a frame not yet written stops the choice, and stays queued", "[app][frames]") {
  FrameQueue queue;
  for (std::uint32_t i = 0; i < 4; ++i) queue.push(test::ring_frame(i, i * 40'000));
  std::vector<RingFrame> late;
  // Slots 0 and 1 are written, 2 is not: the screen keeps 1 while 2 is being computed.
  const auto written_below_two = [](const RingFrame& frame) { return frame.slot < 2; };
  const auto picked = queue.pick(200'000, 0, late, written_below_two);
  REQUIRE(picked);
  CHECK(picked->slot == 1);
  CHECK(late.size() == 1);
  CHECK(queue.size() == 2);
  CHECK(queue.first_of(0)->slot == 2);
}

TEST_CASE("Frame queue: the choice by deadline (pick_by) follows the predicate, not the pts",
          "[app][frames]") {
  FrameQueue queue;
  for (std::uint32_t i = 0; i < 4; ++i) queue.push(test::ring_frame(i, i * 40'000));
  std::vector<RingFrame> late;
  // By vblank number: due, the frames up to slot 2; the pts threshold has nothing to do with it.
  const auto picked = queue.pick_by([](const RingFrame& frame) { return frame.slot <= 2; }, late, kWritten);
  REQUIRE(picked);
  CHECK(picked->slot == 2);
  CHECK(late.size() == 2);
  CHECK_FALSE(queue.pick_by([](const RingFrame&) { return false; }, late, kWritten));
  CHECK(queue.size() == 1);
}

// Sources one period apart, source k at k × kPeriodUs: k as is, or an interpolated frame at t = num/10 of
// (k, k + 1).
constexpr std::int64_t kPeriodUs = 40'000;

RingFrame source_at(std::uint32_t k) {
  RingFrame frame = test::ring_frame(k, k * kPeriodUs);
  frame.source_us = frame.pts_us;
  frame.left = frame.right = SourceId{k};
  return frame;
}

RingFrame between(std::uint32_t k, std::int64_t num) {
  RingFrame frame = test::ring_frame(k, k * kPeriodUs + num * kPeriodUs / 10);
  frame.left = SourceId{k};
  frame.right = SourceId{k + 1};
  frame.t_num = num;
  frame.t_den = 10;
  return frame;
}

TEST_CASE("Frame queue: the next frame from an interpolated one is its right source, never the one after",
          "[app][frames]") {
  // 60 Hz without VRR: source 8 is recomputed at t = 0.1 of (8, 9), only 9 falls on a vsync.
  const RingFrame shown = between(7, 8);
  FrameQueue queue;
  queue.push(between(8, 1));
  queue.push(between(8, 5));
  queue.push(source_at(9));
  CHECK(queue.source_after(0, shown, kPeriodUs, kWritten) == nullptr);

  FrameQueue shown_as_is;
  shown_as_is.push(source_at(8));
  shown_as_is.push(between(8, 5));
  const RingFrame* next = shown_as_is.source_after(0, shown, kPeriodUs, kWritten);
  REQUIRE(next != nullptr);
  CHECK(next->right == SourceId{8});
}

TEST_CASE("Frame queue: the next frame from a source is the one after it, written and near enough",
          "[app][frames]") {
  FrameQueue queue;
  queue.push(between(8, 4));
  queue.push(source_at(9));
  queue.push(source_at(10));
  const RingFrame* next = queue.source_after(0, source_at(8), kPeriodUs, kWritten);
  REQUIRE(next != nullptr);
  CHECK(next->right == SourceId{9});
  CHECK(queue.source_after(0, source_at(7), kPeriodUs, kWritten) == nullptr);  // 8 is not there
  const auto not_nine = [](const RingFrame& frame) { return frame.right != SourceId{9}; };
  CHECK(queue.source_after(0, source_at(8), kPeriodUs, not_nine) == nullptr);
}

TEST_CASE("Frame queue: a held drawing blended into one motion steps from source to source",
          "[app][frames]") {
  // Smooth over (1, 2, 3 = 1, 4): every frame goes from 1 to 4, and those at a source have t = 0.
  const auto toward_4 = [](RingFrame frame) {
    frame.left = SourceId{1};
    frame.right = SourceId{4};
    frame.source_us = kNoPts;
    return frame;
  };
  FrameQueue queue;
  queue.push(toward_4(source_at(2)));
  const RingFrame* next = queue.source_after(0, toward_4(between(1, 5)), kPeriodUs, kWritten);
  REQUIRE(next != nullptr);
  CHECK(next->pts_us == 2 * kPeriodUs);
}

}  // namespace
}  // namespace kirari::app::play
