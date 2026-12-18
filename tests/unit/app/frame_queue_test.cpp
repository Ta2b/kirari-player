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

TEST_CASE("File d'images : choix par l'horloge, retards, époques", "[app][frames]") {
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

TEST_CASE("File d'images : l'image sans pts arrête le choix, bloc de deque après bloc", "[app][frames]") {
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

TEST_CASE("File d'images : une image pas encore écrite arrête le choix, et reste en file", "[app][frames]") {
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

TEST_CASE("File d'images : le choix par échéance (pick_by) suit le prédicat, pas le pts", "[app][frames]") {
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

}  // namespace
}  // namespace kirari::app::play
