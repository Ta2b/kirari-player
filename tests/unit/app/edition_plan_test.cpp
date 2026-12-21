// An ordered Matroska edition played in its order, by jumps from one part to the next.
#include "app/play/session/edition_plan.h"

#include <string>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

// A recap to skip: the edition plays 2 to 3 s, then 0 to 1 s, then 5 to 6 s and 6 to 8 s which extends it.
const std::vector<PlayPart> kParts{{.start_us = 2'000'000, .end_us = 3'000'000},
                                   {.start_us = 0, .end_us = 1'000'000},
                                   {.start_us = 5'000'000, .end_us = 6'000'000},
                                   {.start_us = 6'000'000, .end_us = 8'000'000}};

std::int64_t jump_of(const EditionPlan::Step& step) {
  const auto* jump = std::get_if<EditionPlan::Jump>(&step);
  REQUIRE(jump != nullptr);
  return jump->to_us;
}

bool nothing(const EditionPlan::Step& step) {
  return std::holds_alternative<std::monostate>(step);
}

}  // namespace

TEST_CASE("Ordered edition: the parts in the edition's order, then the end", "[app][chapters]") {
  EditionPlan plan(kParts);
  REQUIRE(plan.active());
  CHECK(jump_of(plan.shown(0, 40'000)) == 2'000'000);  // the file starts before the first part
  CHECK(nothing(plan.shown(0, 40'000)));               // once, while waiting for the jump's frame
  CHECK(nothing(plan.shown(2'000'000, 40'000)));
  CHECK(nothing(plan.shown(2'920'000, 40'000)));
  CHECK(jump_of(plan.shown(2'960'000, 40'000)) == 0);  // the next frame would leave the part
  CHECK(nothing(plan.shown(0, 40'000)));
  CHECK(jump_of(plan.shown(960'000, 40'000)) == 5'000'000);
  CHECK(nothing(plan.shown(5'000'000, 40'000)));
  CHECK(nothing(plan.shown(5'960'000, 40'000)));  // 6 to 8 s extends 5 to 6 s: no seek
  CHECK(nothing(plan.shown(6'000'000, 40'000)));
  CHECK(std::holds_alternative<EditionPlan::End>(plan.shown(7'960'000, 40'000)));
}

TEST_CASE("Ordered edition: a seek goes into the part that contains its target, or to the next",
          "[app][chapters]") {
  EditionPlan plan(kParts);
  CHECK(plan.seek(500'000) == 500'000);  // in the second part
  CHECK(nothing(plan.shown(500'000, 40'000)));
  CHECK(jump_of(plan.shown(960'000, 40'000)) == 5'000'000);
  CHECK(plan.seek(4'000'000) == 5'000'000);           // outside the edition: the next part in the file
  CHECK_FALSE(plan.seek(9'000'000).has_value());      // after the last one: end
  CHECK(EditionPlan().seek(9'000'000) == 9'000'000);  // without an ordered edition: the file
  CHECK(nothing(EditionPlan().shown(9'000'000, 40'000)));
}

TEST_CASE("Ordered edition: a last frame rounded to the millisecond still leaves the part",
          "[app][chapters]") {
  EditionPlan plan({{.start_us = 0, .end_us = 1'000'000}, {.start_us = 5'000'000}});
  CHECK(nothing(plan.shown(0, 41'708)));
  CHECK(nothing(plan.shown(917'000, 41'708)));
  // 958 291 + 41 708 falls 1 µs short of the end: still the part's last frame, not one more to show.
  CHECK(jump_of(plan.shown(958'291, 41'708)) == 5'000'000);
}

TEST_CASE("Ordered edition: a part up to the end of the file ends with it", "[app][chapters]") {
  EditionPlan plan({{.start_us = 1'000'000, .end_us = 2'000'000}, {.start_us = 0}});
  CHECK(jump_of(plan.shown(0, 0)) == 1'000'000);
  CHECK(nothing(plan.shown(1'000'000, 0)));
  CHECK(jump_of(plan.shown(2'000'000, 0)) == 0);
  CHECK(nothing(plan.shown(0, 0)));
  CHECK(nothing(plan.shown(60'000'000, 0)));  // the end of the stream ends playback
}

TEST_CASE("Ordered edition: the session jumps to the start of the edition and ends after the last part",
          "[app][chapters][session]") {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 10'000'000, .parts = kParts}, stages, screen, clock);
  session.begin(0);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  CHECK(std::ranges::contains(stages.log, std::string("seek 2000000")));
  CHECK(session.epoch() == 1);
  session.handle(ring_frame(1, 2'000'000, 1));
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame);
  CHECK(screen.shown.back().frame->pts_us == 2'000'000);
  CHECK(session.epoch() == 1);  // inside the part: no jump
  CHECK_FALSE(session.finished());
  session.command(cmd::Seek{.target_us = 9'000'000});  // after the last part
  CHECK(session.finished());
}

}  // namespace kirari::app::play
