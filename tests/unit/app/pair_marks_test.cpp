// Pair debugging (pair_marks.h): pairs noted and found again by the shown frame, the log line, and the tint
// the session asks the screen for only when the Statistics menu turns it on.
#include "chain/run/pair_marks.h"

#include <cstdint>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Noted pairs: found by the epoch and the interval (a, b], most recent first", "[app][pairs]") {
  PairMarks marks;
  CHECK_FALSE(marks.at(0, 40'000));
  marks.add({.epoch = 0, .from_us = 40'000, .to_us = 80'000, .verdict = PairVerdict::Held});
  marks.add({.epoch = 0, .from_us = 80'000, .to_us = 120'000, .verdict = PairVerdict::Cut});
  CHECK_FALSE(marks.at(0, 40'000));  // a is not part of the pair: it ends the previous one
  CHECK(marks.at(0, 60'000) == PairVerdict::Held);
  CHECK(marks.at(0, 80'000) == PairVerdict::Held);
  CHECK(marks.at(0, 100'000) == PairVerdict::Cut);
  CHECK_FALSE(marks.at(1, 80'000));
  marks.add({.epoch = 0, .from_us = 40'000, .to_us = 80'000, .verdict = PairVerdict::Cut});  // redone
  CHECK(marks.at(0, 80'000) == PairVerdict::Cut);
  marks.clear();
  CHECK_FALSE(marks.at(0, 100'000));
}

TEST_CASE("Noted pairs: a source moved to a vsync past its pts still ends its own pair", "[app][pairs]") {
  PairMarks marks;
  marks.add(
      {.epoch = 0, .from_us = 40'000, .to_us = 80'000, .verdict = PairVerdict::Cut, .right = SourceId{2}});
  marks.add(
      {.epoch = 0, .from_us = 80'000, .to_us = 120'000, .verdict = PairVerdict::Held, .right = SourceId{3}});
  RingFrame shown{.pts_us = 86'000, .left = SourceId{2}, .right = SourceId{2}};
  CHECK(marks.of(shown) == PairVerdict::Cut);
  shown.epoch = 1;
  CHECK_FALSE(marks.of(shown));
  // An interpolated frame, by its instant.
  CHECK(marks.of({.pts_us = 100'000, .left = SourceId{2}, .right = SourceId{3}}) == PairVerdict::Held);
}

TEST_CASE("Noted pairs: the oldest give way", "[app][pairs]") {
  PairMarks marks;
  for (std::int64_t k = 0; k < static_cast<std::int64_t>(PairMarks::kKept) + 4; ++k)
    marks.add({.epoch = 0, .from_us = k * 1000, .to_us = (k + 1) * 1000, .verdict = PairVerdict::Held});
  CHECK_FALSE(marks.at(0, 1000));
  CHECK(marks.at(0, static_cast<std::int64_t>(PairMarks::kKept + 4) * 1000) == PairVerdict::Held);
}

TEST_CASE("Noted pairs: the log line states the verdict, the timing and the measurements", "[app][pairs]") {
  const PairMark held{.epoch = 0, .from_us = 12'345'000, .to_us = 12'387'000, .verdict = PairVerdict::Held};
  const gpu::PairScores scores{.scene_score = 0.031, .worst_block = 105};  // 105 / 256 = 0.41 level
  CHECK(pair_mark_line(held, scores, std::nullopt, 1.0) ==
        "pair held 12.345 s → 12.387 s, worst block 0.41 (held ≤ 0.70), score 0.031 (cut > 0.119), shots: "
        "outside shots");
  const PairMark cut{.epoch = 0, .from_us = 1'000'000, .to_us = 1'042'000, .verdict = PairVerdict::Cut};
  const gpu::PairScores sharp{.scene_score = 0.1, .worst_block = 5000};
  // The score relative to the area outside black bars, as the cut compares it.
  const std::string line = pair_mark_line(cut, sharp, true, 0.5);
  CHECK(line.starts_with("pair cut 1.000 s → 1.042 s"));
  CHECK(line.contains("score 0.200"));
  CHECK(line.ends_with("shots: cut"));
  CHECK(pair_mark_line(cut, sharp, false, 1.0).ends_with("shots: same shot"));
}

TEST_CASE("Noted pairs: blue for a held drawing, red for a cut, the frame crisper than the veil",
          "[app][pairs]") {
  const PairTint held = pair_tint(PairVerdict::Held);
  const PairTint cut = pair_tint(PairVerdict::Cut);
  CHECK(held.wash[2] > held.wash[0]);
  CHECK(cut.wash[0] > cut.wash[2]);
  CHECK(held.frame[3] > held.wash[3]);
  CHECK(cut.frame[3] > cut.wash[3]);
}

struct Verdicts final : StatsSource {
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::optional<PairVerdict> pair_verdict(const RingFrame& frame) const override {
    if (frame.epoch == 0 && frame.pts_us == 80'000) return PairVerdict::Held;
    return std::nullopt;
  }
};

TEST_CASE("Session: the pair's tint goes to the screen only when debugging is on", "[app][pairs][session]") {
  Verdicts extra;
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{.extra = &extra}, stages, screen, clock);
  session.handle(test::ring_frame(0, 80'000));
  REQUIRE(session.tick(screen.now_us));
  REQUIRE_FALSE(screen.shown.empty());
  CHECK_FALSE(screen.shown.back().tint);  // off: nothing
  session.set_stats(StatsSettings{.pairs = true});
  const std::size_t before = screen.shown.size();
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.size() == before + 1);  // on: the held frame is presented again with its tint
  CHECK(screen.shown.back().tint == pair_tint(PairVerdict::Held));
  session.set_stats(StatsSettings{});
  REQUIRE(session.tick(screen.now_us));
  CHECK_FALSE(screen.shown.back().tint);
}

}  // namespace
}  // namespace kirari::app::play
