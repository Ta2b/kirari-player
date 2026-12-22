// Reusing SPAN on held drawings (upscale_reuse.h): the rule alone, then the stage in SPAN alone on the rig
// without a GPU (a long series against the anchor, a damaged frame).
#include "chain/run/upscale_reuse.h"

#include <cstdint>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "chain/run/upscale_stage.h"
#include "stage_rig.h"
#include "upscale_rig.h"

namespace kirari::app::play {

using namespace upscale_test;

TEST_CASE("SPAN reuse: the rule against the anchor, and the stage with SPAN alone", "[app][stage]") {
  const AnchorGap still{.worst_block = 10};  // below the 0.70 level
  const AnchorGap moved{.worst_block = 1000};
  const ReuseFacts base{.same_epoch = true, .has_output = true, .pair_held = true};
  const auto with = [&](const AnchorGap& gap) {
    ReuseFacts f = base;
    f.anchor = gap;
    return f;
  };

  SpanReuse r;
  // First reuse on the pair alone (the previous one is the anchor), then against the anchor up to the limit.
  CHECK(r.decide(base) == ReuseKind::Whole);
  for (int k = 1; k < SpanReuse::kMaxInRow; ++k) CHECK(r.decide(with(still)) == ReuseKind::Whole);
  CHECK(r.decide(with(still)) == ReuseKind::Compute);  // the 25th: refreshed
  CHECK(r.in_row() == 0);
  CHECK(r.decide(with(moved)) == ReuseKind::Compute);
  // Without a measurement against the anchor: two in a row at most.
  CHECK(r.decide(base) == ReuseKind::Whole);
  CHECK(r.decide(base) == ReuseKind::Whole);
  CHECK(r.decide(base) == ReuseKind::Compute);
  // A damaged frame is computed and does not serve as an anchor; a seek or a lost output cuts the series.
  ReuseFacts corrupt = base;
  corrupt.corrupt = true;
  CHECK(r.decide(corrupt) == ReuseKind::Compute);
  CHECK(r.decide(with(still)) == ReuseKind::Compute);
  CHECK(r.decide(with(still)) == ReuseKind::Whole);
  ReuseFacts seek = with(still);
  seek.same_epoch = false;
  CHECK(r.decide(seek) == ReuseKind::Compute);
  ReuseFacts lost = with(still);
  lost.has_output = false;
  CHECK(r.decide(lost) == ReuseKind::Compute);
  // The copied anchor only applies to its series: a stop or an imposed series (Smooth) makes it stale.
  CHECK(r.decide(base) == ReuseKind::Whole);
  r.anchor_kept();
  CHECK(r.decide(with(moved)) == ReuseKind::Compute);  // stop at the anchor
  CHECK_FALSE(r.anchor_ready());
  r.anchor_kept();
  r.force();
  CHECK_FALSE(r.anchor_ready());
  r.note_pair(10);
  r.note_pair(200);
  r.note_pair(1000);
  CHECK(r.summary().starts_with("SPAN reused: 29 of 37 frames"));
  CHECK(r.summary().contains("at the anchor 1,"));
  CHECK(r.summary().ends_with("up to 0.7 1, 1 1, 1.5 0, 2 0, 3 0, 5 1, beyond 0"));
  r.enabled = false;  // the replay rig
  CHECK(r.decide(with(still)) == ReuseKind::Compute);

  // The stage, SPAN alone: 2 to 6 hold 1's drawing (the pair measured ahead, then anchor 1), 7 moves; 8 is
  // damaged and computed, 9 holds 8 but does not reuse it.
  {
    Rig rig;
    for (std::uint32_t k = 2; k <= 6; ++k) {
      rig.backend.score(SourceId{1}, SourceId{k}, 0.0, 10);
      rig.backend.score(SourceId{k - 1}, SourceId{k}, 0.0, 10);
    }
    rig.backend.score(SourceId{8}, SourceId{9}, 0.0, 10);
    rig.start(rig.setup(false));
    rig.feed(1, 5);
    REQUIRE(rig.collect(5));
    rig.feed(6, 7);
    DecodedFrame bad = test::host_frame(8, kWidth, kHeight, 8 * kPeriodUs, 0);
    bad.corrupt = true;
    REQUIRE(rig.push(std::move(bad)));
    REQUIRE(rig.collect(8));
    rig.feed(9, 9);
    REQUIRE(rig.collect(9));
    rig.stage.reset();
    CHECK(shape_of(rig.sink.frames()) ==
          std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "8", "9"});
    CHECK(rig.backend.count("engine span") == 4);  // 1, 7, 8, 9
    // At ×1 no pair interpolates: neither held drawings nor cuts in the statistics (F10-06).
    CHECK(rig.live->counts().pairs == 0);
    CHECK(rig.live->counts().held == 0);
    CHECK(rig.live->counts().cuts == 0);
  }
}

}  // namespace kirari::app::play
