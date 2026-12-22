// The "Next episode" card: in the ending or the last 20 seconds, never without a next episode.
#include "app/play/ui/next_card.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

const std::vector<ChapterMark> kChapters{{0, ""}, {1'300'000'000, "Ending"}, {1'390'000'000, "Preview"}};

ControlsView at(std::int64_t position_us, std::span<const ChapterMark> chapters = {}) {
  ControlsView view;
  view.duration_us = 1'420'000'000;
  view.position_us = position_us;
  view.chapters = chapters;
  return view;
}

TEST_CASE("Next card: an ending that runs to the end, then the last seconds", "[app][next_card]") {
  const std::vector<ChapterMark> last{{0, ""}, {1'300'000'000, "Ending"}};
  CHECK_FALSE(next_card_due(at(1'000'000'000, last), "Show - 03"));
  CHECK(next_card_due(at(1'310'000'000, last), "Show - 03"));
}

TEST_CASE("F37-02: an ending followed by a preview keeps its skip, the card waits for the last seconds",
          "[app][next_card]") {
  CHECK_FALSE(next_card_due(at(1'000'000'000, kChapters), "Show - 03"));
  CHECK_FALSE(next_card_due(at(1'310'000'000, kChapters), "Show - 03"));
  // The preview after the ending is not an ending: the card waits for the last 20 seconds.
  CHECK_FALSE(next_card_due(at(1'395'000'000, kChapters), "Show - 03"));
  CHECK(next_card_due(at(1'405'000'000, kChapters), "Show - 03"));
  CHECK(next_card_due(at(1'405'000'000), "Show - 03"));
  CHECK_FALSE(next_card_due(at(1'405'000'000), ""));
}

TEST_CASE("Next card: its clock counts what comes first, the automatic skip or the end", "[app][next_card]") {
  const ControlsView view = at(1'330'000'000);
  CHECK(next_card_clock(view, true, std::nullopt) == "Starts in 1:30");
  CHECK(next_card_clock(view, false, std::nullopt).empty());
  // The whole delay is shown at its start, and 1 until it is over.
  CHECK(next_card_clock(view, true, 3'000'000) == "Starts in 0:03");
  CHECK(next_card_clock(view, true, 2'100'000) == "Starts in 0:03");
  CHECK(next_card_clock(view, true, 1) == "Starts in 0:01");
  // Without chained playback nothing starts: the skip leads to the end of the video.
  CHECK(next_card_clock(view, false, 3'000'000) == "Skips the credits in 0:03");
  // Two seconds before the end, the end comes first.
  CHECK(next_card_clock(at(1'418'000'000), true, 3'000'000) == "Starts in 0:02");
  CHECK(next_card_clock(at(1'418'000'000), false, 3'000'000).empty());
}

TEST_CASE("Next card: a clip shorter than the lead does not show it from its first frame (E37-06)",
          "[app][next_card]") {
  ControlsView clip;
  clip.duration_us = 15'000'000;
  clip.position_us = 0;
  CHECK_FALSE(next_card_due(clip, "Show - 03"));
  clip.position_us = 12'000'000;  // the last quarter
  CHECK(next_card_due(clip, "Show - 03"));
}

}  // namespace
}  // namespace kirari::app::play
