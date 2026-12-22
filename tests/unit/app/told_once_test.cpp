#include "app/play/player/told_once.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("A missing sound is told once per video, whatever reopens", "[app][notices]") {
  ToldOnce told;
  const Refusal no_output{RefusalCode::AudioDeviceUnavailable, "no audio output: playing without sound"};
  CHECK(told.first(no_output));
  CHECK_FALSE(told.first(no_output));  // the output refused again, or the chain reopened
  const Refusal codec{RefusalCode::AudioCodecUnavailable, "no audio decoder for \"dolby_e\""};
  CHECK(told.first(codec));
  CHECK_FALSE(told.first(codec));
  CHECK_FALSE(told.first(no_output));
  // Another track chosen since: another codec, another cause.
  CHECK(told.first({RefusalCode::AudioCodecUnavailable, "no audio decoder for \"atrac9\""}));
}

TEST_CASE("What answers a gesture is told each time", "[app][notices]") {
  ToldOnce told;
  const Refusal seek{RefusalCode::SeekFailed, "seek to 12 s"};
  CHECK(told.first(seek));
  CHECK(told.first(seek));
  const Refusal dropped{RefusalCode::SubtitleUnreadable, "Episode 01.ass: read"};
  CHECK(told.first(dropped));
  CHECK(told.first(dropped));
}

}  // namespace
}  // namespace kirari::app::play
