// Where the timestamps of a file start over: the picture and the sound go back together. Everything an
// ordinary or a damaged file can hold besides is played as it is.
#include "media/splice_finder.h"

#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::media {
namespace {

using State = SpliceFinder::State;

constexpr int kPicture = 0;
constexpr int kSound = 1;
constexpr std::int64_t kFrameMs = 40;

// A file, packet by packet.
struct File {
  SpliceFinder finder;
  State last = State::None;
  int opened = 0;
  int beyond = 0;  // of the packets of the last open question

  State packet(int track, std::int64_t pts_ms, std::int64_t dts_ms) {
    const Packet packet{
        .track = track, .pts_us = pts_ms * 1'000, .dts_us = dts_ms * 1'000, .duration_us = kFrameMs * 1'000};
    const State before = last;
    last = finder.note(packet, track == kPicture ? TrackKind::Video : TrackKind::Audio);
    if (last == State::Open && before != State::Open) {
      ++opened;
      beyond = 0;
    }
    if (finder.beyond()) ++beyond;
    return last;
  }
  State packet(int track, std::int64_t ms) { return packet(track, ms, ms); }
  // Both tracks from from_ms to to_ms, the sound late_ms behind the picture in the file, as in a transport
  // stream; until the search says something else than quiet.
  void play(std::int64_t from_ms, std::int64_t to_ms, std::int64_t late_ms = 0, State quiet = State::None) {
    for (std::int64_t ms = from_ms; ms < to_ms + late_ms; ms += kFrameMs) {
      if (ms < to_ms && packet(kPicture, ms) != quiet) return;
      if (ms - late_ms >= from_ms && packet(kSound, ms - late_ms) != quiet) return;
    }
  }
};

TEST_CASE("Splice: a second recording dated from the start again is found", "[media][splice]") {
  File file;
  file.play(0, 20'000, 400);
  REQUIRE(file.last == State::None);
  CHECK(file.packet(kPicture, 0) == State::Open);
  CHECK(file.packet(kPicture, 40) == State::Open);
  CHECK(file.packet(kSound, -80) == State::Found);
  CHECK(file.beyond == 3);
  CHECK(file.finder.stops_us() == 20'000'000);
  CHECK(file.finder.restarts_us() == -80'000);
  // And the next one, once the second has played.
  file.play(80, 5'000);
  REQUIRE(file.last == State::None);
  CHECK(file.packet(kSound, 0) == State::Open);  // the sound first, this time
  CHECK(file.packet(kPicture, 40) == State::Found);
  CHECK(file.finder.stops_us() == 5'000'000);
}

TEST_CASE("Splice: the end of the first recording still comes after the first picture of the second",
          "[media][splice]") {
  File file;
  file.play(0, 20'000);
  CHECK(file.packet(kPicture, 0) == State::Open);
  CHECK(file.packet(kSound, 20'000) == State::Open);
  CHECK_FALSE(file.finder.beyond());
  CHECK(file.packet(kSound, 0) == State::Found);
  CHECK(file.finder.beyond());
  CHECK(file.finder.stops_us() == 20'040'000);
}

TEST_CASE("Splice: the order of the B-frames is not one", "[media][splice]") {
  File file;
  file.play(0, 4'000);
  // Presented 0.8 s apart, decoded in order.
  CHECK(file.packet(kPicture, 4'800, 4'000) == State::None);
  CHECK(file.packet(kPicture, 4'400, 4'040) == State::None);
  CHECK(file.packet(kPicture, 4'000, 4'080) == State::None);
  // Without a decoding date, and under a second.
  CHECK(file.finder.note({.track = kPicture, .pts_us = 4'900'000}, TrackKind::Video) == State::None);
  CHECK(file.finder.note({.track = kPicture, .pts_us = 4'100'000}, TrackKind::Video) == State::None);
  CHECK(file.opened == 0);
}

TEST_CASE("Splice: a picture or a sound that goes back alone is played as it is", "[media][splice]") {
  File file;
  file.play(0, 20'000);
  SECTION("one wrong date") {
    CHECK(file.packet(kPicture, 0) == State::Open);
    CHECK(file.packet(kSound, 20'000) == State::Open);
    CHECK(file.packet(kPicture, 20'080) == State::Refused);
  }
  SECTION("the picture for good") {
    std::int64_t ms = 0;
    while (ms < 5'000 && file.packet(kPicture, ms) == State::Open &&
           file.packet(kSound, 20'000 + ms) == State::Open)
      ms += kFrameMs;
    CHECK(file.last == State::Refused);
    CHECK(ms <= 2'000);
    // Asked once: the picture goes on from there.
    CHECK(file.packet(kPicture, ms + kFrameMs) == State::None);
    CHECK(file.packet(kSound, 20'000 + ms + kFrameMs) == State::None);
  }
  SECTION("the sound for good") {
    std::int64_t ms = 0;
    while (ms < 5'000 && file.packet(kSound, ms) == State::Open &&
           file.packet(kPicture, 20'000 + ms) == State::Open)
      ms += kFrameMs;
    CHECK(file.last == State::Refused);
  }
  SECTION("at the very end of the file, the sound") {
    CHECK(file.packet(kSound, 0) == State::Open);
    CHECK(file.finder.end() == State::Refused);
  }
}

TEST_CASE("Splice: without a sound, the picture must stay where it went", "[media][splice]") {
  File file;
  for (std::int64_t ms = 0; ms < 20'000; ms += kFrameMs) REQUIRE(file.packet(kPicture, ms) == State::None);
  SECTION("it does") {
    std::int64_t ms = 0;
    while (ms < 5'000 && file.packet(kPicture, ms) == State::Open) ms += kFrameMs;
    CHECK(file.last == State::Found);
    CHECK(ms <= 2'040);
  }
  SECTION("the file ends before") {
    CHECK(file.packet(kPicture, 0) == State::Open);
    CHECK(file.finder.end() == State::Found);
  }
  SECTION("it comes back") {
    CHECK(file.packet(kPicture, 0) == State::Open);
    CHECK(file.packet(kPicture, 40) == State::Open);
    CHECK(file.packet(kPicture, 20'000) == State::Refused);
  }
}

TEST_CASE("Splice: a sound or a still image that stopped long before does not hold the answer",
          "[media][splice]") {
  File file;
  file.play(0, 10'000);
  SECTION("the sound of the first recording stopped") {
    for (std::int64_t ms = 10'000; ms < 20'000; ms += kFrameMs) file.packet(kPicture, ms);
    CHECK(file.packet(kPicture, 0) == State::Open);
    CHECK(file.packet(kSound, 0) == State::Found);
    CHECK(file.finder.stops_us() == 20'000'000);
  }
  SECTION("its last image stays under the sound") {
    for (std::int64_t ms = 10'000; ms < 20'000; ms += kFrameMs) file.packet(kSound, ms);
    CHECK(file.packet(kPicture, 0) == State::Open);
    CHECK(file.packet(kSound, 0) == State::Found);
    CHECK(file.finder.stops_us() == 20'000'000);
  }
  SECTION("the second recording has no sound") {
    std::int64_t ms = 0;
    while (ms < 5'000 && file.packet(kPicture, ms) == State::Open) ms += kFrameMs;
    CHECK(file.last == State::Found);
    // A sound that would come later is not one more jump.
    CHECK(file.packet(kSound, ms) == State::None);
  }
}

TEST_CASE("Splice: a jump forward, a seek and a packet without a date open nothing", "[media][splice]") {
  File file;
  file.play(0, 2'000);
  file.play(90'000, 92'000);
  CHECK(file.finder.note({.track = kPicture}, TrackKind::Video) == State::None);
  CHECK(file.last == State::None);
  file.finder.reset();
  file.play(1'000, 2'000);
  CHECK(file.last == State::None);
  CHECK(file.opened == 0);
}

TEST_CASE("Splice: a line of subtitles goes with the recording it is dated from", "[media][splice]") {
  File file;
  file.play(0, 20'000);
  CHECK(file.packet(kPicture, 0) == State::Open);
  CHECK(file.finder.note({.track = 2, .pts_us = 19'500'000}, TrackKind::Subtitle) == State::Open);
  CHECK_FALSE(file.finder.beyond());
  CHECK(file.finder.note({.track = 2, .pts_us = 500'000}, TrackKind::Subtitle) == State::Open);
  CHECK(file.finder.beyond());
}

}  // namespace
}  // namespace kirari::media
