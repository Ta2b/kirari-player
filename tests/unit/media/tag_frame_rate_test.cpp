#include <string>

#include <catch2/catch_test_macros.hpp>

#include "media/frame_rate.h"
#include "media/tag_text.h"

using kirari::media::clean_tag_text;
using kirari::media::Rational;
using kirari::media::standard_frame_rate;
using kirari::media::track_frame_rate;

// An average estimated by the container falls back on the broadcast rate.
TEST_CASE("standard_frame_rate: estimated averages find their frame rate again", "[media][frame_rate]") {
  CHECK(standard_frame_rate({2997, 100}) == Rational{30000, 1001});
  CHECK(standard_frame_rate({29970, 1000}) == Rational{30000, 1001});
  CHECK(standard_frame_rate({23976, 1000}) == Rational{24000, 1001});
  CHECK(standard_frame_rate({23977, 1000}) == Rational{24000, 1001});
  CHECK(standard_frame_rate({24, 1}) == Rational{24, 1});
  CHECK(standard_frame_rate({10000, 400}) == Rational{25, 1});
  CHECK(standard_frame_rate({119880, 1000}) == Rational{120000, 1001});
}

TEST_CASE("standard_frame_rate: a distant or invalid frame rate stays as is", "[media][frame_rate]") {
  CHECK(standard_frame_rate({2350, 100}) == Rational{2350, 100});  // VFR at 23.5 fps
  CHECK(standard_frame_rate({15, 1}) == Rational{15, 1});
  CHECK(standard_frame_rate({}) == Rational{});
  CHECK(standard_frame_rate({0, 1}) == Rational{0, 1});
}

TEST_CASE("standard_frame_rate: a forged denominator does not overflow into a standard rate (E56-02)",
          "[media][frame_rate]") {
  CHECK(standard_frame_rate({1, 100000000}) == Rational{1, 100000000});
  CHECK(standard_frame_rate({1, 1000000000}) == Rational{1, 1000000000});
  CHECK(standard_frame_rate({1, 2147483647}) == Rational{1, 2147483647});
  // Large but honest terms still find their rate.
  CHECK(standard_frame_rate({24000000, 1001000}) == Rational{24000, 1001});
}

TEST_CASE("track_frame_rate: a duration rounded to the millisecond gives the stream's rate (P27-01)",
          "[media][frame_rate]") {
  constexpr Rational kFilm{24000, 1001};
  constexpr Rational kVideo{30000, 1001};
  // 42 ms in the MKV, and what its first images give without a duration.
  CHECK(track_frame_rate({.average = {500, 21}, .coded = kFilm}) == kFilm);
  CHECK(track_frame_rate({.average = {293, 12}, .coded = kFilm}) == kFilm);
  CHECK(track_frame_rate({.average = {1000, 33}, .coded = kVideo}) == kVideo);
  // The stream says nothing, or the rate of its fields: the rounding is enough.
  CHECK(track_frame_rate({.average = {500, 21}}) == kFilm);
  CHECK(track_frame_rate({.average = {500, 21}, .coded = kVideo}) == kFilm);
  CHECK(track_frame_rate({.average = {1000, 33}}) == kVideo);
  CHECK(track_frame_rate({.average = {1000, 17}, .coded = {60000, 1001}}) == Rational{60000, 1001});
  // An AVI of H.264 images counted twice.
  CHECK(track_frame_rate({.average = {48000, 1001}, .base = kFilm}) == kFilm);
}

TEST_CASE("track_frame_rate: images counted twice at a rate whose double is usual too",
          "[media][frame_rate]") {
  constexpr Rational kPal{25, 1};
  constexpr Rational kVideo{30000, 1001};
  constexpr Rational kFields{60000, 1001};
  CHECK(track_frame_rate({.average = {50, 1}, .coded = kPal, .base = kPal}) == kPal);
  CHECK(track_frame_rate({.average = kFields, .coded = kVideo, .base = kVideo}) == kVideo);
  CHECK(track_frame_rate({.average = {60, 1}, .coded = {30, 1}, .base = {30, 1}}) == Rational{30, 1});
  CHECK(track_frame_rate({.average = {120000, 1001}, .coded = kFields, .base = kFields}) == kFields);
  // Really played at the double: the instants say so, whatever the stream says.
  CHECK(track_frame_rate({.average = kFields, .coded = kFields, .base = kFields}) == kFields);
  CHECK(track_frame_rate({.average = kFields, .coded = kVideo, .base = kFields}) == kFields);
  CHECK(track_frame_rate({.average = {50, 1}, .coded = {50, 1}, .base = kPal}) == Rational{50, 1});
}

TEST_CASE("track_frame_rate: an average that rounds nothing stays the file's", "[media][frame_rate]") {
  constexpr Rational kFilm{24000, 1001};
  // Already a usual rate: what the stream says does not count (soft telecine: 29.97 written, 23.976 played).
  CHECK(track_frame_rate({.average = {24, 1}, .coded = kFilm}) == Rational{24, 1});
  CHECK(track_frame_rate({.average = kFilm, .coded = {30000, 1001}}) == kFilm);
  // An episode that mixes 23.976 and 29.97, a clip at 15, a game at 144.
  CHECK(track_frame_rate({.average = {2650, 100}, .coded = kFilm}) == Rational{2650, 100});
  CHECK(track_frame_rate({.average = {15, 1}}) == Rational{15, 1});
  CHECK(track_frame_rate({.average = {144, 1}, .coded = {144, 1}}) == Rational{144, 1});
  // No average: the lowest rate that holds the instants, as before; nothing at all: unknown.
  CHECK(track_frame_rate({.base = {2997, 100}}) == Rational{30000, 1001});
  CHECK(track_frame_rate({}) == Rational{});
  CHECK(track_frame_rate({.average = {1, 2147483647}, .coded = kFilm, .base = kFilm}) ==
        Rational{1, 2147483647});
}

// A track title comes from the file.
TEST_CASE("clean_tag_text: UTF-8 repaired, controls and bidirectional marks removed", "[media][tag]") {
  CHECK(clean_tag_text("Japanese 5.1") == "Japanese 5.1");
  CHECK(clean_tag_text("Fran\xC3\xA7"
                       "ais") ==
        "Fran\xC3\xA7"
        "ais");
  CHECK(clean_tag_text("Fran\xE7"
                       "ais") ==
        "Fran\xEF\xBF\xBD"
        "ais");  // mislabeled Latin-1
  CHECK(clean_tag_text("a\nb\tc") == "a b c");
  CHECK(clean_tag_text("before\xE2\x80\xAE"
                       "after") == "beforeafter");              // U+202E
  CHECK(clean_tag_text("x\xE2\x81\xA6y\xE2\x81\xA9") == "xy");  // U+2066, U+2069
  CHECK(clean_tag_text("Subtitles\xE2\x80\xA8"
                       "Full") == "Subtitles Full");  // U+2028
  CHECK(clean_tag_text("a\xC2\x85"
                       "b") == "a b");                        // U+0085, C1
  CHECK(clean_tag_text("\xEF\xBB\xBFz\xE2\x80\x8B") == "z");  // U+FEFF, U+200B
  CHECK(clean_tag_text("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E") == "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E");
}

TEST_CASE("clean_tag_text: cut at 256 bytes, never in the middle of a character", "[media][tag]") {
  std::string text;
  for (int i = 0; i < 200; ++i) text += "\xE6\x97\xA5";  // 600 bytes
  const std::string cut = clean_tag_text(text);
  CHECK(cut.size() == 255);  // 85 three-byte characters
  CHECK(clean_tag_text(std::string(1000, 'a')).size() == kirari::media::kMaxTagBytes);
}
