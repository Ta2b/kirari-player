#include <string>

#include <catch2/catch_test_macros.hpp>

#include "media/frame_rate.h"
#include "media/tag_text.h"

using kirari::media::clean_tag_text;
using kirari::media::Rational;
using kirari::media::standard_frame_rate;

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
