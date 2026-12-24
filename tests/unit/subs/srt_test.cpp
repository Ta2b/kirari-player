#include "subs/srt.h"

#include <chrono>
#include <string>

#include <catch2/catch_test_macros.hpp>

using kirari::RefusalCode;
using kirari::subs::parse_srt;
using kirari::subs::srt_text_to_ass;

TEST_CASE("parse_srt: numbers, CRLF, BOM and exact timestamps", "[srt]") {
  const auto cues = parse_srt(
      "\xEF\xBB\xBF"
      "1\r\n"
      "00:00:01,500 --> 00:00:03,250\r\n"
      "First line\r\n"
      "<i>second</i>\r\n"
      "\r\n"
      "2\r\n"
      "01:02:03.004 --> 01:02:04.000 X1:10 X2:20\r\n"
      "End\r\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 2);
  CHECK((*cues)[0].start_us == 1'500'000);
  CHECK((*cues)[0].end_us == 3'250'000);
  CHECK((*cues)[0].text == "First line\n<i>second</i>");
  CHECK((*cues)[1].start_us == ((1 * 60 + 2) * 60 + 3) * 1'000'000LL + 4'000);
  CHECK((*cues)[1].end_us == ((1 * 60 + 2) * 60 + 4) * 1'000'000LL);
  CHECK((*cues)[1].text == "End");
}

TEST_CASE("parse_srt: optional numbers, extra blank lines, empty file", "[srt]") {
  const auto cues =
      parse_srt("\n\n00:00:00,000 --> 00:00:01,000\nA\n\n\n\n00:00:02,000 --> 00:00:03,000\nB\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 2);
  CHECK((*cues)[1].text == "B");
  const auto empty = parse_srt("");
  REQUIRE(empty);
  CHECK(empty->empty());
}

TEST_CASE("parse_srt: a blank line between the number and the timestamp (E32-05)", "[srt]") {
  const auto cues =
      parse_srt("1\n\n00:00:01,000 --> 00:00:02,000\nA\n\n2\n\n00:00:03,000 --> 00:00:04,000\nB\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 2);
  CHECK((*cues)[0].start_us == 1'000'000);
  CHECK((*cues)[0].text == "A");  // the next cue's number is not its text
  CHECK((*cues)[1].text == "B");
}

TEST_CASE("parse_srt: timestamps delimit the cues, even without a blank line", "[srt]") {
  // Number stuck to the previous text, blank line in a text, numeric text: FFmpeg's SRT demuxer (current
  // player) reads these files this way.
  const auto cues = parse_srt(
      "1\n00:00:01,000 --> 00:00:02,000\nA\n"
      "2\n00:00:03,000 --> 00:00:04,000\nB1\n\nB2\n\n"
      "3\n00:00:05,000 --> 00:00:06,000\n42\n2009\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 3);
  CHECK((*cues)[0].text == "A");
  CHECK((*cues)[1].start_us == 3'000'000);
  CHECK((*cues)[1].text == "B1\nB2");
  CHECK((*cues)[2].text == "42\n2009");  // a number without a timestamp after it stays text

  const auto bare = parse_srt("00:00:01,000 --> 00:00:02,000\nA\n00:00:03,000 --> 00:00:04,000\nB\n");
  REQUIRE(bare);
  REQUIRE(bare->size() == 2);
  CHECK((*bare)[0].text == "A");
  CHECK((*bare)[1].text == "B");
}

TEST_CASE("parse_srt: a cue with a malformed timestamp is discarded, not the file", "[srt]") {
  std::vector<std::string> skipped;
  const auto broken = parse_srt(
      "1\n00:00:01,000 --> 00:00:02,000\nA\n\n2\n00:00:03,000 --> 00:00:04\nB\n\n3\n"
      "00:00:05,000 --> 00:00:06,000\nC\n",
      &skipped);
  REQUIRE(broken);
  REQUIRE(broken->size() == 2);
  CHECK(broken->at(0).text == "A");
  CHECK(broken->at(1).text == "C");
  REQUIRE(skipped.size() == 1);
  CHECK(skipped.front().find("line 6") != std::string::npos);
  // An arrow in a dialogue is not a timestamp.
  const auto arrow = parse_srt("00:00:01,000 --> 00:00:02,000\nA --> B\n");
  REQUIRE(arrow);
  CHECK(arrow->front().text == "A --> B");
}

TEST_CASE("parse_srt: a cue shifted before the start of the video", "[srt]") {
  // At the head: the cue already over goes, the one still on screen is kept from the start.
  std::vector<std::string> skipped;
  const auto head = parse_srt(
      "1\n-00:00:03,000 --> -00:00:01,500\nA\n\n2\n-00:00:01,000 --> 00:00:02,000\nB\n\n"
      "3\n00:00:03,000 --> 00:00:04,000\nC\n",
      &skipped);
  REQUIRE(head);
  REQUIRE(head->size() == 2);
  CHECK(head->at(0).text == "B");
  CHECK(head->at(0).start_us == 0);
  CHECK(head->at(0).end_us == 2'000'000);
  CHECK(head->at(1).text == "C");
  REQUIRE(skipped.size() == 1);
  CHECK(skipped.front().find("line 2") != std::string::npos);
  // Further on: neither its number nor its timestamp goes into the text before it.
  const auto middle =
      parse_srt("1\n00:00:01,000 --> 00:00:02,000\nA\n\n2\n-00:00:01,000 --> -00:00:00,500\nB\n");
  REQUIRE(middle);
  REQUIRE(middle->size() == 1);
  CHECK(middle->front().text == "A");
  // A dialogue dash is not a sign.
  const auto dash = parse_srt("00:00:01,000 --> 00:00:02,000\n- A --> B\n");
  REQUIRE(dash);
  CHECK(dash->front().text == "- A --> B");
}

TEST_CASE("parse_srt: refuses an out-of-range or malformed timestamp, with the line", "[srt]") {
  const auto minutes = parse_srt("1\n00:61:00,000 --> 00:62:00,000\nA\n");
  REQUIRE_FALSE(minutes);
  CHECK(minutes.error().code == RefusalCode::SubtitleFormat);
  CHECK(minutes.error().detail.find("line 2") != std::string::npos);

  const auto backwards = parse_srt("00:00:05,000 --> 00:00:04,000\nA\n");
  REQUIRE_FALSE(backwards);
  CHECK(backwards.error().detail.find("end before start") != std::string::npos);

  const auto short_millis = parse_srt("00:00:01,5 --> 00:00:02,000\nA\n");  // integer, like FFmpeg
  REQUIRE(short_millis);
  CHECK(short_millis->front().start_us == 1'005'000);
  CHECK_FALSE(parse_srt("00:00:01,000 -> 00:00:02,000\nA\n"));       // arrow
  CHECK_FALSE(parse_srt("00:00:01,000 --> 00:00:02,000junk\nA\n"));  // sequence stuck together
  CHECK_FALSE(parse_srt("Hello\n"));
  CHECK_FALSE(parse_srt("1\n"));
}

// What comes before the first timestamp is no cue, and a number may carry a mark, as FFmpeg reads it.
TEST_CASE("parse_srt: numbers written 1. and lines before the first cue", "[srt]") {
  const auto dotted =
      parse_srt("1.\n00:00:01,000 --> 00:00:02,000\nOne\n\n2.\n00:00:03,000 --> 00:00:04,000\nIn\n1945.\n");
  REQUIRE(dotted);
  REQUIRE(dotted->size() == 2);
  CHECK(dotted->at(0).text == "One");
  CHECK(dotted->at(1).text == "In\n1945.");
  const auto credit = parse_srt("Subtitles by Group\n\n1\n00:00:01,000 --> 00:00:02,000\nOne\n");
  REQUIRE(credit);
  REQUIRE(credit->size() == 1);
  CHECK(credit->front().text == "One");
  // Where the numbers are plain, a year with its full stop stays a line of the text before it.
  const auto plain =
      parse_srt("1\n00:00:01,000 --> 00:00:02,000\nIt was\n1945.\n00:00:03,000 --> 00:00:04,000\nTwo\n");
  REQUIRE(plain);
  REQUIRE(plain->size() == 2);
  CHECK(plain->at(0).text == "It was\n1945.");
  // No timestamp at all: not SRT, said at the first line.
  const auto text = parse_srt("\nChapter 1\n\nIt was a dark night.\n");
  REQUIRE_FALSE(text);
  CHECK(text.error().detail.find("line 2") != std::string::npos);
}

// "<" without ">" before the end made the search for ">" go to the end for each one (quadratic: minutes for 1
// MB). A tag of more than 256 bytes stays text.
TEST_CASE("srt_text_to_ass: a run of \"<\" without a tag stays linear", "[srt]") {
  const std::string trap = std::string(400'000, '<') + ">";
  const std::string out = srt_text_to_ass(trap);
  CHECK(out.size() == trap.size());
  CHECK(srt_text_to_ass("<" + std::string(300, 'a') + ">x") == "<" + std::string(300, 'a') + ">x");
  CHECK(srt_text_to_ass("<i>x</i>") == "{\\i1}x{\\i}");
}

TEST_CASE("srt_text_to_ass: styles, line breaks and ASS blocks", "[srt]") {
  // A closing tag goes back to the style, which is bold: "{\b0}" would leave the rest of the line thin.
  CHECK(srt_text_to_ass("<i>a</i> <B>b</B> <u>c</u> <s>d</s>") ==
        "{\\i1}a{\\i} {\\b1}b{\\b} {\\u1}c{\\u} {\\s1}d{\\s}");
  CHECK(srt_text_to_ass("one\ntwo\r\nthree") == "one\\Ntwo\\Nthree");
  CHECK(srt_text_to_ass("{\\an8}at the top") == "{\\an8}at the top");
  CHECK(srt_text_to_ass("I <3 subtitles") == "I <3 subtitles");
  CHECK(srt_text_to_ass("a < b > c") == "a < b > c");
  CHECK(srt_text_to_ass("<i>not closed") == "{\\i1}not closed");
}

// A {…} block without a tag is a comment for libass, so the text would disappear.
TEST_CASE("srt_text_to_ass: text braces are escaped, those of ASS tags pass", "[srt]") {
  CHECK(srt_text_to_ass("{Sigh} Hello") == "\\{Sigh} Hello");
  CHECK(srt_text_to_ass("{\\an8}at the top {music}") == "{\\an8}at the top \\{music}");
  CHECK(srt_text_to_ass("end {") == "end \\{");
}

// An SRT whose lines only end with '\r' reads like the others.
TEST_CASE("parse_srt: '\\r' line endings alone and mixed", "[srt]") {
  for (const char* text :
       {"1\r00:00:01,000 --> 00:00:03,000\rHello\ryou\r\r2\r00:00:04,000 --> 00:00:05,000\rEnd\r",
        "1\r\n00:00:01,000 --> 00:00:03,000\nHello\ryou\r\n\n2\n00:00:04,000 --> 00:00:05,000\rEnd"}) {
    const auto cues = parse_srt(text);
    REQUIRE(cues);
    REQUIRE(cues->size() == 2);
    CHECK((*cues)[0].text == "Hello\nyou");
    CHECK((*cues)[1].text == "End");
  }
}

TEST_CASE("srt_text_to_ass: colors and fonts, restored at closing", "[srt]") {
  CHECK(srt_text_to_ass("<font color=\"#FF8000\">orange</font>") == "{\\c&H0080FF&}orange{\\c}");
  CHECK(srt_text_to_ass("<font color=red>red</font>") == "{\\c&H0000FF&}red{\\c}");
  CHECK(srt_text_to_ass("<font face='Noto Sans' size=\"20\">x</font>") == "{\\fnNoto Sans\\fs20}x{\\fn\\fs}");
  // The HTML scale 1 to 7 becomes readable sizes, beyond that bounded points.
  CHECK(srt_text_to_ass("<font size=\"3\">x</font>") == "{\\fs22}x{\\fs}");  // the style's size
  CHECK(srt_text_to_ass("<font size=\"5\">x</font>") == "{\\fs33}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"20\">x</font>") == "{\\fs20}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"5px\">x</font>") == "{\\fs5}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"9999\">x</font>") == "{\\fs200}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"+1\">x</font>") == "x");
  // Nothing of the value leaves the tag block.
  CHECK(srt_text_to_ass("<font face=\"a}{\\p1\">x</font>") == "x");
  CHECK(srt_text_to_ass("<font size=\"1}{\\p1\">x</font>") == "x");
  // Nesting: closing returns the enclosing tag's color.
  CHECK(srt_text_to_ass("<font color=\"#0000FF\">b<font color=\"#00FF00\">v</font>b</font>") ==
        "{\\c&HFF0000&}b{\\c&H00FF00&}v{\\c&HFF0000&}b{\\c}");
  // Unreadable color: the tag is recognized, without effect.
  CHECK(srt_text_to_ass("<font color=\"royal-blue\">x</font>") == "x");
}

// Each closing walked the tags still open: a cue of 1 MB took seconds, a file of 12 MB froze the closing.
TEST_CASE("srt_text_to_ass: font tags closed under many open ones stay linear", "[srt]") {
  constexpr int kOpen = 60'000;
  constexpr int kClosed = 20'000;
  std::string cue = "<font color=\"red\">";
  std::string expected = "{\\c&H0000FF&}";
  for (int i = 0; i < kOpen; ++i) cue += "<font>";
  for (int i = 0; i < kClosed; ++i) {
    cue += "<font size=\"20\">x</font>";
    expected += "{\\fs20}x{\\fs}";
  }
  // The color comes back from the outermost tag, whatever the depth.
  cue += "<font color=\"lime\">y</font>z";
  expected += "{\\c&H00FF00&}y{\\c&H0000FF&}z";
  for (int i = 0; i < kOpen; ++i) cue += "</font>";
  cue += "end</font>";
  expected += "end{\\c}";
  const auto start = std::chrono::steady_clock::now();
  const std::string out = srt_text_to_ass(cue);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
  CHECK((out == expected));  // in parentheses: a failure does not print the megabyte
}

TEST_CASE("text_track_header: a Default style and an event format", "[srt]") {
  const std::string_view header = kirari::subs::text_track_header();
  CHECK(header.find("[Script Info]") != std::string_view::npos);
  CHECK(header.find("Style: Default,") != std::string_view::npos);
  CHECK(header.find("Format: Layer, Start, End, Style") != std::string_view::npos);
}

TEST_CASE("text_track_header: the box is a BorderStyle 4, the outline a BorderStyle 1", "[srt]") {
  using kirari::subs::TextLook;
  const std::string_view outline = kirari::subs::text_track_header(TextLook::Outline);
  const std::string_view box = kirari::subs::text_track_header(TextLook::Box);
  CHECK(outline.find(",0,0,1,1,1,2,") != std::string_view::npos);
  CHECK(box.find(",&HFF000000,&H60000000,") != std::string_view::npos);
  CHECK(box.find(",0,0,4,3,0,2,") != std::string_view::npos);
  CHECK(box.find("[Events]") != std::string_view::npos);
  CHECK(outline == kirari::subs::text_track_header());
}
