// The text of WebVTT cues (W3C WebVTT, "cue text") converted to ASS.
#include <string>

#include <ass/ass.h>
#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/srt.h"
#include "subs/subtitle_track.h"

using kirari::subs::srt_text_to_ass;
using kirari::subs::webvtt_text_to_ass;

TEST_CASE("webvtt_text_to_ass: tags without an ASS equivalent disappear, their text stays", "[webvtt]") {
  CHECK(webvtt_text_to_ass("<v Frieren>Hello &amp; welcome</v>") == "Hello & welcome");
  CHECK(webvtt_text_to_ass("<v.loud Esme O'Neill>Hey!") == "Hey!");
  CHECK(webvtt_text_to_ass("<c.yellow.bg_blue>A yellow line</c.yellow.bg_blue> &lt;3") == "A yellow line <3");
  CHECK(webvtt_text_to_ass("<lang en-GB>colour</lang>") == "colour");
  CHECK(webvtt_text_to_ass("<ruby>base<rt>reading</rt></ruby>") == "basereading");
}

TEST_CASE("webvtt_text_to_ass: italic, bold and underline, with their classes", "[webvtt]") {
  CHECK(webvtt_text_to_ass("<i>a</i> <b>b</b> <u>c</u>") == srt_text_to_ass("<i>a</i> <b>b</b> <u>c</u>"));
  CHECK(webvtt_text_to_ass("<i.foreignphrase><lang en>playoff</lang></i>") == "{\\i1}playoff{\\i}");
  CHECK(webvtt_text_to_ass("<b.a.b>x</b>") == "{\\b1}x{\\b}");
}

TEST_CASE("webvtt_text_to_ass: the timestamps inside a cue disappear", "[webvtt]") {
  CHECK(webvtt_text_to_ass("<00:00:01.500><c>One</c> <00:02.000>two") == "One two");
}

TEST_CASE("webvtt_text_to_ass: character references", "[webvtt]") {
  CHECK(webvtt_text_to_ass("a&nbsp;b&lrm;&rlm;") ==
        "a\xC2\xA0"
        "b\xE2\x80\x8E\xE2\x80\x8F");
  CHECK(webvtt_text_to_ass("&quot;it&#39;s&quot; &apos;&#x2026;&apos; &#x1F600;") ==
        "\"it's\" '\xE2\x80\xA6' \xF0\x9F\x98\x80");
  CHECK(webvtt_text_to_ass("&amp;lt;") == "&lt;");  // decoded once
  // What is not a reference stays text.
  CHECK(webvtt_text_to_ass("Q&A & more; &unknown; &#; &#xZZ; &#0; &#xD800; &#x110000; &amp") ==
        "Q&A & more; &unknown; &#; &#xZZ; &#0; &#xD800; &#x110000; &amp");
  // A decoded brace does not open an ASS block, a decoded "<" does not open a tag.
  CHECK(webvtt_text_to_ass("&#123;\\pos(0,0)}x") == "\\{\\pos(0,0)}x");
  CHECK(webvtt_text_to_ass("&lt;i&gt;x") == "<i>x");
}

TEST_CASE("webvtt_text_to_ass: text that only looks like a tag stays", "[webvtt]") {
  CHECK(webvtt_text_to_ass("I <3 you, <i>really</i>") == "I <3 you, {\\i1}really{\\i}");
  CHECK(webvtt_text_to_ass("a < b > c") == "a < b > c");
  CHECK(webvtt_text_to_ass("one\ntwo\r\n{\\an8}{Sigh}") == "one\\Ntwo\\N{\\an8}\\{Sigh}");
  // Runs of openings without a closing stay linear.
  const std::string trap = std::string(400'000, '<') + std::string(400'000, '&');
  CHECK(webvtt_text_to_ass(trap) == trap);
}

TEST_CASE("Line break tag: a new line, in SRT and in WebVTT", "[srt][webvtt]") {
  CHECK(srt_text_to_ass("one<br>two<BR/>three<br />four") == "one\\Ntwo\\Nthree\\Nfour");
  CHECK(webvtt_text_to_ass("one<br>two") == "one\\Ntwo");
}

TEST_CASE("SubtitleTrack: the packets of a WebVTT track are read as cues", "[track][webvtt]") {
  auto library = kirari::subs::AssLibrary::create();
  REQUIRE(library);
  const kirari::subs::SubtitlePacket cue{
      .start_us = 0, .duration_us = 1'000'000, .data = "<v Frieren>Hello &amp; welcome</v>"};
  auto webvtt = kirari::subs::SubtitleTrack::text(*library, kirari::subs::TextLook::Outline,
                                                  kirari::subs::TextMarkup::WebVtt);
  REQUIRE(webvtt);
  REQUIRE(webvtt->add_packet(cue));
  REQUIRE(webvtt->event_count() == 1);
  CHECK(std::string(webvtt->get()->events[0].Text) == "Hello & welcome");
  // An SRT keeps "&amp;" and an unknown tag: they are its text.
  auto srt = kirari::subs::SubtitleTrack::text(*library);
  REQUIRE(srt);
  REQUIRE(srt->add_packet(cue));
  CHECK(std::string(srt->get()->events[0].Text) == cue.data);
}
