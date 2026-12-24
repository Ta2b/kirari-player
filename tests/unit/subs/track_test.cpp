#include <algorithm>
#include <format>
#include <string>
#include <string_view>

#include <ass/ass.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../app/captured_log.h"
#include "subs/ass_library.h"
#include "subs/srt.h"
#include "subs/subtitle_track.h"
#include "support.h"

using kirari::RefusalCode;
using kirari::subs::AssLibrary;
using kirari::subs::SubtitlePacket;
using kirari::subs::SubtitleTrack;
using kirari::subs::TrackKind;

namespace {

// Matroska header (CodecPrivate): the reference script without its events.
std::string codec_private() {
  const std::string script(kirari::subs::test::reference_script());
  return script.substr(0, script.find("Dialogue:"));
}

}  // namespace

TEST_CASE("SubtitleTrack: ASS header then Matroska packets, duplicates discarded", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::from_header(*library, codec_private());
  REQUIRE(track);
  CHECK(track->kind() == TrackKind::Ass);
  CHECK(track->event_count() == 0);

  const SubtitlePacket first{
      .start_us = 1'000'000, .duration_us = 2'000'000, .data = "0,0,Default,,0,0,0,,One"};
  const SubtitlePacket second{.start_us = 4'000'000, .duration_us = 1'000'000, .data = "1,0,Top,,0,0,0,,Two"};
  REQUIRE(track->add_packet(first));
  REQUIRE(track->add_packet(second));
  REQUIRE(track->add_packet(first));  // seen again after a seek: same ReadOrder
  CHECK(track->event_count() == 2);
}

TEST_CASE("SubtitleTrack: refuses an empty header or one without an ASS section", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  CHECK(SubtitleTrack::from_header(*library, "").error().code == RefusalCode::SubtitleFormat);
  CHECK(SubtitleTrack::from_header(*library, "not a script").error().code == RefusalCode::SubtitleFormat);
  CHECK(SubtitleTrack::from_ass(*library, "not a script").error().code == RefusalCode::SubtitleFormat);
}

TEST_CASE("SubtitleTrack: text packets converted, duplicates discarded", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::text(*library);
  REQUIRE(track);
  CHECK(track->kind() == TrackKind::Text);
  const SubtitlePacket line{.start_us = 0, .duration_us = 1'000'000, .data = "<i>Hello</i>"};
  REQUIRE(track->add_packet(line));
  REQUIRE(track->add_packet(line));
  REQUIRE(track->add_packet({.start_us = 2'000'000, .duration_us = 1'000'000, .data = "<i>Hello</i>"}));
  CHECK(track->event_count() == 2);
}

TEST_CASE("SubtitleTrack: refuses a packet outside its bounds", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::text(*library);
  REQUIRE(track);
  CHECK(track->add_packet({.start_us = 0, .duration_us = -1, .data = "a"}).error().code ==
        RefusalCode::FieldOutOfRange);
  CHECK(track->add_packet({.start_us = 0, .duration_us = kirari::subs::kMaxEventDurationUs + 1, .data = "a"})
            .error()
            .code == RefusalCode::FieldOutOfRange);
  CHECK(track->add_packet({.start_us = kirari::subs::kMaxTimestampUs + 1, .duration_us = 0, .data = "a"})
            .error()
            .code == RefusalCode::FieldOutOfRange);
  CHECK(
      track
          ->add_packet(
              {.start_us = 0, .duration_us = 0, .data = std::string(kirari::subs::kMaxPacketBytes + 1, 'a')})
          .error()
          .code == RefusalCode::FieldOutOfRange);
  CHECK(track->event_count() == 0);
}

TEST_CASE("SubtitleTrack::load: external .ass and .srt files", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const kirari::subs::test::TempFile ass("track.ASS", kirari::subs::test::reference_script());
  auto from_ass = SubtitleTrack::load(*library, ass.path());
  REQUIRE(from_ass);
  CHECK(from_ass->event_count() == 5);

  const kirari::subs::test::TempFile srt("track.srt",
                                         "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                                         "2\n00:00:03,000 --> 00:00:04,000\n<b>Two</b>\n");
  auto from_srt = SubtitleTrack::load(*library, srt.path());
  REQUIRE(from_srt);
  CHECK(from_srt->kind() == TrackKind::Text);
  CHECK(from_srt->event_count() == 2);
}

TEST_CASE("SubtitleTrack::load: refuses an unknown extension, a missing file or an invalid SRT", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const kirari::subs::test::TempFile unknown("track.txt", "WEBVTT\n");
  CHECK(SubtitleTrack::load(*library, unknown.path()).error().code == RefusalCode::SubtitleFormat);
  CHECK(SubtitleTrack::load(*library, "/path/missing.ass").error().code == RefusalCode::SubtitleUnreadable);
  const kirari::subs::test::TempFile broken("broken.srt", "1\n00:00:02,000 --> 00:00:01,000\nA\n");
  CHECK(SubtitleTrack::load(*library, broken.path()).error().code == RefusalCode::SubtitleFormat);
}

namespace {
std::string first_line(const SubtitleTrack& track) {
  return track.event_count() > 0 ? track.get()->events[0].Text : std::string();
}
}  // namespace

// "et" is Estonian and "Ko" Korean as suffixes; in a title they are words.
TEST_CASE("SubtitleTrack::load: a word of the title is not an encoding", "[track][encoding]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const auto load = [&](std::string_view name, std::string_view line) {
    const kirari::subs::test::TempFile file(name,
                                            "1\n00:00:01,000 --> 00:00:02,000\n" + std::string(line) + "\n");
    auto track = SubtitleTrack::load(*library, file.path());
    return track ? first_line(*track) : track.error().detail;
  };
  constexpr std::string_view kFrench = "Tr\xE8s bien, d\xE9j\xE0 vu";
  for (const char* name :
       {".Garcon.et.le.Heron.2023.fr.srt", ".To.Be.Hero.X.S01E01.VOSTFR.srt", ".El.Viaje.El.Chihiro.es.srt",
        ".Oshi.no.Ko.S03E01.fr.forced.srt", ".Garcon.et.le.Heron.srt"}) {
    INFO(name);
    CHECK(load(name, kFrench) == "Très bien, déjà vu");
  }
  CHECK(load(".Oshi.no.Ko.S03E01.en.srt", "I don\x92t know. It\x92s fine.") == "I don’t know. It’s fine.");
  // The suffixes that end the name still say the encoding, through the marks of the track.
  CHECK(load(".Garcon.et.le.Heron.pl.forced.srt", "za\xBF\xF3\xB3\xE6") == "zażółć");
}

// What follows the video's name holds no word of the title: every suffix of it is read.
TEST_CASE("SubtitleTrack::load: the suffixes after the video's name say the encoding", "[track][encoding]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const std::string cue = "1\n00:00:01,000 --> 00:00:02,000\n";
  const kirari::subs::test::TempFile polish(".Show.01.pl.Group.srt", cue + "za\xBF\xF3\xB3\xE6\n");
  auto track = SubtitleTrack::load(*library, polish.path(), {}, ".pl.group");
  REQUIRE(track);
  CHECK(first_line(*track) == "zażółć");
  // The video is itself called "Oshi.no.Ko": the name of the file ends with a word of the title.
  const kirari::subs::test::TempFile french(".Oshi.no.El.srt", cue + "Tr\xE8s bien\n");
  track = SubtitleTrack::load(*library, french.path(), {}, "");
  REQUIRE(track);
  CHECK(first_line(*track) == "Très bien");
}

// A file dropped by hand, or one that carries the whole name of the video, says its language among the words
// of the release.
TEST_CASE("SubtitleTrack::load: the language after the episode or the year", "[track][encoding]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const auto load = [&](std::string_view name, std::string_view line, std::optional<std::string_view> tags) {
    const kirari::subs::test::TempFile file(name,
                                            "1\n00:00:01,000 --> 00:00:02,000\n" + std::string(line) + "\n");
    auto track = SubtitleTrack::load(*library, file.path(), {}, tags);
    return track ? first_line(*track) : track.error().detail;
  };
  constexpr std::string_view kPolish = "Za\xBF\xF3\xB3\xE6 g\xEA\x9Cl\xB9 ja\x9F\xF1";
  constexpr std::string_view kTurkish =
      "\xDEim\xFE"
      "ek \xE7ok g\xFCzel";
  constexpr std::string_view kHungarian = "\xC1rv\xEDzt\xFBr\xF5";
  CHECK(load(".S01E01.pl.Group.srt", kPolish, {}) == "Zażółć gęślą jaźń");
  CHECK(load(".S01E01.tr.1.srt", kTurkish, {}) == "Şimşek çok güzel");
  // Spelled out, or between spaces.
  for (const char* name : {".Film.2010.POLISH.1080p.srt", " Film (2010) POLISH 1080p.srt",
                           " Show S01E05 PL 1080p.srt", " Show - 05 [PL].srt", " Show - 05 Napisy PL.srt"}) {
    INFO(name);
    CHECK(load(name, kPolish, "") == "Zażółć gęślą jaźń");
  }
  for (const std::optional<std::string_view> tags :
       {std::optional<std::string_view>(), std::optional<std::string_view>("")}) {
    for (const char* name :
         {".2010.HUN.BDRip.x264-GRP.srt", ".2010.Hun.BDRip.XviD-GRP.srt",
          ".2010.1080p.hun.BluRay.x264-GRP.srt", ".2010.HUN.ENG.WEB-DL.srt",
          ".S01E05.The.Title.HUN.1080p.WEB.srt", ".S01E05.The.Title.1080p.WEB.hun.H264-GRP.srt"}) {
      INFO(name);
      CHECK(load(name, kHungarian, tags) == "Árvíztűrő");
    }
    // The title of an episode, or of the film, is not read.
    for (const char* name :
         {".S01E05.Le.Garcon.et.le.Heron.srt", ".S01E05.He.Came.Back.1080p.WEB.srt",
          ".S01E05.C.Est.La.Vie.1080p.WEB.x264-GRP.srt", ".S01E05.Les.Gens.Et.Lit.1080p.srt",
          ".Garcon.et.le.Heron.2023.1080p.srt", ".S01E05.Et.Cetera.srt", " Garcon et le Heron 2023 1080p.srt",
          ".Hides.Her.Feelings.in.Russian.S01E05.1080p.srt",
          " Hides Her Feelings in Russian - 05 (1080p).srt"}) {
      INFO(name);
      CHECK(load(name, "Tr\xE8s bien, d\xE9j\xE0 vu", tags) == "Très bien, déjà vu");
    }
  }
  // Another language after the name of the video: that one.
  CHECK(load(".2010.HUN.BDRip.x264-GRP.fr.srt", "Tr\xE8s bien", ".fr") == "Très bien");
  CHECK(load(".Oshi.no.Ko.srt", "Tr\xE8s bien, d\xE9j\xE0 vu", "") == "Très bien, déjà vu");
}

TEST_CASE("SubtitleTrack::load: a WebVTT file named .srt", "[track][webvtt]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = kirari::subs::test::srt_track(
      *library, "WEBVTT\n\n00:01.000 --> 00:02.000\n<v Anna>Hi\n\n00:03.000 --> 00:04.000\nBye\n");
  REQUIRE(track);
  CHECK(track->event_count() == 2);
  CHECK(first_line(*track) == "Hi");
}

TEST_CASE("AssLibrary::add_font: refuses an empty font or one without a name", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const std::vector<std::byte> one{std::byte{1}};
  CHECK(library->add_font("", one).error().code == RefusalCode::FieldOutOfRange);
  CHECK(library->add_font("empty.ttf", {}).error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("to_ms: nearest millisecond, half toward +∞", "[track]") {
  STATIC_REQUIRE(kirari::subs::to_ms(0) == 0);
  STATIC_REQUIRE(kirari::subs::to_ms(499) == 0);
  STATIC_REQUIRE(kirari::subs::to_ms(500) == 1);
  STATIC_REQUIRE(kirari::subs::to_ms(1'234'567) == 1235);
  STATIC_REQUIRE(kirari::subs::to_ms(-499) == 0);
  STATIC_REQUIRE(kirari::subs::to_ms(-500) == 0);
  STATIC_REQUIRE(kirari::subs::to_ms(-501) == -1);
  STATIC_REQUIRE(kirari::subs::to_ms(-1500) == -1);
}

TEST_CASE("SubtitleTrack::load: an out-of-bounds cue is discarded, not the file (A17-07)", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  const std::string srt =
      "1\n00:00:01,000 --> 00:00:03,000\nFirst line of dialogue\n\n"
      "2\n00:00:00,000 --> 30:00:00,000\nsubs by Group\n\n"
      "3\n00:00:05,000 --> 00:00:07,000\nThird line of dialogue\n";
  auto track = kirari::subs::test::srt_track(*library, srt);
  REQUIRE(track);
  CHECK(track->event_count() == 2);
}

TEST_CASE("SubtitleTrack::load: the cues of a badly converted file do not fill the log", "[track][log]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  std::string srt = "1\n00:00:01,000 --> 00:00:03,000\nFirst line of dialogue\n\n";
  for (int n = 0; n < 1'000; ++n) {
    srt += std::format("{}\n00:00:0{} --> 00:00:07,000\nUnreadable {}\n\n", (2 * n) + 2, n % 10, n);
    srt += std::format("{}\n00:00:05,000 --> 3{}:00:00,000\nToo long {}\n\n", (2 * n) + 3, n % 10, n);
  }
  const kirari::app::play::test::CapturedLog log;
  const auto track = kirari::subs::test::srt_track(*library, srt);
  REQUIRE(track);
  CHECK(track->event_count() == 1);
  // Both faults are still said, with the line of the first cue and how many there are.
  const auto says = [&](std::string_view text) {
    return std::ranges::any_of(log.lines, [&](const std::string& line) { return line.contains(text); });
  };
  CHECK(says("line 6"));
  CHECK(says("set aside"));
  CHECK(says("more times"));
  CHECK(log.lines.size() <= 20);
}

TEST_CASE("SubtitleTrack: cumulative packet ceiling, reported once (A17-14)", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::text(*library);
  REQUIRE(track);
  // 1 MB packets, all distinct: the cap falls after kMaxTrackBytes.
  const std::size_t per_packet = kirari::subs::kMaxPacketBytes;
  const std::size_t fill = kirari::subs::kMaxTrackBytes / per_packet;
  for (std::size_t i = 0; i < fill; ++i) {
    const SubtitlePacket packet{.start_us = static_cast<std::int64_t>(i) * 1'000'000,
                                .duration_us = 500'000,
                                .data = std::string(per_packet, 'a')};
    REQUIRE(track->add_packet(packet));
  }
  const int kept = track->event_count();
  CHECK(kept == static_cast<int>(fill));
  const SubtitlePacket more{.start_us = 999'000'000, .duration_us = 500'000, .data = "again"};
  const auto refused = track->add_packet(more);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  const SubtitlePacket again{.start_us = 998'000'000, .duration_us = 500'000, .data = "always"};
  CHECK(track->add_packet(again));  // already reported: discarded without a refusal
  CHECK(track->event_count() == kept);
}

TEST_CASE("SubtitleTrack: ASS duplicates seen again after a seek do not fill the track (A17-14)", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::from_header(*library, codec_private());
  REQUIRE(track);
  const SubtitlePacket big{
      .start_us = 1'000'000,
      .duration_us = 1'000'000,
      .data = "0,0,Default,,0,0,0,," + std::string(kirari::subs::kMaxPacketBytes - 64, 'a')};
  for (std::size_t i = 0; i < 2 * kirari::subs::kMaxTrackBytes / kirari::subs::kMaxPacketBytes; ++i)
    REQUIRE(track->add_packet(big));  // same ReadOrder: a single event, counted once
  CHECK(track->event_count() == 1);
}

TEST_CASE("SubtitleTrack: substitute_font replaces the font of the styles that name it", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = SubtitleTrack::from_ass(*library,
                                       "[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\n"
                                       "Format: Name, Fontname, Fontsize, ScaleX\n"
                                       "Style: Default,Trebuchet MS,22,100\n"
                                       "Style: Italic,trebuchet ms,22,100\n"
                                       "Style: Sign,Arial,18,100\n");
  REQUIRE(track);
  CHECK(track->substitute_font("Trebuchet MS", "Gandhi Sans", 1.05) == 2);
  const ass_track* raw = track->get();
  REQUIRE(raw->n_styles >= 3);
  int gandhi = 0;
  for (int i = 0; i < raw->n_styles; ++i) {
    const std::string name = raw->styles[i].FontName;
    if (name == "Gandhi Sans") {
      ++gandhi;
      CHECK(raw->styles[i].ScaleX == Catch::Approx(1.05));
    }
    CHECK(name != "Trebuchet MS");
  }
  CHECK(gandhi == 2);
  CHECK(track->substitute_font("Trebuchet MS", "Gandhi Sans", 1.05) == 0);  // nothing left to replace
}

TEST_CASE("SubtitleTrack: the previous and the next line (Ctrl+← and Ctrl+→)", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = kirari::subs::test::srt_track(*library,
                                             "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                                             "2\n00:00:04,000 --> 00:00:05,000\nTwo\n\n"
                                             "3\n00:00:08,000 --> 00:00:09,000\nThree\n");
  REQUIRE(track);
  // Between two lines, at 6.5 s: the previous one starts at 4 s, the next one at 8 s.
  CHECK(track->step_us(6'500'000, -1) == -2'500'000);
  CHECK(track->step_us(6'500'000, 1) == 1'500'000);
  // At the end: nothing on that side.
  CHECK_FALSE(track->step_us(500'000, -1));
  CHECK_FALSE(track->step_us(8'500'000, 1));
}

TEST_CASE("SubtitleTrack: the next change, start or end of a line", "[track]") {
  auto library = AssLibrary::create();
  REQUIRE(library);
  auto track = kirari::subs::test::srt_track(*library,
                                             "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                                             "2\n00:00:01,500 --> 00:00:05,000\nTwo\n");
  REQUIRE(track);
  CHECK(track->change_us(250'500) == 749'500);      // the start of "One", to the µs
  CHECK(track->change_us(1'200'000) == 300'000);    // the start of "Two", during "One"
  CHECK(track->change_us(1'700'000) == 300'000);    // the end of "One"
  CHECK(track->change_us(2'000'000) == 3'000'000);  // at the very instant: the next edge
  CHECK_FALSE(track->change_us(5'000'000));
}
