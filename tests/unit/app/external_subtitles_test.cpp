#include "app/play/session/external_subtitles.h"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "media/selection.h"
#include "media/track.h"

using kirari::app::play::find_external_subtitles;
using kirari::app::play::tags_after_video;

namespace {

void touch(const std::filesystem::path& path) {
  std::ofstream(path) << "x";
}

}  // namespace

TEST_CASE("External subtitles: the video's name, followed by nothing or a dot", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  touch(dir / "Episode 01.mkv");
  touch(dir / "Episode 01.srt");
  touch(dir / "Episode 01.fr.srt");
  touch(dir / "Episode 01.ASS");
  touch(dir / "Episode 01.ja.vtt");
  touch(dir / "Episode 010.srt");  // another episode
  touch(dir / "Other.srt");
  touch(dir / "Episode 01.txt");

  const auto found = find_external_subtitles(dir / "Episode 01.mkv");
  REQUIRE(found.size() == 4);
  CHECK(found[0].path.filename() == "Episode 01.ASS");
  CHECK(found[1].path.filename() == "Episode 01.fr.srt");
  CHECK(found[1].label.find("French") != std::string::npos);
  CHECK(found[2].path.filename() == "Episode 01.ja.vtt");
  CHECK(found[3].path.filename() == "Episode 01.srt");

  CHECK(find_external_subtitles(dir / "Absent.mkv").empty());
  CHECK(find_external_subtitles(dir / "nodir" / "x.mkv").empty());
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: Subs/ folders and close names (P3.80)", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-near";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Subs" / "[G] Show - 01 [1080p]");
  touch(dir / "[G] Show - 01 [1080p].mkv");
  touch(dir / "Show_-_01.fr.ass");
  touch(dir / "Subs" / "[G] Show - 01 [1080p]" / "2_English.srt");
  touch(dir / "Subs" / "Show - 02.srt");
  const auto found = find_external_subtitles(dir / "[G] Show - 01 [1080p].mkv");
  REQUIRE(found.size() == 2);
  CHECK(found[0].path.filename() == "2_English.srt");
  CHECK(found[0].language == "eng");
  CHECK(found[1].language == "fr");
  std::filesystem::remove_all(dir);
}

// The encoding is read in them: a word of the title ("et", "ko") would name another one.
TEST_CASE("External subtitles: what the name adds to the video's", "[subtitles]") {
  const kirari::test::ScratchDir scratch("external-subs-tags");
  const std::filesystem::path dir = scratch.path();
  std::filesystem::create_directories(dir / "Subs" / "Oshi.no.Ko.S01E01");
  touch(dir / "Oshi.no.Ko.S01E01.mkv");
  touch(dir / "Oshi.no.Ko.S01E01.fr.forced.srt");
  touch(dir / "Oshi.no.Ko.S01E01.srt");
  touch(dir / "Subs" / "Oshi.no.Ko.S01E01" / "2_English.srt");
  touch(dir / "Subs" / "Oshi.no.Ko.S01E01" / "Oshi.no.Ko.S01E01.pl.srt");
  std::map<std::string, std::optional<std::string>> tags;
  for (const auto& found : find_external_subtitles(dir / "Oshi.no.Ko.S01E01.mkv"))
    tags[kirari::core::to_utf8(found.path.filename())] = found.tags;
  REQUIRE(tags.size() == 4);
  CHECK(tags["Oshi.no.Ko.S01E01.fr.forced.srt"] == ".fr.forced");
  CHECK(tags["Oshi.no.Ko.S01E01.srt"] == "");
  CHECK(tags["Oshi.no.Ko.S01E01.pl.srt"] == ".pl");
  CHECK_FALSE(tags["2_English.srt"]);
}

TEST_CASE("External subtitles: a file added by hand is read by the name of the open video too",
          "[subtitles]") {
  CHECK(tags_after_video("/subs/Show.S01E01.pl.Group.srt", "/videos/Show.S01E01.mkv") == ".pl.group");
  CHECK(tags_after_video("/subs/[G] Show - 01.pl.srt", "/videos/Show_-_01 [1080p].mkv") == ".pl");
  CHECK(tags_after_video("/subs/Show.S01E01.srt", "/videos/Show.S01E01.mkv") == "");
  CHECK_FALSE(tags_after_video("/subs/Show.S01E02.pl.srt", "/videos/Show.S01E01.mkv"));
}

TEST_CASE("External subtitles: the wanted language goes before the cut at 16 (A17-11)", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-many";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Subs" / "Episode 01");
  touch(dir / "Episode 01.mkv");
  // 30 files: "10_" to "19_" sort before "2_", the French one ("28_French") after the cut.
  for (int i = 1; i <= 30; ++i) {
    const std::string language = i == 28 ? "French" : i == 2 ? "English" : "Thai";
    touch(dir / "Subs" / "Episode 01" / (std::to_string(i) + "_" + language + ".srt"));
  }
  const auto unordered = find_external_subtitles(dir / "Episode 01.mkv");
  REQUIRE(unordered.size() == kirari::app::play::kMaxExternalSubtitles);
  CHECK(std::ranges::none_of(unordered, [](const auto& s) { return s.language == "fr"; }));

  const std::vector<std::string> wanted{"fre", "fr", "eng", "en"};
  const auto found = find_external_subtitles(dir / "Episode 01.mkv", wanted);
  REQUIRE(found.size() == kirari::app::play::kMaxExternalSubtitles);
  CHECK(found[0].path.filename() == "28_French.srt");
  CHECK(found[1].path.filename() == "2_English.srt");
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: the dialogue before the forced track of its language (E32-01)",
          "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-forced";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Subs" / "Episode 01");
  touch(dir / "Episode 01.mkv");
  touch(dir / "Episode 01.en.forced.srt");
  touch(dir / "Episode 01.en.srt");
  touch(dir / "Subs" / "Episode 01" / "3_English [Forced].srt");
  touch(dir / "Subs" / "Episode 01" / "4_English.srt");
  const auto found = find_external_subtitles(dir / "Episode 01.mkv");
  REQUIRE(found.size() == 4);
  // The first file is the one played when the container has no readable track (pipeline.cpp).
  CHECK_FALSE(found[0].forced);
  CHECK_FALSE(found[1].forced);
  CHECK(found[2].forced);
  CHECK(found[3].forced);
  CHECK(std::ranges::count_if(found, [](const auto& s) { return s.forced; }) == 2);

  // The track choice among them, as the pipeline offers them (Pipeline::choose): the complete track.
  std::vector<kirari::media::TrackInfo> candidates;
  for (std::size_t k = 0; k < found.size(); ++k)
    candidates.push_back({.index = 100 + static_cast<int>(k),
                          .kind = kirari::media::TrackKind::Subtitle,
                          .codec = "subrip",
                          .language = found[k].language,
                          .title = kirari::core::to_utf8(found[k].path.filename()),
                          .forced = found[k].forced});
  kirari::media::LanguagePriorities priorities;
  priorities.subtitles = {"eng"};
  const auto choice = kirari::media::choose_tracks(candidates, priorities);
  REQUIRE(choice.subtitle);
  CHECK_FALSE(found.at(static_cast<std::size_t>(*choice.subtitle - 100)).forced);
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: a word of the video's title says nothing of the track", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-title";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  touch(dir / "Vivy Song - 01.mkv");
  touch(dir / "Vivy Song - 01.en.srt");
  touch(dir / "Vivy Song - 01.en.signs.srt");
  const auto found = find_external_subtitles(dir / "Vivy Song - 01.mkv");
  REQUIRE(found.size() == 2);
  CHECK(found[0].path.filename() == "Vivy Song - 01.en.srt");
  // The container only has signs: the external dialogue goes first (Pipeline::choose).
  const std::vector<kirari::media::TrackInfo> candidates{{.index = 2,
                                                          .kind = kirari::media::TrackKind::Subtitle,
                                                          .codec = "ass",
                                                          .language = "eng",
                                                          .title = "Signs",
                                                          .is_default = true},
                                                         {.index = 100,
                                                          .kind = kirari::media::TrackKind::Subtitle,
                                                          .codec = "subrip",
                                                          .language = found[0].language,
                                                          .title = choice_title(found[0])}};
  kirari::media::LanguagePriorities priorities;
  priorities.subtitles = {"eng"};
  CHECK(kirari::media::choose_tracks(candidates, priorities).subtitle == 100);
  // Without the video's name, the whole name is read.
  CHECK(kirari::app::play::choice_title({.path = dir / "Subs" / "2_English.srt"}) == "2_English.srt");
  std::filesystem::remove_all(dir);
}

// The title of the video says nothing of the track; the tags around it and after it do, whether they are
// written between brackets or between dots. Those of the video's own name, which tell of the release, only
// name the language, and only when the file adds none.
TEST_CASE("External subtitles: the language and the kind of a file, by its name", "[subtitles]") {
  struct Named {
    const char* video;
    const char* file;
    const char* language;
    bool dialogue = true;
  };
  constexpr Named kNames[] = {
      // Tags in brackets, which the video's name does not have.
      {.video = "Show - 01", .file = "[G] Show - 01 [English]", .language = "eng"},
      {.video = "Show - 01", .file = "Show - 01 (English)", .language = "eng"},
      {.video = "Show - 01", .file = "Show - 01 [EN]", .language = "en"},
      {.video = "Show - 01", .file = "[VOSTFR] Show - 01", .language = "fre"},
      {.video = "[SubsPlease] Show - 01 (1080p) [ABCD1234]",
       .file = "[Team] Show - 01 [VOSTFR]",
       .language = "fre"},
      {.video = "[G] Show [05][1080p]", .file = "[G] Show [05][1080p][ITA]", .language = "ita"},
      {.video = "Show - 01", .file = "[G] Show - 01 [Subtitles]", .language = ""},
      {.video = "Show - 01", .file = "[G] Show - 01 [Signs]", .language = "", .dialogue = false},
      {.video = "Show - 01", .file = "Show - 01 [English][Forced]", .language = "eng", .dialogue = false},
      // Two letters in brackets are rather a format than a language.
      {.video = "Show - 01", .file = "[G] Show - 01 [BD SD HE-AAC]", .language = ""},
      // What follows the title goes before what is in brackets.
      {.video = "Show - 01", .file = "[French Team] Show - 01.en", .language = "en"},
      // Words of the title.
      {.video = "Vivy Song - 01", .file = "Vivy Song - 01.en", .language = "en"},
      {.video = "Vivy Song - 01", .file = "Vivy Song - 01.en.signs", .language = "en", .dialogue = false},
      {.video = "[G] Vivy Song - 01 [1080p]", .file = "[H] Vivy Song - 01 [English]", .language = "eng"},
      {.video = "[G][Vivy Song][01][1080p]", .file = "[H][Vivy Song][01]", .language = ""},
      {.video = "The French Song - 01", .file = "The French Song - 01", .language = ""},
      {.video = "Show.S01E05.He.Came.Back", .file = "Show.S01E05.He.Came.Back", .language = ""},
      // Other words after the language.
      {.video = "Show.S01E01", .file = "Show.S01E01.pl.Group", .language = "pl"},
      // The tags of the release, the same for the video.
      {.video = "[G] Show - 01 [VOSTFR]", .file = "[G] Show - 01 [VOSTFR]", .language = "fre"},
      {.video = "[G] Show - 01 [VOSTFR]", .file = "[G] Show - 01 [VOSTFR].en", .language = "en"},
      {.video = "[G] Show - 01 [VOSTFR]", .file = "[H] Show - 01 [VOSTFR][English]", .language = "eng"},
      {.video = "Film.2010.POL.BDRip.x264-GRP", .file = "Film.2010.POL.BDRip.x264-GRP", .language = "pol"},
      {.video = "Show.S01E05.VOSTFR.1080p.WEB", .file = "Show.S01E05.VOSTFR.1080p.WEB", .language = "fre"},
      {.video = "Show.S01E05.GERMAN.DL.1080p.WEB",
       .file = "Show.S01E05.GERMAN.DL.1080p.WEB",
       .language = "ger"},
  };
  for (const Named& one : kNames) {
    CAPTURE(one.video, one.file);
    const kirari::test::ScratchDir scratch("external-subs-names");
    touch(scratch.path() / (std::string(one.video) + ".mkv"));
    touch(scratch.path() / (std::string(one.file) + ".srt"));
    const auto found = find_external_subtitles(scratch.path() / (std::string(one.video) + ".mkv"));
    REQUIRE(found.size() == 1);
    CHECK(found[0].language == one.language);
    CHECK((!found[0].forced && kirari::media::is_full_dialogue({.title = choice_title(found[0])})) ==
          one.dialogue);
  }
}

// The most common case: the subtitles carry the whole name of the video, which says their language once, in
// the words of the release. Real naming habits, French, German, Italian, Spanish and Polish ones among them,
// then titles made of words that would name a language, then names that say none.
TEST_CASE("External subtitles: the language that the name of the release says", "[subtitles]") {
  struct Named {
    const char* name;  // of the video and of its .srt
    const char* language;
  };
  constexpr Named kNames[] = {
      // French releases.
      {.name = "Show S01E05 VOSTFR 1080p WEB x264 AAC -Tsundere-Raws (CR)", .language = "fre"},
      {.name = "Show.S01E05.VOSTFR.1080p.WEB.x264-GRP", .language = "fre"},
      {.name = "Show.S01E05.Le.Titre.VOSTFR.1080p.WEB.x264-GRP", .language = "fre"},
      {.name = "Show S01E05 Le Titre FRENCH 1080p WEB", .language = "fre"},
      {.name = "Show - 05 VOSTFR", .language = "fre"},
      {.name = "Show S01E12 SUBFRENCH 1080p CR WEB-DL AAC2.0 H 264-GRP", .language = "fre"},
      {.name = "Show 12 SUBFRENCH (JAP)", .language = "fre"},
      {.name = "Show_-_05_VOSTFR_720p", .language = "fre"},
      {.name = "Show 05 vostfr 720p", .language = "fre"},
      {.name = "Show 05 VO VOSTFR 720p", .language = "fre"},
      {.name = "Show 05 VOST FR 720p", .language = "fr"},
      {.name = "Show S01E05 VOSTFR-GRP", .language = "fre"},
      {.name = "one-piece-1071-vostfr", .language = "fre"},
      {.name = "[Kaerizaki-Fansub] One Piece 1071 VOSTFR FHD (1920x1080)", .language = "fre"},
      {.name = "[Fansub] Show (Other Title 2023) - 161 VOSTFR (JAP)", .language = "fre"},
      {.name = "One Piece VOSTFR 1071 1080p", .language = "fre"},
      {.name = "One.Piece.E1071.FRENCH.1080p.WEB.H264-GRP", .language = "fre"},
      {.name = "one.piece.e1071.french.1080p", .language = "fre"},
      {.name = "Dragon Ball Z FRENCH 05", .language = "fre"},
      {.name = "Naruto 05 VF", .language = "fre"},
      {.name = "Show - 05 - Le Titre 1080p French", .language = "fre"},
      {.name = "Naruto VF 05 480p", .language = "fre"},
      {.name = "Film.2010.TRUEFRENCH.1080p.BluRay.x264-GRP", .language = "fre"},
      {.name = "Film (2010) TRUEFRENCH 1080p", .language = "fre"},
      {.name = "Film.2010.MULTi.VFF.1080p.BluRay.x264-GRP", .language = "fre"},
      {.name = "Le.Petit.Prince.FRENCH.1080p.BluRay.x264-GRP", .language = "fre"},
      {.name = "FLCL FRENCH 1080p", .language = "fre"},
      // The others.
      {.name = "Film.2010.POL.BDRip.x264-GRP", .language = "pol"},
      {.name = "Film.2010.POLISH.1080p.BluRay.x264-GRP", .language = "pol"},
      {.name = "Film.2010.POLISH-GRP", .language = "pol"},
      {.name = "Show S01E05 PL 1080p", .language = "pl"},
      {.name = "[G] Show - 05 [PL]", .language = "pl"},
      {.name = "Show.S01E01.pl.Group", .language = "pl"},
      {.name = "Film.2010.LATINO.1080p", .language = "spa"},
      {.name = "Film.2010.CASTELLANO.1080p.BluRay", .language = "spa"},
      {.name = "Film.2010.SPANISH.1080p.BluRay", .language = "spa"},
      {.name = "Film 2010 Español", .language = "spa"},
      {.name = "Film 2010 ESPAÑOL 1080p", .language = "spa"},
      {.name = "Dragon Ball Super 05 Audio Latino 1080p", .language = "spa"},
      {.name = "Show 05 Sub Español", .language = "spa"},
      {.name = "Dragon Ball Super Latino 05", .language = "spa"},
      {.name = "Show 05 El Titulo Castellano 1080p", .language = "spa"},
      {.name = "Area 88 05 German DL 1080p", .language = "ger"},
      {.name = "Show.S01E05.The.Title.GERMAN.DL.1080p.WEB.H264-GRP", .language = "ger"},
      {.name = "Show.S01E05.The.Title.German.DL.1080p.WEB.h264-GRP", .language = "ger"},
      {.name = "Your.Name.2016.German.DL.1080p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Show.S01E05.The.Title.GERMAN.5.1.H.264-GRP", .language = "ger"},
      // The year after the language, as most German names have it.
      {.name = "One.Piece.E0088.Rumble.Ball.German.1999.ANiME.DL.720p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Show.S01E05.The.Title.German.2020.1080p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Tower.of.God.E01.German.2020.ANiME.DL.1080p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Film.The.Title.German.2016.ANiME.DL.1080p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Your.Name.German.2016.DL.1080p.BluRay.x264-GRP", .language = "ger"},
      // Other words of the releases behind it.
      {.name = "Naruto.Shippuden.E134.Itachis.Einladung.German.UNCUT.2007.ANiME.WS.DVDRiP.x264-GRP",
       .language = "ger"},
      {.name = "86.Eighty.Six.E01.Undertaker.German.ANiME.720P.WEBRiP.X264-GRP", .language = "ger"},
      {.name = "MARRIAGETOXIN.S01E06.GERMAN.ML.ANiME.1080p.WEB.H264-GRP", .language = "ger"},
      {.name = "100.Meters.2025.LATiN.SPANiSH.ANiME.1080p.WEB.h264-GRP", .language = "spa"},
      {.name = "Dragonball.Z.E133.C17.und.C18.German.1998.ANiME.DL.1080p.BluRay.x264-GRP", .language = "ger"},
      {.name = "Japanese.Anime.Classic.Collection.Ep01.DVDRip.XviD-GRP", .language = ""},
      {.name = "OnePiece_Ep_1071_SUB_ITA", .language = "ita"},
      {.name = "Naruto 05 Sub Ita", .language = "ita"},
      {.name = "Naruto ITA 05", .language = "ita"},
      {.name = "Naruto ITA Ep 05", .language = "ita"},
      {.name = "Mob Psycho 100 II ITA 1080p", .language = "ita"},
      {.name = "Violet_Evergarden_SUB_ITA", .language = "ita"},
      {.name = "Film.2010.iTA.1080p.WEB.x264-GRP", .language = "ita"},
      {.name = "Film.2022.ITA.JPN.1080p.BluRay.x264-GRP", .language = "ita"},
      {.name = "Naruto Shippuden Episode 5 English Subbed 720p", .language = "eng"},
      {.name = "Naruto Shippuden English Dubbed 05", .language = "eng"},
      {.name = "Dan Da Dan English Dub 05", .language = "eng"},
      {.name = "Film 2010 RUSSIAN 1080p", .language = "rus"},
      {.name = "Show 05 日本語字幕 1080p", .language = "jpn"},
      {.name = "Show 05 简体中文", .language = "chi"},
      // A title made of words that would name a language.
      {.name = "The French Dispatch 2021 1080p", .language = ""},
      {.name = "The French Song - 01", .language = ""},
      {.name = "The Japanese House - 01", .language = ""},
      {.name = "Polish My Sword S01E01", .language = ""},
      {.name = "Johnny English 2003 1080p", .language = ""},
      {.name = "Lupin III The Italian Adventure - 05 (1080p)", .language = ""},
      {.name = "Alya Sometimes Hides Her Feelings in Russian - 05 (1080p)", .language = ""},
      {.name = "Alya.Sometimes.Hides.Her.Feelings.in.Russian.S01E05.1080p.WEB", .language = ""},
      {.name = "[G] ALYA SOMETIMES HIDES HER FEELINGS IN RUSSIAN - 05 (1080p)", .language = ""},
      {.name = "Kiss Him, Not Me - 05 [1080p]", .language = ""},
      {.name = "Is It Wrong to Try to Pick Up Girls in a Dungeon - 05 (1080p)", .language = ""},
      {.name = "It.2017.1080p.BluRay", .language = ""},
      {.name = "[SubsPlease] Oshi no Ko - 05 (1080p) [ABCD1234]", .language = ""},
      {.name = "Oshi.no.Ko.S01E05.1080p.WEB", .language = ""},
      {.name = "Le.Garcon.et.le.Heron.2023.1080p", .language = ""},
      {.name = "[G] KAIJU NO 8 - 05 (1080p)", .language = ""},
      {.name = "[G] DAN DA DAN - 05 (1080p)", .language = ""},
      {.name = "[G] DAN DA DAN - 05 GERMAN 1080p", .language = "ger"},
      {.name = "Dan Da Dan Dub 05", .language = ""},
      {.name = "Black Cat Dubbed 05", .language = ""},
      // The same in the title of the episode.
      {.name = "Show.S01E05.He.Came.Back.1080p.WEB", .language = ""},
      {.name = "Show S01E05 Is It (1080p)", .language = ""},
      {.name = "Show S01E05 it came", .language = ""},
      {.name = "Show.S01E05.The.French.Connection.1080p.WEB", .language = ""},
      {.name = "Show S01E05 French Kiss 1080p", .language = ""},
      // Nothing about a language.
      {.name = "Show S01E05 MULTI 1080p WEB x264 -Tsundere-Raws (CR)", .language = ""},
      {.name = "86 - Eighty Six - 05 (1080p)", .language = ""},
      {.name = "Show - 05 -&fr", .language = "fre"},  // stray signs around a language
      {.name = "Vivy Song - 01", .language = ""},
      {.name = "A Sign of Affection - 05 (1080p)", .language = ""},
      {.name = "[G] Mob Psycho 100 II - 05 [BD 1080p HE-AAC]", .language = ""},
  };
  for (const Named& one : kNames) {
    CAPTURE(one.name);
    const kirari::test::ScratchDir scratch("external-subs-release");
    const std::filesystem::path stem = kirari::core::path_from_utf8(one.name);
    touch(scratch.path() / (stem.native() + kirari::core::path_from_utf8(".mkv").native()));
    touch(scratch.path() / (stem.native() + kirari::core::path_from_utf8(".srt").native()));
    const auto found = find_external_subtitles(
        scratch.path() / (stem.native() + kirari::core::path_from_utf8(".mkv").native()));
    REQUIRE(found.size() == 1);
    CHECK(found[0].language == one.language);
  }
}

TEST_CASE("External subtitles: a recap episode or another part is not the video's (E32-03)", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-recap";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  touch(dir / "Show - 01.mkv");
  touch(dir / "Show - 01.srt");
  touch(dir / "Show - 01.5.srt");
  touch(dir / "Show - 01.5.en.srt");
  touch(dir / "Show - 01.v2.srt");
  touch(dir / "Show - 01.part2.srt");
  touch(dir / "Show - 01.en.srt");
  touch(dir / "Movie.mkv");
  touch(dir / "Movie.2.srt");  // a second track of a video whose name ends in a letter: its own
  const auto found = find_external_subtitles(dir / "Show - 01.mkv");
  REQUIRE(found.size() == 2);
  CHECK(found[0].path.filename() == "Show - 01.en.srt");
  CHECK(found[1].path.filename() == "Show - 01.srt");
  const auto movie = find_external_subtitles(dir / "Movie.mkv");
  REQUIRE(movie.size() == 1);
  CHECK(movie[0].path.filename() == "Movie.2.srt");
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: a bracketed episode number keeps its own file (F32-01)", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-numbers";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (int i = 1; i <= 24; ++i) {
    const std::string number = (i < 10 ? "0" : "") + std::to_string(i);
    touch(dir / ("[G] Show [" + number + "].mkv"));
    touch(dir / ("[G] Show [" + number + "].ass"));
    touch(dir / ("Other (" + number + ").mkv"));
    touch(dir / ("Other (" + number + ").srt"));
    touch(dir / ("Title [" + number + "][1080p][x265].mkv"));
    touch(dir / ("Title [" + number + "].en.ass"));
  }
  for (const int episode : {5, 17}) {
    const std::string number = (episode < 10 ? "0" : "") + std::to_string(episode);
    const auto show = find_external_subtitles(dir / ("[G] Show [" + number + "].mkv"));
    REQUIRE(show.size() == 1);
    CHECK(show[0].path.filename() == "[G] Show [" + number + "].ass");
    const auto other = find_external_subtitles(dir / ("Other (" + number + ").mkv"));
    REQUIRE(other.size() == 1);
    CHECK(other[0].path.filename() == "Other (" + number + ").srt");
    // No exact name: the loose form, which keeps the number.
    const auto title = find_external_subtitles(dir / ("Title [" + number + "][1080p][x265].mkv"));
    REQUIRE(title.size() == 1);
    CHECK(title[0].path.filename() == "Title [" + number + "].en.ass");
    CHECK(title[0].language == "en");
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: a loose name only without an exact one (F32-01)", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-exact-first";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  touch(dir / "[G] Show - 01 [1080p].mkv");
  touch(dir / "[G] Show - 01 [1080p].ass");
  touch(dir / "[H] Show - 01 [720p].ass");  // another release's timing
  const auto found = find_external_subtitles(dir / "[G] Show - 01 [1080p].mkv");
  REQUIRE(found.size() == 1);
  CHECK(found[0].path.filename() == "[G] Show - 01 [1080p].ass");
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: the language is not read in the title of the video", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-title";
  std::filesystem::remove_all(dir);
  const std::filesystem::path subs = dir / "Subs" / "It Came From Tokyo";
  std::filesystem::create_directories(subs);
  touch(dir / "It Came From Tokyo.mkv");
  touch(subs / "It Came From Tokyo.eng.ass");
  touch(subs / "It Came From Tokyo.fre.ass");
  touch(subs / "3_German.srt");
  const std::vector<std::string> wanted{"fre"};
  const auto found = find_external_subtitles(dir / "It Came From Tokyo.mkv", wanted);
  REQUIRE(found.size() == 3);
  CHECK(found[0].path.filename() == "It Came From Tokyo.fre.ass");
  CHECK(found[0].language == "fre");
  CHECK(found[1].language == "ger");
  CHECK(found[2].language == "eng");
  std::filesystem::remove_all(dir);
}

TEST_CASE("External subtitles: the marks of the releases name a language", "[subtitles]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-external-subs-marks";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  touch(dir / "Show - 01.mkv");
  for (const char* mark : {"chs", "cht", "jp", "vf", "vostfr"})
    touch(dir / (std::string("Show - 01.") + mark + ".ass"));
  const auto found = find_external_subtitles(dir / "Show - 01.mkv");
  REQUIRE(found.size() == 5);  // in the order of the names
  CHECK(found[0].language == "chi");
  CHECK(found[1].language == "chi");
  CHECK(found[2].language == "jpn");
  CHECK(found[3].language == "fre");
  CHECK(found[4].language == "fre");
  std::filesystem::remove_all(dir);
}
