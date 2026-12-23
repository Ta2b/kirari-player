// AniSkip without a network: the title and the episode read from file names, the questions asked to AniList
// and AniSkip, and the reading of their answers (real answers, Frieren episode 1).
#include "app/play/session/aniskip.h"

#include <chrono>
#include <cmath>
#include <format>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/anilist.h"
#include "app/play/session/animethemes.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/series_lookup.h"
#include "app/play/system/json_scan.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Episode name: group, quality and checksum discarded", "[app][aniskip]") {
  // The whole title, never a word taken from it ("Chainsaw Man", not "Man").
  CHECK(episode_name("[SubsPlease] Chainsaw Man - 03 (1080p) [ABCD1234]") ==
        EpisodeName{"Chainsaw Man", 0, 3});
  CHECK(episode_name("[SubsPlease] Sousou no Frieren - 01 (1080p) [ABCD1234]") ==
        EpisodeName{"Sousou no Frieren", 0, 1});
  CHECK(episode_name("[Erai-raws] Kusuriya no Hitorigoto - 12v2 [1080p][Multiple Subtitle]") ==
        EpisodeName{"Kusuriya no Hitorigoto", 0, 12});
  CHECK(episode_name("Mushoku.Tensei.S02E05.1080p.WEB.x264") == EpisodeName{"Mushoku Tensei", 2, 5});
  CHECK(episode_name("Bocchi_the_Rock_EP03") == EpisodeName{"Bocchi the Rock", 0, 3});
  CHECK(episode_name("Bocchi the Rock Episode 4") == EpisodeName{"Bocchi the Rock", 0, 4});
  CHECK(episode_name("[Group] Spy x Family S2 - 07 [1080p]") == EpisodeName{"Spy x Family", 2, 7});
  CHECK(episode_name("Cowboy Bebop (1998) 05") ==
        EpisodeName{.title = "Cowboy Bebop", .episode = 5, .year = 1998});
}

TEST_CASE("Episode name: a channel layout, a codec or a year is not the episode", "[app][aniskip]") {
  CHECK_FALSE(episode_name("Title.1080p.WEB-DL.DDP5.1.H.264-GRP").has_value());
  CHECK(episode_name("Re:Zero - 2016 Special - 03") == EpisodeName{"Re:Zero - 2016 Special", 0, 3});
  CHECK(episode_name("Show - 12.5 [1080p]") == EpisodeName{"Show", 0, 12});
  // En and em dashes separate like "-" (E25-02).
  CHECK(episode_name("[Erai-raws] Sousou no Frieren \xE2\x80\x93 05 [1080p]") ==
        EpisodeName{"Sousou no Frieren", 0, 5});
  CHECK(episode_name("Title \xE2\x80\x94 05 \xE2\x80\x94 Name 2") == EpisodeName{"Title", 0, 5});
  // A name that is only a year is a film's, not episode 2012 (E25-03).
  CHECK_FALSE(episode_name("2012").has_value());
  CHECK_FALSE(episode_name("1917", "Films").has_value());
  CHECK(episode_name("05", "Frieren") == EpisodeName{"Frieren", 0, 5});
}

TEST_CASE("Episode name: the folder gives the title of a name that only has the number", "[app][aniskip]") {
  CHECK(episode_name("05", "[Group] Frieren (BD 1080p)") == EpisodeName{"Frieren", 0, 5});
  CHECK(episode_name("Episode 05", "Frieren") == EpisodeName{"Frieren", 0, 5});
  CHECK_FALSE(episode_name("05"));
  CHECK_FALSE(episode_name("Frieren Movie"));
}

TEST_CASE("AniList search: the season beyond the first, the escaped title", "[app][aniskip]") {
  CHECK(series_search({"Mushoku Tensei", 2, 5}) == "Mushoku Tensei Season 2");
  CHECK(series_search({"Frieren", 1, 5}) == "Frieren");
  const std::string body = anilist_candidates_request(R"(Say "hi" \ now)");
  CHECK(body.find(R"("s":"Say \"hi\" \\ now")") != std::string::npos);
  CHECK(body.find("title{userPreferred ") != std::string::npos);
  CHECK(
      anilist_series(R"({"data":{"Media":{"idMal":52991,"title":{"userPreferred":"Sousou no Frieren"}}}})") ==
      AniListSeries{.title = "Sousou no Frieren", .mal_id = 52991});
  // A title without a MyAnimeList id stays a title (Discord shows it); escapes read.
  CHECK(anilist_series(
            R"({"data":{"Media":{"idMal":null,"title":{"userPreferred":"Kaguya-sama \u2014 \"Love\""}}}})") ==
        AniListSeries{.title = "Kaguya-sama \u2014 \"Love\"", .mal_id = std::nullopt});
  CHECK_FALSE(anilist_series(R"({"errors":[{"message":"Not Found."}],"data":{"Media":null}})"));
}

TEST_CASE("Series on AniList: the waits after a failure, 30 s, 1, 2 then 5 min", "[app][aniskip]") {
  CHECK(series_retry_delay(1) == std::chrono::seconds(30));
  CHECK(series_retry_delay(2) == std::chrono::seconds(60));
  CHECK(series_retry_delay(3) == std::chrono::seconds(120));
  CHECK(series_retry_delay(4) == std::chrono::seconds(240));
  CHECK(series_retry_delay(5) == std::chrono::seconds(300));
  CHECK(series_retry_delay(40) == std::chrono::seconds(300));
}

TEST_CASE("AniSkip answer: only the ranges of this version of the episode", "[app][aniskip]") {
  // Real answer without a requested duration: three versions of the episode.
  constexpr std::string_view kAnswer =
      R"({"found":true,"results":[{"interval":{"startTime":3.221,"endTime":93.221},"skipType":"op",)"
      R"("skipId":"c2ca","episodeLength":1559.949},{"interval":{"startTime":1417.135,"endTime":1507.135},)"
      R"("skipType":"ed","skipId":"9296","episodeLength":1510.102},{"interval":{"startTime":58.713,)"
      R"("endTime":148.713},"skipType":"mixed-op","skipId":"6d85","episodeLength":1470}],"statusCode":200})";
  const EpisodeThemes for_1510 = aniskip_themes(kAnswer, 1511.0);
  CHECK_FALSE(for_1510.opening);
  REQUIRE(for_1510.ending);
  CHECK(for_1510.ending->start_us == 1'417'135'000);
  CHECK(for_1510.ending->end_us == 1'507'135'000);

  const EpisodeThemes for_1470 = aniskip_themes(kAnswer, 1470.0);
  REQUIRE(for_1470.opening);
  CHECK(for_1470.opening->start_us == 58'713'000);
  CHECK_FALSE(for_1470.ending);

  CHECK(aniskip_themes(R"({"found":false,"results":[],"statusCode":404})", 1400.0) == EpisodeThemes{});
  CHECK(
      aniskip_url(52991, 1, 1510.1) ==
      "https://api.aniskip.com/v2/skip-times/52991/1?types[]=op&types[]=ed&types[]=mixed-op&types[]=mixed-ed"
      "&episodeLength=1510.100");
}

TEST_CASE("AniSkip answer: \"op\" wins over \"mixed-op\"", "[app][aniskip]") {
  constexpr std::string_view kAnswer =
      R"({"results":[{"interval":{"startTime":10,"endTime":100},"skipType":"mixed-op","episodeLength":1400},)"
      R"({"interval":{"startTime":0,"endTime":90},"skipType":"op","episodeLength":1400}]})";
  const EpisodeThemes themes = aniskip_themes(kAnswer, 1400.0);
  REQUIRE(themes.opening);
  CHECK(themes.opening->start_us == 0);
  CHECK(themes.opening->end_us == 90'000'000);
}

TEST_CASE("File name: a movie without a number, counted as episode 1", "[app][aniskip]") {
  const auto film = episode_name("Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p.DS4K.DUAL.AV1-Sokudo");
  REQUIRE(film);
  CHECK(film->title == "Chainsaw Man The Movie Reze Arc");
  CHECK(film->episode == 1);
  CHECK(film->film);
  CHECK_FALSE(episode_name("Ski holidays"));  // neither number nor year: nothing
  const auto episode = episode_name("[Erai-raws] Komi-san wa Komyushou Desu - 01 [1080p]");
  REQUIRE(episode);
  CHECK_FALSE(episode->film);
}

TEST_CASE("JSON: key followed by blanks, escaped string, enclosing object", "[app][aniskip]") {
  CHECK(json_number(R"({"a" : 0})", "a") == 0.0);
  CHECK_FALSE(json_number(R"({"a":null})", "a"));
  CHECK(json_string(R"({"t":"a\"b"})", "t") == R"(a\"b)");
  CHECK_FALSE(json_string(R"({"t":3})", "t"));
  const std::string_view json = R"({"x":[{"k":"}","v":1},{"v":2}]})";
  CHECK(json_enclosing_object(json, json.find("\"v\":2")) == R"({"v":2})");
  // A brace inside an earlier string of the same object is not the end of an object.
  CHECK(json_enclosing_object(json, json.find("\"v\":1")) == R"({"k":"}","v":1})");
  const std::string_view title = R"({"m":[{"title":"A } B","idMal":7},{"idMal":8}]})";
  CHECK(json_enclosing_object(title, title.find("\"idMal\":7")) == R"({"title":"A } B","idMal":7})");
  CHECK(json_enclosing_object(json, 0).empty());
  CHECK(json_quoted("a\nb") == R"("a\u000ab")");
}

TEST_CASE("JSON: a string value equal to the key's name is not the key (F56-01)", "[app][aniskip]") {
  CHECK(json_number(R"({"note":"id","id":5})", "id") == 5.0);
  CHECK(json_text(R"({"type":"name","name":"Bob"})", "name") == "Bob");
  CHECK(json_string(R"({"a":"x\"b\":1","b":"y"})", "b") == "y");
  CHECK_FALSE(json_number(R"({"note":"id"})", "id"));
}

// --- AnimeThemes ---

TEST_CASE("AnimeThemes: opening and ending audio, episodes covered", "[app][aniskip]") {
  // The GraphQL API's answer to animethemes_query(48926) (Komi-san), as captured, escaped links included,
  // plus a video whose link is not an audio.
  constexpr std::string_view kAnswer =
      R"({"data":{"findAnimeByExternalSite":[{"animethemes":[{"type":"OP","animethemeentries":[{"episodes":)"
      R"("1-12","videos":{"nodes":[{"audio":{"link":"https:\/\/a.animethemes.moe\/KomiSanWaKomyushouDesu-OP1.ogg"}},)"
      R"({"link":"https:\/\/v.animethemes.moe\/KomiSanWaKomyushouDesu-OP1.webm"}]}}]},{"type":"ED",)"
      R"("animethemeentries":[{"episodes":"1","videos":{"nodes":[{"audio":{"link":)"
      R"("https:\/\/a.animethemes.moe\/KomiSanWaKomyushouDesu-ED1.ogg"}}]}}]},{"type":"ED",)"
      R"("animethemeentries":[{"episodes":"2-11","videos":{"nodes":[{"audio":{"link":)"
      R"("https:\/\/a.animethemes.moe\/KomiSanWaKomyushouDesu-ED2.ogg"}}]}}]}]}]}})";
  CHECK(
      animethemes_query(48926) ==
      R"({"query":"{ findAnimeByExternalSite(site: MAL, id: [48926]) { animethemes { type animethemeentries { )"
      R"(episodes videos { nodes { audio { link } } } } } } }"})");
  const std::vector<ThemeAudio> themes = animethemes_audio(kAnswer);
  REQUIRE(themes.size() == 3);
  CHECK(themes[0] == ThemeAudio{true, "1-12", "https://a.animethemes.moe/KomiSanWaKomyushouDesu-OP1.ogg"});
  REQUIRE(themes_for(themes, false, 1).size() == 1);
  CHECK(themes_for(themes, false, 1)[0].link.ends_with("ED1.ogg"));
  REQUIRE(themes_for(themes, false, 5).size() == 1);
  CHECK(themes_for(themes, false, 5)[0].link.ends_with("ED2.ogg"));
  CHECK(themes_for(themes, false, 12).empty());
  CHECK(covers_episode("", 4));
  CHECK(covers_episode("1, 3-5", 4));
  CHECK_FALSE(covers_episode("1, 3-5", 2));
  CHECK_FALSE(covers_episode("abc", 2));
}

// Frieren 1: the ending of the series, then the one of this episode alone.
TEST_CASE("AnimeThemes: every theme that covers the episode is a candidate", "[app][aniskip]") {
  const std::vector<ThemeAudio> themes{
      {false, "1-14, 16", "ED1"}, {true, "1-16", "OP1"}, {false, "", "ED1"}, {false, "1", "ED2"},
      {false, "2-", "ED3"},       {false, "1-2", "ED4"}, {false, "1", "ED5"}};
  CHECK(themes_for(themes, false, 1) ==
        std::vector<ThemeAudio>{{false, "1-14, 16", "ED1"}, {false, "1", "ED2"}, {false, "1-2", "ED4"}});
  CHECK(themes_for(themes, true, 1) == std::vector<ThemeAudio>{{true, "1-16", "OP1"}});
}

TEST_CASE("AnimeThemes: a theme without an answer does not lose the others", "[app][aniskip]") {
  const std::vector<ThemeAudio> themes{
      {true, "", "OP1"}, {false, "", "ED1"}, {false, "", "ED2"}, {false, "", "ED3"}};
  const ThemeRange opening{.start_us = 10'000'000, .end_us = 100'000'000};
  const ThemeRange ending{.start_us = 1'300'000'000, .end_us = 1'390'000'000};
  std::string down;     // the audio the server fails on
  std::string playing;  // the ending of this episode
  std::vector<std::string> asked;
  const auto listen = [&](const ThemeAudio& theme) -> std::expected<std::optional<ThemeRange>, Refusal> {
    asked.push_back(theme.link);
    if (theme.link == down) return refuse(RefusalCode::DecodeFailed, "HTTP 500");
    if (theme.link == "OP1") return opening;
    return theme.link == playing ? std::optional(ending) : std::nullopt;
  };
  playing = "ED2";
  HeardThemes heard = hear_themes(themes, 4, {}, listen);
  CHECK(asked == std::vector<std::string>{"OP1", "ED1", "ED2"});
  CHECK(heard.themes == EpisodeThemes{.opening = opening, .ending = ending});
  CHECK_FALSE(heard.refused);
  // The opening is shown, and the ending alone is asked for again.
  down = "ED2";
  heard = hear_themes(themes, 4, {}, listen);
  CHECK(heard.themes == EpisodeThemes{.opening = opening});
  CHECK(heard.refused);
  CHECK_FALSE(heard.left.opening);
  CHECK(heard.left.ending);
  asked.clear();
  down.clear();
  heard = hear_themes(themes, 4, heard.left, listen);
  CHECK(asked == std::vector<std::string>{"ED1", "ED2"});
  CHECK(heard.themes == EpisodeThemes{.ending = ending});
  CHECK_FALSE(heard.left.any());
  // Found all the same: what was refused was not it.
  down = "ED1";
  heard = hear_themes(themes, 4, {}, listen);
  CHECK(heard.themes == EpisodeThemes{.opening = opening, .ending = ending});
  CHECK_FALSE(heard.refused);
  down = "OP1";
  heard = hear_themes(themes, 4, {}, listen);
  CHECK(heard.themes == EpisodeThemes{.ending = ending});
  CHECK(heard.left.opening);
  CHECK_FALSE(heard.left.ending);
}

TEST_CASE("AnimeThemes: an insert song is not an ending", "[app][aniskip]") {
  constexpr std::string_view kAnswer =
      R"({"animethemes":[{"type":"ED","animethemeentries":[{"episodes":"1-12","videos":{"nodes":[{"audio":)"
      R"({"link":"https:\/\/a.animethemes.moe\/X-ED1.ogg"}}]}}]},{"type":"IN","animethemeentries":[)"
      R"({"episodes":"","videos":{"nodes":[{"audio":{"link":"https:\/\/a.animethemes.moe\/X-IN1.ogg"}}]}}]}]})";
  const std::vector<ThemeAudio> themes = animethemes_audio(kAnswer);
  REQUIRE(themes.size() == 1);
  CHECK(themes[0].link.ends_with("ED1.ogg"));
  CHECK(themes_for(themes, false, 13).empty());
}

TEST_CASE("AnimeThemes: a value that reads \"type\" does not end the theme (F56-01)", "[app][aniskip]") {
  constexpr std::string_view kAnswer =
      R"({"animethemes":[{"type":"OP","animethemeentries":[{"episodes":"type","videos":{"nodes":[{"audio":)"
      R"({"link":"https:\/\/a.animethemes.moe\/X-OP1.ogg"}}]}}]}]})";
  const std::vector<ThemeAudio> themes = animethemes_audio(kAnswer);
  REQUIRE(themes.size() == 1);
  CHECK(themes[0].opening);
  CHECK(themes[0].link.ends_with("OP1.ogg"));
}

TEST_CASE("AnimeThemes: a 1 MiB answer is read in one pass (E56-01)", "[app][aniskip]") {
  // Keys without a link, then many distinct links: each was searched again to the end of the answer.
  std::string types;
  while (types.size() < (std::size_t{1} << 20)) types += R"("type",)";
  std::string links = R"({"type":"OP","episodes":"",)";
  for (int i = 0; links.size() < (std::size_t{1} << 20); ++i)
    links += std::format(R"("link":"https://a.animethemes.moe/X-{}.ogg",)", i);
  const auto start = std::chrono::steady_clock::now();
  CHECK(animethemes_audio(types).empty());
  CHECK(animethemes_audio(links).size() > 10000);
  // Minutes before; a few milliseconds now, a wide margin for a Debug build on a loaded machine.
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
}

TEST_CASE("AnimeThemes: an oversized episode list is set aside with its links", "[app][aniskip]") {
  // Copied for each link that follows it, a list of 100 KB and a few thousand links took gigabytes.
  std::string answer = R"({"type":"OP","episodes":")" + std::string(4'000, '1') + "\",";
  for (int i = 0; i < 50; ++i) answer += std::format(R"("link":"https://a.animethemes.moe/X-{}.ogg",)", i);
  answer += R"("episodes":"1-12","link":"https://a.animethemes.moe/X-OP2.ogg"})";
  const std::vector<ThemeAudio> themes = animethemes_audio(answer);
  REQUIRE(themes.size() == 1);
  CHECK(themes[0] == ThemeAudio{true, "1-12", "https://a.animethemes.moe/X-OP2.ogg"});
}

TEST_CASE("AnimeThemes: a link that is not printable ASCII is set aside", "[app][aniskip]") {
  // U+FF02, which Windows' best-fit mapping turns into '"' on curl's command line.
  const std::string answer =
      R"({"animethemes":[{"type":"OP","animethemeentries":[{"episodes":"","videos":{"nodes":[{"audio":)"
      R"({"link":"https://a.animethemes.moe/X)"
      "\xEF\xBC\x82"
      R"( -o y.ogg"}},{"audio":{"link":"https://a.animethemes.moe/X-OP1.ogg"}}]}}]}]})";
  const std::vector<ThemeAudio> themes = animethemes_audio(answer);
  REQUIRE(themes.size() == 1);
  CHECK(themes[0].link == "https://a.animethemes.moe/X-OP1.ogg");
}

TEST_CASE("AniSkip answer: a length or a range no episode has is refused", "[app][aniskip]") {
  CHECK_FALSE(json_number(R"({"a":nan})", "a"));
  CHECK_FALSE(json_number(R"({"a":inf})", "a"));
  CHECK_FALSE(json_number(R"({"a":-inf})", "a"));
  // A vandalised entry: the whole episode as an opening, with a length that passes every comparison.
  CHECK_FALSE(
      aniskip_themes(
          R"({"results":[{"interval":{"startTime":0,"endTime":1439},"skipType":"op","episodeLength":nan}]})",
          1440.0)
          .opening);
  CHECK_FALSE(
      aniskip_themes(
          R"({"results":[{"interval":{"startTime":0,"endTime":1439},"skipType":"op","episodeLength":1440}]})",
          1440.0)
          .opening);
  CHECK_FALSE(
      aniskip_themes(
          R"({"results":[{"interval":{"startTime":10,"endTime":12},"skipType":"op","episodeLength":1440}]})",
          1440.0)
          .opening);
}

TEST_CASE("AniList: a title from the network is cleaned like a tag", "[app][aniskip]") {
  const auto series = anilist_series(R"({"data":{"Media":{"title":{"userPreferred":"A\u202Eb\u0000c"}}}})");
  REQUIRE(series);
  CHECK(series->title == "Ab c");
  CHECK_FALSE(anilist_series(R"({"data":{"Media":{"title":{"userPreferred":"\u202E"}}}})"));
}

// Random notes, like music (the same generator as common_passage_test.cpp).
std::vector<float> notes(double seconds, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> pitch(200.0, 1800.0);
  const auto count = static_cast<std::size_t>(seconds * audio::kFingerprintRate);
  std::vector<float> out(count);
  double f1 = 0.0;
  double f2 = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    if (i % (audio::kFingerprintRate / 4) == 0) {
      f1 = pitch(random);
      f2 = pitch(random);
    }
    const double t = static_cast<double>(i) / audio::kFingerprintRate;
    out[i] = static_cast<float>(0.3 * std::sin(6.2831853 * f1 * t) + 0.2 * std::sin(6.2831853 * f2 * t));
  }
  return out;
}

TEST_CASE("AnimeThemes: the credits music found in the episode", "[app][aniskip]") {
  const std::vector<float> theme = notes(90.0, 7);
  std::vector<float> head = notes(40.0, 1);
  for (const float s : theme) head.push_back(0.7F * s);  // a gain other than AnimeThemes' version
  const std::vector<float> after = notes(60.0, 2);
  head.insert(head.end(), after.begin(), after.end());
  const EpisodeAudio episode{.head = audio::fingerprint(head),
                             .tail = audio::fingerprint(notes(120.0, 3)),
                             .tail_from_us = 1'200'000'000,
                             .duration_us = 1'320'000'000};
  const audio::Fingerprint print = audio::fingerprint(theme);

  const EpisodeThemes opening = find_theme(episode, print, true);
  REQUIRE(opening.opening);
  CHECK(std::abs(opening.opening->start_us - 40'000'000) < 1'000'000);
  CHECK(std::abs(opening.opening->end_us - 130'000'000) < 1'000'000);
  CHECK(find_theme(episode, print, false) == EpisodeThemes{});
}

}  // namespace
}  // namespace kirari::app::play
