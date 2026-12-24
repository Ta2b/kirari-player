// The language read in the title of an untagged track, and its effect on track choice.
#include "media/track_language.h"

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "media/selection.h"

using kirari::media::choose_tracks;
using kirari::media::language_from_title;
using kirari::media::LanguagePriorities;
using kirari::media::track_language;
using kirari::media::TrackInfo;
using kirari::media::TrackKind;

namespace {

TrackInfo track(int index, TrackKind kind, const char* language, const char* title) {
  return TrackInfo{.index = index, .kind = kind, .language = language, .title = title};
}

}  // namespace

TEST_CASE("title: acronyms and language names", "[media][language]") {
  CHECK(language_from_title("VOSTFR") == "fre");
  CHECK(language_from_title("SUBFRENCH") == "fre");
  CHECK(language_from_title("[VF] 5.1") == "fre");
  CHECK(language_from_title("Français") == "fre");
  CHECK(language_from_title("FRANÇAIS") == "fre");
  CHECK(language_from_title("Japanese 2.0") == "jpn");
  CHECK(language_from_title("JP") == "jpn");
  CHECK(language_from_title("日本語") == "jpn");
  CHECK(language_from_title("日本語字幕") == "jpn");
  CHECK(language_from_title("English Signs & Songs") == "eng");
  CHECK(language_from_title("Español (Latino)") == "spa");
  CHECK(language_from_title("Русский") == "rus");
  CHECK(language_from_title("简体中文") == "chi");
}

TEST_CASE("title: the first named language, not the ambiguous words", "[media][language]") {
  CHECK(language_from_title("Japanese [English subs]") == "jpn");
  CHECK(language_from_title("Sous-titres en français") == "fre");  // "en" does not count
  CHECK(language_from_title("Commentaires") == "");
  CHECK(language_from_title("Signs").empty());
  CHECK(language_from_title("").empty());
  CHECK(language_from_title("Frenchie").empty());  // whole word only
}

TEST_CASE("track: the tag first, the title without it", "[media][language]") {
  CHECK(track_language(track(0, TrackKind::Audio, "jpn", "VF")) == "jpn");
  CHECK(track_language(track(0, TrackKind::Audio, "", "VF")) == "fre");
  CHECK(track_language(track(0, TrackKind::Audio, "und", "Japanese")) == "jpn");
  CHECK(track_language(track(0, TrackKind::Audio, "UND", "Japanese")) == "jpn");
  CHECK(track_language(track(0, TrackKind::Audio, "mul", "English")) == "eng");
  CHECK(track_language(track(0, TrackKind::Audio, "", "Stereo")).empty());
}

TEST_CASE("choice: tracks without a tag follow their title", "[media][language]") {
  const std::vector<TrackInfo> tracks{track(0, TrackKind::Video, "", ""),
                                      track(1, TrackKind::Audio, "", "VF"),
                                      track(2, TrackKind::Audio, "", "VO Japonais"),
                                      track(3, TrackKind::Subtitle, "", "Panneaux"),
                                      track(4, TrackKind::Subtitle, "", "VOSTFR"),
                                      track(5, TrackKind::Subtitle, "und", "English")};
  const LanguagePriorities fr{.audio = {"jpn"}, .subtitles = {"fre", "eng"}};
  const auto choice = choose_tracks(tracks, fr);
  CHECK(choice.audio == 2);
  CHECK(choice.subtitle == 4);
  const LanguagePriorities en{.audio = {"fre"}, .subtitles = {"eng"}};
  const auto english = choose_tracks(tracks, en);
  CHECK(english.audio == 1);
  CHECK(english.subtitle == 5);
}

// On an audio track, "VOSTFR" and "VOSTA" mean the original version, not French or English; on a subtitle
// track, they keep their meaning.
TEST_CASE("language: \"VOSTFR\" on an audio track does not make it French", "[media][language]") {
  CHECK(track_language(track(0, TrackKind::Audio, "", "VOSTFR")).empty());
  CHECK(track_language(track(0, TrackKind::Audio, "", "SUBFRENCH")).empty());
  CHECK(track_language(track(0, TrackKind::Audio, "", "VOSTA")).empty());
  CHECK(track_language(track(0, TrackKind::Audio, "", "VOSTFR Japonais")) == "jpn");
  CHECK(track_language(track(0, TrackKind::Subtitle, "", "VOSTFR")) == "fre");
  CHECK(track_language(track(0, TrackKind::Subtitle, "", "VOSTA")) == "eng");
}

TEST_CASE("choice: the requested VF wins over a \"VOSTFR\" audio track placed before it",
          "[media][language]") {
  const std::vector<TrackInfo> tracks{track(0, TrackKind::Video, "", ""),
                                      track(1, TrackKind::Audio, "", "VOSTFR"),
                                      track(2, TrackKind::Audio, "", "VF")};
  CHECK(choose_tracks(tracks, LanguagePriorities{.audio = {"fre"}}).audio == 2);
}
