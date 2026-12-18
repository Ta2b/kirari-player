// Labels and order of the tracks the playback bar offers.
#include "app/play/session/tracks.h"

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {
namespace {

media::TrackInfo track(int index, media::TrackKind kind, std::string codec, std::string language,
                       std::string title) {
  media::TrackInfo info;
  info.index = index;
  info.kind = kind;
  info.codec = std::move(codec);
  info.language = std::move(language);
  info.title = std::move(title);
  return info;
}

TEST_CASE("Les langues du conteneur ont leur nom, en anglais par défaut", "[app][tracks]") {
  CHECK(language_name("jpn") == "Japanese");
  CHECK(language_name("fre") == "French");
  CHECK(language_name("fra") == "French");
  CHECK(language_name("en-US") == "English");
  CHECK(language_name("ES") == "Spanish");
  CHECK(language_name("und").empty());
  CHECK(language_name("").empty());
  CHECK(language_name("tlh") == "tlh");  // unknown: as is
  // All the ISO 639 forms of a language: a single table row.
  CHECK(language_name("uk") == "Ukrainian");
  CHECK(language_name("ukr") == "Ukrainian");
  CHECK(language_name("zho") == "Chinese");
  CHECK(language_name("nld") == "Dutch");
  CHECK(language_name("pt_BR") == "Portuguese");
}

TEST_CASE("Les menus des langues préférées proposent les langues marquées, dans l'ordre", "[app][tracks]") {
  const std::span<const Language> menu = menu_languages();
  REQUIRE(menu.size() == 11);
  CHECK(menu.front().code == "jpn");
  CHECK(menu[1].code == "fre");
  CHECK(menu.back().code == "ara");
  for (const Language& language : menu) {
    CHECK(language.menu);
    CHECK(language_name(language.code) == language.name);
  }
  CHECK(same_language("fra", "fre"));
  CHECK(same_language("fr-CA", "FRE"));
  CHECK(same_language("ja", "jpn"));
  CHECK_FALSE(same_language("jpn", "chi"));
}

TEST_CASE("Le libellé d'une piste dit sa langue et son titre", "[app][tracks]") {
  using media::TrackKind;
  CHECK(track_label(track(2, TrackKind::Subtitle, "ass", "fre", "CR_French")) == "CR_French");
  CHECK(track_label(track(1, TrackKind::Audio, "aac", "jpn", "")) == "Japanese");
  CHECK(track_label(track(3, TrackKind::Subtitle, "ass", "", "Signs")) == "Signs");
  CHECK(track_label(track(4, TrackKind::Subtitle, "subrip", "eng", "")) == "English (SRT)");
  CHECK(track_label(track(5, TrackKind::Audio, "flac", "", "")) == "Track 5");
  CHECK(track_label(track(6, TrackKind::Audio, "aac", "fre", "French 5.1")) == "French 5.1");  // not repeated
  auto forced = track(7, TrackKind::Subtitle, "ass", "fre", "");
  forced.forced = true;
  CHECK(track_label(forced) == "French · forced");
}

TEST_CASE("j fait le tour des sous-titres puis aucun ; a fait le tour de l'audio", "[app][tracks]") {
  TrackMenu menu{.audio = {{.index = 1, .label = "Japanese"}, {.index = 2, .label = "English"}},
                 .subtitles = {{.index = 3, .label = "French"}, {.index = 4, .label = "English"}},
                 .audio_selected = 1,
                 .subtitle_selected = 3};
  CHECK(next_subtitle(menu) == 4);
  menu.subtitle_selected = 4;
  CHECK_FALSE(next_subtitle(menu));
  menu.subtitle_selected.reset();
  CHECK(next_subtitle(menu) == 3);
  CHECK(next_audio(menu) == 2);
  menu.audio_selected = 2;
  CHECK(next_audio(menu) == 1);
  CHECK_FALSE(next_audio(TrackMenu{}));
  CHECK_FALSE(next_subtitle(TrackMenu{}));
}

TEST_CASE("Les noms de langue et les libellés suivent la langue de l'interface", "[app][tracks]") {
  using media::TrackKind;
  i18n::set_language(i18n::Language::French);
  CHECK(language_name("jpn") == "Japonais");
  CHECK(language_name("fra") == "Français");
  CHECK(track_label(track(4, TrackKind::Subtitle, "subrip", "eng", "")) == "Anglais (SRT)");
  i18n::set_language(i18n::Language::English);
  CHECK(language_name("jpn") == "Japanese");
}

// Episode 1 played with Japanese audio, "Signs" subtitles; episode 2 does not have the same numbers.
TEST_CASE("Une piste choisie à la main se retrouve dans la vidéo suivante par sa langue", "[app][tracks]") {
  using media::TrackKind;
  const std::vector<media::TrackInfo> next{
      track(1, TrackKind::Audio, "aac", "fre", "VF"),
      track(2, TrackKind::Audio, "aac", "ja", "VO"),
      track(3, TrackKind::Subtitle, "ass", "fre", "Full"),
      track(4, TrackKind::Subtitle, "ass", "fra", "Signs"),
      track(5, TrackKind::Subtitle, "ass", "eng", "Full"),
  };
  const auto audio = track_like(track(7, TrackKind::Audio, "flac", "jpn", "Japanese 2.0"));
  REQUIRE(audio);
  CHECK(matching_track(next, TrackKind::Audio, *audio, 1) == 2);  // the preset said VF (French dub)

  const auto signs = track_like(track(9, TrackKind::Subtitle, "ass", "fre", "Signs"));
  REQUIRE(signs);
  CHECK(matching_track(next, TrackKind::Subtitle, *signs, 3) == 4);  // same title first
  const TrackLike french{.language = "fre", .title = "Autre"};
  CHECK(matching_track(next, TrackKind::Subtitle, french, 4) == 4);  // the presets' choice if it fits
  CHECK(matching_track(next, TrackKind::Subtitle, french, 5) == 3);  // otherwise the first one of the
                                                                     // language
  const TrackLike german{.language = "ger", .title = ""};
  CHECK_FALSE(matching_track(next, TrackKind::Subtitle, german, 3));               // none: the presets decide
  CHECK_FALSE(matching_track(next, TrackKind::Audio, french, std::nullopt) == 3);  // never of another type

  // "und" tracks whose title alone names the language, as the automatic choice reads it.
  const std::vector<media::TrackInfo> untagged{
      track(1, TrackKind::Audio, "aac", "und", "Japonais"),
      track(2, TrackKind::Audio, "aac", "und", "Français"),
  };
  const auto french_by_title = track_like(untagged[1]);
  REQUIRE(french_by_title);
  CHECK(matching_track(untagged, TrackKind::Audio, *french_by_title, std::nullopt) == 2);

  CHECK_FALSE(track_like(track(2, TrackKind::Audio, "aac", "", "Stereo")));  // without a language: nothing to
                                                                             // find again
  CHECK_FALSE(track_like(track(2, TrackKind::Audio, "aac", "und", "")));
}

}  // namespace
}  // namespace kirari::app::play
