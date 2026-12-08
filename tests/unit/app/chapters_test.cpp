// Chapitres : chapitre courant, pas vers le suivant et le précédent, libellé du message bref.
#include "app/play/session/chapters.h"

#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

namespace {

const std::vector<ChapterMark> kChapters{
    {.start_us = 0, .title = "Avant-générique"},
    {.start_us = 90'000'000, .title = "Opening"},
    {.start_us = 180'000'000, .title = ""},
    {.start_us = 1'300'000'000, .title = "Ending"},
};

}  // namespace

TEST_CASE("chapitres : le chapitre courant est le dernier commencé", "[app][chapters]") {
  CHECK(chapter_at(kChapters, 0) == 0U);
  CHECK(chapter_at(kChapters, 89'999'999) == 0U);
  CHECK(chapter_at(kChapters, 90'000'000) == 1U);
  CHECK(chapter_at(kChapters, 2'000'000'000) == 3U);
  const std::vector<ChapterMark> late{{.start_us = 5'000'000, .title = "A"}};
  CHECK_FALSE(chapter_at(late, 1'000'000));
  CHECK_FALSE(chapter_at({}, 0));
}

TEST_CASE("chapitres : suivant, puis rien après le dernier", "[app][chapters]") {
  CHECK(chapter_step(kChapters, 10'000'000, 1) == 1U);
  CHECK(chapter_step(kChapters, 90'000'000, 1) == 2U);
  CHECK_FALSE(chapter_step(kChapters, 1'400'000'000, 1));
  const std::vector<ChapterMark> late{{.start_us = 5'000'000, .title = "A"}};
  CHECK(chapter_step(late, 0, 1) == 0U);  // avant le premier chapitre : le premier
  CHECK_FALSE(chapter_step({}, 0, 1));
}

TEST_CASE("chapitres : précédent revient au début du chapitre, puis au chapitre d'avant", "[app][chapters]") {
  // Bien entré dans le chapitre : son début.
  CHECK(chapter_step(kChapters, 120'000'000, -1) == 1U);
  // Juste après son début : le chapitre d'avant.
  CHECK(chapter_step(kChapters, 90'000'000 + kChapterRestartUs, -1) == 0U);
  CHECK(chapter_step(kChapters, 91'000'000, -1) == 0U);
  // Dans le premier : toujours son début.
  CHECK(chapter_step(kChapters, 1'000'000, -1) == 0U);
}

TEST_CASE("chapitres : libellé avec ou sans titre", "[app][chapters]") {
  CHECK(chapter_label(kChapters, 1).str() == "Chapter 2/4 · Opening");
  CHECK(chapter_label(kChapters, 2).str() == "Chapter 3/4");
}

TEST_CASE("chapitres : les génériques se reconnaissent à leur titre", "[app][chapters]") {
  for (const char* title : {"Opening", "OP", "OP2", "ED 1", "Ending", "Intro", "Générique de fin", "Credits",
                            "オープニング", "エンディング「花」", "スタッフロール", "GÉNÉRIQUE DE FIN"})
    CHECK(is_credits_chapter({.start_us = 0, .title = title}));
  for (const char* title : {"", "Avant-générique", "Partie A", "Preview", "Episode", "Cooperation", "アバン",
                            "次回予告", "Pré-générique", "Pré-OP"})
    CHECK_FALSE(is_credits_chapter({.start_us = 0, .title = title}));
}

TEST_CASE("chapitres : passer le générique mène au chapitre suivant ou à la fin", "[app][chapters]") {
  constexpr std::int64_t kDuration = 1'440'000'000;
  CHECK(credits_skip_target(kChapters, 100'000'000, kDuration) == 180'000'000);  // dans « Opening »
  CHECK(credits_skip_target(kChapters, 1'350'000'000, kDuration) == kDuration);  // « Ending » est le dernier
  CHECK_FALSE(credits_skip_target(kChapters, 10'000'000, kDuration));            // « Avant-générique »
  CHECK_FALSE(credits_skip_target({}, 10'000'000, kDuration));
}

TEST_CASE("Les chapitres aux bords mènent à la fin et au début", "[app][chapters]") {
  constexpr std::int64_t kDuration = 1'440'000'000;
  // « Suivant » au dernier chapitre : la fin de la vidéo, donc la fin d'épisode.
  CHECK(chapter_step_target(kChapters, 1'350'000'000, kDuration, 1) == kDuration);
  CHECK_FALSE(chapter_step_target(kChapters, 1'350'000'000, 0, 1));  // durée inconnue
  CHECK(chapter_step_target(kChapters, 100'000'000, kDuration, 1) == 180'000'000);
  // « Précédent » au premier chapitre : le début.
  CHECK(chapter_step_target(kChapters, 1'000'000, kDuration, -1) == 0);
  CHECK(chapter_step_target(kChapters, 30'000'000, kDuration, -1) == 0);
  CHECK_FALSE(chapter_step_target({}, 30'000'000, kDuration, -1));
}

TEST_CASE("La couleur d'un chapitre sur la barre vient de son titre", "[app][chapters]") {
  const auto kind = [](const char* title) { return chapter_kind({.start_us = 0, .title = title}); };
  for (const char* title : {"Opening", "OP", "OP2", "Intro", "オープニング", "Générique de début"})
    CHECK(kind(title) == ChapterKind::Opening);
  for (const char* title :
       {"Ending", "ED 1", "Outro", "Credits", "Générique de fin", "エンディング「花」", "スタッフロール"})
    CHECK(kind(title) == ChapterKind::Ending);
  for (const char* title : {"Preview", "Next Episode Preview", "次回予告", "Aperçu"})
    CHECK(kind(title) == ChapterKind::Preview);
  for (const char* title : {"", "Partie A", "Avant-générique", "Episode"})
    CHECK(kind(title) == ChapterKind::Other);
}

TEST_CASE("L'opening et l'ending trouvés deviennent des chapitres", "[app][chapters]") {
  const EpisodeThemes themes{.opening = ThemeRange{.start_us = 20'000'000, .end_us = 110'000'000},
                             .ending = ThemeRange{.start_us = 1'300'000'000, .end_us = 1'390'000'000}};
  const std::vector<ChapterMark> bare = with_themes({}, themes);
  REQUIRE(bare.size() == 5);
  CHECK(bare[0].start_us == 0);
  CHECK(bare[1].title == "Opening");
  CHECK(bare[1].start_us == 20'000'000);
  CHECK(bare[2].start_us == 110'000'000);
  CHECK(bare[2].title.empty());
  CHECK(bare[3].title == "Ending");
  CHECK(bare[4].start_us == 1'390'000'000);
  CHECK_FALSE(themes_missing_from(bare).any());
  CHECK(credits_skip_target(bare, 30'000'000, 1'440'000'000) == 110'000'000);

  // Des chapitres sans générique : la plage les coupe, la suite reprend le titre du chapitre où elle tombe.
  const std::vector<ChapterMark> parts{{.start_us = 0, .title = "Partie A"},
                                       {.start_us = 600'000'000, .title = "Partie B"}};
  CHECK(themes_missing_from(parts).opening);
  CHECK(themes_missing_from(parts).ending);
  const std::vector<ChapterMark> mixed = with_themes(parts, EpisodeThemes{.opening = themes.opening});
  REQUIRE(mixed.size() == 4);
  CHECK(mixed[1].title == "Opening");
  CHECK(mixed[2].title == "Partie A");
  CHECK(mixed[3].title == "Partie B");
  CHECK(with_themes(parts, EpisodeThemes{}).size() == parts.size());  // rien trouvé : rien ne change
}

TEST_CASE("Un fichier qui marque l'ending seul garde la recherche de son opening", "[app][chapters]") {
  const std::vector<ChapterMark> ending_only{{.start_us = 0, .title = "Partie A"},
                                             {.start_us = 1'300'000'000, .title = "ED"},
                                             {.start_us = 1'390'000'000, .title = "Preview"}};
  const MissingThemes missing = themes_missing_from(ending_only);
  CHECK(missing.opening);
  CHECK_FALSE(missing.ending);
  CHECK(missing.any());
  // Les chapitres du fichier priment : l'ending trouvé ne remplace pas le sien, l'opening s'ajoute.
  const EpisodeThemes found{.opening = ThemeRange{.start_us = 20'000'000, .end_us = 110'000'000},
                            .ending = ThemeRange{.start_us = 1'310'000'000, .end_us = 1'400'000'000}};
  const EpisodeThemes kept = keep_missing(found, missing);
  CHECK(kept.opening == found.opening);
  CHECK_FALSE(kept.ending);
  const std::vector<ChapterMark> both{{.start_us = 0, .title = "OP"},
                                      {.start_us = 1'300'000'000, .title = "ED"}};
  CHECK_FALSE(themes_missing_from(both).any());  // les deux marqués : rien n'est cherché
}
