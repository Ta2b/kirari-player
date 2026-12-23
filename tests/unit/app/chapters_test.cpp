// Chapters: current chapter, step to the next and the previous, label of the short message.
#include "app/play/session/chapters.h"

#include <ctime>
#include <string>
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

TEST_CASE("chapters: the current chapter is the last one started", "[app][chapters]") {
  CHECK(chapter_at(kChapters, 0) == 0U);
  CHECK(chapter_at(kChapters, 89'999'999) == 0U);
  CHECK(chapter_at(kChapters, 90'000'000) == 1U);
  CHECK(chapter_at(kChapters, 2'000'000'000) == 3U);
  const std::vector<ChapterMark> late{{.start_us = 5'000'000, .title = "A"}};
  CHECK_FALSE(chapter_at(late, 1'000'000));
  CHECK_FALSE(chapter_at({}, 0));
}

TEST_CASE("chapters: next, then nothing after the last", "[app][chapters]") {
  CHECK(chapter_step(kChapters, 10'000'000, 1) == 1U);
  CHECK(chapter_step(kChapters, 90'000'000, 1) == 2U);
  CHECK_FALSE(chapter_step(kChapters, 1'400'000'000, 1));
  const std::vector<ChapterMark> late{{.start_us = 5'000'000, .title = "A"}};
  CHECK(chapter_step(late, 0, 1) == 0U);  // before the first chapter: the first
  CHECK_FALSE(chapter_step({}, 0, 1));
}

TEST_CASE("chapters: previous goes back to the start of the chapter, then to the chapter before",
          "[app][chapters]") {
  // Well into the chapter: its start.
  CHECK(chapter_step(kChapters, 120'000'000, -1) == 1U);
  // Just after its start: the previous chapter.
  CHECK(chapter_step(kChapters, 90'000'000 + kChapterRestartUs, -1) == 0U);
  CHECK(chapter_step(kChapters, 91'000'000, -1) == 0U);
  // In the first one: always its start.
  CHECK(chapter_step(kChapters, 1'000'000, -1) == 0U);
}

TEST_CASE("chapters: label with or without a title", "[app][chapters]") {
  CHECK(chapter_label(kChapters, 1).str() == "Chapter 2/4 · Opening");
  CHECK(chapter_label(kChapters, 2).str() == "Chapter 3/4");
}

TEST_CASE("chapters: credits are recognized by their title", "[app][chapters]") {
  for (const char* title : {"Opening", "OP", "OP2", "ED 1", "Ending", "Intro", "Générique de fin", "Credits",
                            "オープニング", "エンディング「花」", "スタッフロール", "GÉNÉRIQUE DE FIN"})
    CHECK(is_credits_chapter({.start_us = 0, .title = title}));
  for (const char* title : {"", "Avant-générique", "Partie A", "Preview", "Episode", "Cooperation", "アバン",
                            "次回予告", "Pré-générique", "Pré-OP"})
    CHECK_FALSE(
        is_credits_chapter({.start_us = 0, .title = title}));  // "OP" and "ED" as marks, not as names.
  for (const char* title : {"OP - Kawaki wo Ameku", "Part B - ED", "ED2"})
    CHECK(is_credits_chapter({.start_us = 0, .title = title}));
  for (const char* title : {"Ed's Adventure", "Ed Elric", "Op Art"})
    CHECK_FALSE(is_credits_chapter({.start_us = 0, .title = title}));
}

TEST_CASE("chapters: skipping the credits leads to the next chapter or to the end", "[app][chapters]") {
  constexpr std::int64_t kDuration = 1'440'000'000;
  CHECK(credits_skip_target(kChapters, 100'000'000, kDuration) == 180'000'000);  // in "Opening"
  CHECK(credits_skip_target(kChapters, 1'350'000'000, kDuration) == kDuration);  // "Ending" is the last
  CHECK_FALSE(credits_skip_target(kChapters, 10'000'000, kDuration));            // "Avant-générique"
  CHECK_FALSE(credits_skip_target({}, 10'000'000, kDuration));
}

TEST_CASE("Chapters at the edges lead to the end and to the start", "[app][chapters]") {
  constexpr std::int64_t kDuration = 1'440'000'000;
  // "Next" at the last chapter: the end of the video, hence the end of the episode.
  CHECK(chapter_step_target(kChapters, 1'350'000'000, kDuration, 1) == kDuration);
  CHECK_FALSE(chapter_step_target(kChapters, 1'350'000'000, 0, 1));  // unknown duration
  CHECK(chapter_step_target(kChapters, 100'000'000, kDuration, 1) == 180'000'000);
  // "Previous" at the first chapter: the start.
  CHECK(chapter_step_target(kChapters, 1'000'000, kDuration, -1) == 0);
  CHECK(chapter_step_target(kChapters, 30'000'000, kDuration, -1) == 0);
  CHECK_FALSE(chapter_step_target({}, 30'000'000, kDuration, -1));
}

TEST_CASE("A chapter's color on the bar comes from its title", "[app][chapters]") {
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

TEST_CASE("A scene after the credits is not an ending", "[app][chapters]") {
  const auto kind = [](const char* title) { return chapter_kind({.start_us = 0, .title = title}); };
  for (const char* title : {"Post-credits scene",
                            "Post-Credits",
                            "After the credits",
                            "After the end credits",
                            "Mid-credits scene",
                            "Credits scene",
                            "Post-ED",
                            "Post-OP",
                            "Scène post-générique",
                            "Après le générique",
                            "APRÈS LE GÉNÉRIQUE",
                            "Apres le generique",
                            "Scène pendant le générique",
                            "Pendant le générique de fin",
                            "Scène mi-générique",
                            "Mi-générique",
                            "Scène du générique",
                            "Sce\xCC\x80ne du ge\xCC\x81ne\xCC\x81rique",
                            "Après l'ending",
                            "Après l’ending",
                            "Part B (after OP)",
                            "Mid ED",
                            "Post - Credits",
                            "Prégénérique",
                            "ED + Post-credits"}) {
    INFO(title);
    CHECK(kind(title) == ChapterKind::Other);
  }
  // The same words in the title of the song.
  CHECK(kind("ED - After the Rain") == ChapterKind::Ending);
  CHECK(kind("OP: Midnight, After Dark") == ChapterKind::Opening);
  CHECK(kind("Opening: The Day After Ending") == ChapterKind::Opening);
  CHECK(kind("After Dark (Opening 5)") == ChapterKind::Opening);
  CHECK(kind("After Story - Opening") == ChapterKind::Opening);
  for (const char* title : {"After the Rain (ED)", "Ever After - Ending", "Après la pluie (Ending)",
                            "Un après-midi - Générique de fin", "Do Re Mi (ED)"}) {
    INFO(title);
    CHECK(kind(title) == ChapterKind::Ending);
  }
  CHECK(kind("End credits") == ChapterKind::Ending);
  CHECK(kind("Crédits de fin") == ChapterKind::Ending);
  CHECK(kind("Crédits d’ouverture") == ChapterKind::Opening);
  // The ending leads to the scene, which plays.
  constexpr std::int64_t kDuration = 100'000'000;
  const std::vector<ChapterMark> chapters{
      {.start_us = 0, .title = "Part A"},
      {.start_us = 40'000'000, .title = "ED"},
      {.start_us = 60'000'000, .title = "Post-credits scene"},
  };
  CHECK(credits_skip_target(chapters, 45'000'000, kDuration) == 60'000'000);
  CHECK_FALSE(credits_skip_target(chapters, 65'000'000, kDuration));
}

TEST_CASE("The opening credits are read without their accents", "[app][chapters]") {
  const auto kind = [](const char* title) { return chapter_kind({.start_us = 0, .title = title}); };
  for (const char* title :
       {"GENERIQUE DE DEBUT", "Generique debut", "Générique de debut", "Generique de début"}) {
    INFO(title);
    CHECK(kind(title) == ChapterKind::Opening);
  }
  for (const char* title : {"GENERIQUE DE FIN", "Generique", "Générique"}) {
    INFO(title);
    CHECK(kind(title) == ChapterKind::Ending);
  }
}

TEST_CASE("The opening credits keep their name in French, whatever the word for the start",
          "[app][chapters]") {
  const auto kind = [](const char* title) { return chapter_kind({.start_us = 0, .title = title}); };
  for (const char* title : {"Générique d'ouverture", "GÉNÉRIQUE D'OUVERTURE", "Generique d'ouverture",
                            "Générique d’ouverture", "Générique d'introduction"}) {
    INFO(title);
    CHECK(kind(title) == ChapterKind::Opening);
  }
  // Both in one file: the opening is one, and the ending is not searched for in its place.
  const std::vector<ChapterMark> both{{.start_us = 0, .title = "Générique d'intro"},
                                      {.start_us = 90'000'000, .title = "Opening"},
                                      {.start_us = 180'000'000, .title = "Partie A"}};
  CHECK(chapter_kind(both, 0) == ChapterKind::Opening);
  CHECK(themes_missing_from(both).ending);
  CHECK(kind("Scène d'ouverture") == ChapterKind::Other);  // without the credits, a part of the episode
}

TEST_CASE("The found opening and ending become chapters", "[app][chapters]") {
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

  // Chapters without openings or endings: the range cuts them, the rest takes the title of the chapter it
  // falls in.
  const std::vector<ChapterMark> parts{{.start_us = 0, .title = "Partie A"},
                                       {.start_us = 600'000'000, .title = "Partie B"}};
  CHECK(themes_missing_from(parts).opening);
  CHECK(themes_missing_from(parts).ending);
  const std::vector<ChapterMark> mixed = with_themes(parts, EpisodeThemes{.opening = themes.opening});
  REQUIRE(mixed.size() == 4);
  CHECK(mixed[1].title == "Opening");
  CHECK(mixed[2].title == "Partie A");
  CHECK(mixed[3].title == "Partie B");
  CHECK(with_themes(parts, EpisodeThemes{}).size() == parts.size());  // nothing found: nothing changes
}

TEST_CASE("A file that marks only the ending keeps searching for its opening", "[app][chapters]") {
  const std::vector<ChapterMark> ending_only{{.start_us = 0, .title = "Partie A"},
                                             {.start_us = 1'300'000'000, .title = "ED"},
                                             {.start_us = 1'390'000'000, .title = "Preview"}};
  const MissingThemes missing = themes_missing_from(ending_only);
  CHECK(missing.opening);
  CHECK_FALSE(missing.ending);
  CHECK(missing.any());
  // The file's chapters come first: the ending found does not replace its own, the opening is added.
  const EpisodeThemes found{.opening = ThemeRange{.start_us = 20'000'000, .end_us = 110'000'000},
                            .ending = ThemeRange{.start_us = 1'310'000'000, .end_us = 1'400'000'000}};
  const EpisodeThemes kept = keep_missing(found, missing);
  CHECK(kept.opening == found.opening);
  CHECK_FALSE(kept.ending);
  const std::vector<ChapterMark> both{{.start_us = 0, .title = "OP"},
                                      {.start_us = 1'300'000'000, .title = "ED"}};
  CHECK_FALSE(themes_missing_from(both).any());  // both marked: nothing is searched
}

TEST_CASE("Chapters: an Intro before the OP is the cold open (F25-04)", "[app][chapters]") {
  const std::vector<ChapterMark> cold_open{
      {.start_us = 0, .title = "Intro"},
      {.start_us = 90'000'000, .title = "OP"},
      {.start_us = 180'000'000, .title = "Part A"},
      {.start_us = 1'300'000'000, .title = "ED"},
  };
  constexpr std::int64_t kLength = 1'440'000'000;
  CHECK_FALSE(credits_skip_target(cold_open, 10'000'000, kLength));
  CHECK(chapter_kind(cold_open, 0) == ChapterKind::Other);
  CHECK(chapter_kind(cold_open, 1) == ChapterKind::Opening);
  CHECK(credits_skip_target(cold_open, 100'000'000, kLength) == 180'000'000);
  // "Intro" alone stays the opening.
  const std::vector<ChapterMark> intro{{.start_us = 0, .title = "Intro"},
                                       {.start_us = 90'000'000, .title = "Part A"},
                                       {.start_us = 1'300'000'000, .title = "Outro"}};
  CHECK(chapter_kind(intro, 0) == ChapterKind::Opening);
  CHECK(credits_skip_target(intro, 10'000'000, kLength) == 90'000'000);
  CHECK(themes_missing_from(cold_open).opening == false);
}

TEST_CASE("The kinds of a thousand titled chapters are read once", "[app][chapters]") {
  // The largest list the demuxer keeps, with its longest titles: asked for every drawn frame and four times
  // per second, a million titles read each time froze the window for seconds.
  std::vector<ChapterMark> season;
  for (int k = 0; k < 1000; ++k) {
    std::string title = "Chapter " + std::to_string(k) + " ";
    while (title.size() < 256) title += "partie ";
    season.push_back({.start_us = k * 60'000'000LL, .title = std::move(title)});
  }
  season[3].title = "Intro";
  season[999].title = "Opening";
  const std::clock_t start = std::clock();  // the processor time: other work on the machine does not count
  read_chapter_kinds(season);
  CHECK_FALSE(themes_missing_from(season).opening);
  for (std::size_t k = 0; k < season.size(); ++k)
    CHECK((chapter_kind(season, k) == ChapterKind::Opening) == (k == 999));
  CHECK(std::clock() - start < CLOCKS_PER_SEC);
}

TEST_CASE("The kinds read once are those of the titles, found themes included", "[app][chapters]") {
  std::vector<ChapterMark> file{{.start_us = 0, .title = "Intro"},
                                {.start_us = 90'000'000, .title = "Partie A"},
                                {.start_us = 1'300'000'000, .title = "ED"}};
  read_chapter_kinds(file);
  CHECK(file[0].kind == ChapterKind::Opening);
  CHECK(file[1].kind == ChapterKind::Other);
  CHECK(file[2].kind == ChapterKind::Ending);
  // An opening found by the search makes "Intro" the cold open: the kinds follow the new list.
  const auto played =
      with_themes(file, {.opening = ThemeRange{.start_us = 200'000'000, .end_us = 290'000'000}});
  REQUIRE(played.size() == 5);
  CHECK(played[0].kind == ChapterKind::Other);
  CHECK(played[2].kind == ChapterKind::Opening);
}
