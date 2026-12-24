// The home screen's "Continue watching" list (recent_list.h): cleaned titles and remaining time.
#include "app/play/ui/recent_list.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

TEST_CASE("a video's title loses its team and format tags", "[recent]") {
  CHECK(recent_title("/a/[SubsPlease] Frieren - 12 (1080p) [ABCD1234].mkv") == "Frieren - 12");
  CHECK(recent_title("/a/Show_Name_-_03.mkv") == "Show Name - 03");
  CHECK(recent_title("/a/Show.Name.S01E02.mkv") == "Show Name S01E02");
  CHECK(recent_title("/a/Vol. 2 Episode.mkv") == "Vol. 2 Episode");
  CHECK(recent_title("/a/rezero-s4e18.mkv") == "rezero S4E18");
  CHECK(recent_title("/a/Re - 68.mkv") == "Re - 68");
  CHECK(recent_title("/a/[Only tags].mkv") == "[Only tags]");
}

TEST_CASE("an episode number in brackets stays in the title", "[recent]") {
  CHECK(recent_title("/a/[VCB-Studio] Sousou no Frieren [01][Ma10p_1080p][x265_flac].mkv") ==
        "Sousou no Frieren - 01");
  CHECK(recent_title("/a/[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac].mkv") ==
        "Mob Psycho 100 - 01");
  CHECK(recent_title("/a/[VCB-Studio] Mob Psycho 100 [SP01][Ma10p_1080p].mkv") == "Mob Psycho 100 - SP01");
  CHECK(recent_title("/a/[VCB-Studio] Fate Zero [00][Hi10p_1080p].mkv") == "Fate Zero - 00");
  CHECK(recent_title("/a/[Group] Show [12.5][1080p].mkv") == "Show - 12.5");
  CHECK(recent_title("/a/[Group] Show [01-02][1080p].mkv") == "Show - 01-02");
  CHECK(recent_title("/a/[Group] Show [05A][1080p].mkv") == "Show - 05A");
  CHECK(recent_title("/a/[Group][Show][05b][1080p].mkv") == "Show - 05B");
  // The title in brackets too, and the season that a tag held.
  CHECK(recent_title("/a/[Nekomoe kissaten][Sousou no Frieren][05][1080p][JPSC].mkv") ==
        "Sousou no Frieren - 05");
  CHECK(recent_title("/a/[Group][Show][S2][05][1080p].mkv") == "Show S2 - 05");
  // Nothing to add: the number is in the words, or the name has none.
  CHECK(recent_title("/a/[Group] Detective Conan - 1080 [1080p].mkv") == "Detective Conan - 1080");
  CHECK(recent_title("/a/[VCB-Studio] Show [OVA][Ma10p_1080p].mkv") == "Show");
}

TEST_CASE("a line states the remaining time, or the position without a duration", "[recent]") {
  i18n::set_language(i18n::Language::English);
  const std::vector<RecentVideo> videos{
      {.file = "/a/b.mkv", .position_us = 600'000'000, .duration_us = 1'440'000'000},
      {.file = "/a/c.mkv", .position_us = 125'000'000, .duration_us = 0},
  };
  const std::vector<RecentRow> rows = recent_rows(videos);
  REQUIRE(rows.size() == 2);
  CHECK(rows[0].remaining == "14 min left");
  CHECK(rows[0].progress > 0.41F);
  CHECK(rows[0].progress < 0.42F);
  CHECK(rows[1].remaining == "Stopped at 2:05");
  CHECK(rows[1].progress < 0.0F);
}

}  // namespace kirari::app::play
