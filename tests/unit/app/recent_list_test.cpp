// The home screen's "Continue watching" list (recent_list.h): cleaned titles and remaining time.
#include "app/play/ui/recent_list.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

TEST_CASE("le titre d'une vidéo perd ses étiquettes d'équipe et de format", "[recent]") {
  CHECK(recent_title("/a/[SubsPlease] Frieren - 12 (1080p) [ABCD1234].mkv") == "Frieren - 12");
  CHECK(recent_title("/a/Show_Name_-_03.mkv") == "Show Name - 03");
  CHECK(recent_title("/a/Show.Name.S01E02.mkv") == "Show Name S01E02");
  CHECK(recent_title("/a/Vol. 2 Episode.mkv") == "Vol. 2 Episode");
  CHECK(recent_title("/a/rezero-s4e18.mkv") == "rezero S4E18");
  CHECK(recent_title("/a/Re - 68.mkv") == "Re - 68");
  CHECK(recent_title("/a/[Only tags].mkv") == "[Only tags]");
}

TEST_CASE("une ligne dit le temps qui reste, ou la position sans durée", "[recent]") {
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
