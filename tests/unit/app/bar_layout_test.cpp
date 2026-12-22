// The playback bar's row in narrow windows (bar_layout.h).
#include "app/play/ui/bar_layout.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

// An episode in its folder, with chapters, several audio and subtitle tracks.
constexpr BarContent kEpisode{
    .episodes = 2, .chapters = true, .audio = true, .subtitles = true, .clock = 106.0F, .position = 48.0F};
constexpr BarContent kFilm{
    .chapters = true, .audio = true, .subtitles = true, .clock = 138.0F, .position = 64.0F};

TEST_CASE("Bar: whole in a window wide enough", "[app][controls]") {
  CHECK(bar_layout(1280.0F, kEpisode) == BarLayout{});
  CHECK(bar_layout(bar_width(kEpisode, {}), kEpisode) == BarLayout{});
}

TEST_CASE("Bar: what it shows holds in the window", "[app][controls]") {
  for (const BarContent& content : {kEpisode, kFilm, BarContent{.clock = 106.0F, .position = 48.0F}})
    for (float width = 192.0F; width <= 1280.0F; width += 1.0F) {
      INFO(width);
      CHECK(bar_width(content, bar_layout(width, content)) <= width);
    }
}

TEST_CASE("Bar: the slider goes first, the time after what the keys reach", "[app][controls]") {
  // A corner of the screen: 640 × 360 at scale 1.
  CHECK(bar_layout(640.0F, kEpisode) == BarLayout{.volume_slider = false, .chapters = false});
  // The narrowest window meant to stay usable: every track menu and the time.
  CHECK(bar_layout(480.0F, kEpisode) ==
        BarLayout{.volume_slider = false, .chapters = false, .episodes = false});
  CHECK(bar_layout(480.0F, kFilm) ==
        BarLayout{.volume_slider = false, .chapters = false, .episodes = false, .total = false});
  // Narrower still, a high scale in a small window: the subtitles are the last of the buttons a key replaces.
  CHECK(bar_layout(250.0F, kEpisode) == BarLayout{.volume_slider = false,
                                                  .chapters = false,
                                                  .episodes = false,
                                                  .total = false,
                                                  .clock = false,
                                                  .sound = false,
                                                  .audio = false});
}

}  // namespace
}  // namespace kirari::app::play
