#include "app/play/ui/menu/panel_size.h"

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::PanelArea;
using kirari::app::play::PanelRect;
using kirari::app::play::PanelSize;

// The settings menu keeps its place as a share of the window: it follows a window resize, and a size dragged
// at the edges or a move becomes the new share.
TEST_CASE("Settings menu: the size follows the window in proportion", "[app][panel]") {
  PanelSize size;
  const PanelRect first{.x = 780.0F, .y = 0.0F, .width = 820.0F, .height = 900.0F};
  // First opening: 820 wide out of 1600, against the right, full height.
  PanelRect wanted = size.target({1600.0F, 900.0F}, first);
  CHECK(size.area_changed());
  CHECK(wanted == first);
  size.observe(wanted);

  // The window doubles: the menu doubles with it, and its place applies.
  wanted = size.target({3200.0F, 1800.0F}, first);
  CHECK(size.area_changed());
  CHECK(wanted == PanelRect{1560.0F, 0.0F, 1640.0F, 1800.0F});
  size.observe(wanted);

  // The edges dragged to half the space, at the top left: the share becomes half.
  CHECK(size.target({3200.0F, 1800.0F}, first) == PanelRect{1560.0F, 0.0F, 1640.0F, 1800.0F});
  CHECK_FALSE(size.area_changed());
  size.observe({0.0F, 0.0F, 1600.0F, 900.0F});

  // The window goes back to its starting size: the menu keeps half of it, at the same place.
  wanted = size.target({1600.0F, 900.0F}, first);
  CHECK(wanted == PanelRect{0.0F, 0.0F, 800.0F, 450.0F});
}

TEST_CASE("Settings menu: once moved, it keeps its place in proportion", "[app][panel]") {
  PanelSize size;
  size.observe(size.target({1600.0F, 900.0F}, {800.0F, 0.0F, 800.0F, 450.0F}));
  // Dragged by its title to the middle of the space.
  size.target({1600.0F, 900.0F}, {});
  size.observe({400.0F, 225.0F, 800.0F, 450.0F});
  CHECK(size.target({1600.0F, 900.0F}, {}) == PanelRect{400.0F, 225.0F, 800.0F, 450.0F});
  // The window doubles: the menu stays in the middle.
  CHECK(size.target({3200.0F, 1800.0F}, {}) == PanelRect{800.0F, 450.0F, 1600.0F, 900.0F});
}

TEST_CASE("Settings menu: a rectangle trimmed by the minimum does not change the share", "[app][panel]") {
  PanelSize size;
  size.observe(size.target({1600.0F, 900.0F}, {800.0F, 0.0F, 800.0F, 900.0F}));  // the right half
  // A small window: the panel does not go below its minimum (600 here), more than half.
  size.target({800.0F, 450.0F}, {});
  size.observe({200.0F, 0.0F, 600.0F, 450.0F});
  CHECK(size.target({800.0F, 450.0F}, {}) == PanelRect{400.0F, 0.0F, 400.0F, 450.0F});
  size.observe({200.0F, 0.0F, 600.0F, 450.0F});
  // The window grows again: the right half comes back.
  CHECK(size.target({1600.0F, 900.0F}, {}) == PanelRect{800.0F, 0.0F, 800.0F, 900.0F});
}

TEST_CASE("Settings menu: widened to its minimum, it does not leave a window made smaller", "[app][panel]") {
  PanelSize size;
  size.observe(size.target({1600.0F, 900.0F}, {1000.0F, 600.0F, 600.0F, 300.0F}));  // the bottom right corner
  CHECK(size.target({800.0F, 450.0F}, {}, {520.0F, 260.0F}) == PanelRect{280.0F, 190.0F, 520.0F, 260.0F});
}

TEST_CASE("Settings menu: a rectangle past an edge comes back to it with its size", "[app][panel]") {
  using kirari::app::play::kept_inside;
  constexpr PanelArea kArea{1600.0F, 900.0F};
  CHECK(kept_inside({-50.0F, -20.0F, 800.0F, 450.0F}, kArea) == PanelRect{0.0F, 0.0F, 800.0F, 450.0F});
  CHECK(kept_inside({1500.0F, 880.0F, 800.0F, 450.0F}, kArea) == PanelRect{800.0F, 450.0F, 800.0F, 450.0F});
  CHECK(kept_inside({400.0F, 225.0F, 800.0F, 450.0F}, kArea) == PanelRect{400.0F, 225.0F, 800.0F, 450.0F});
  // Larger than the place: its title stays in view.
  CHECK(kept_inside({100.0F, 100.0F, 2000.0F, 1000.0F}, kArea) == PanelRect{0.0F, 0.0F, 2000.0F, 1000.0F});
}

TEST_CASE("Settings menu: a dragged edge stops at the edge of the place", "[app][panel]") {
  using kirari::app::play::room_to_resize;
  constexpr PanelArea kArea{1600.0F, 900.0F};
  constexpr PanelRect kRect{400.0F, 200.0F, 800.0F, 450.0F};
  CHECK(room_to_resize(kRect, kArea, 1700.0F, 1000.0F) == PanelArea{1200.0F, 700.0F});  // bottom right
  CHECK(room_to_resize(kRect, kArea, -50.0F, -50.0F) == PanelArea{1200.0F, 650.0F});    // top left
}

// Without a video behind (home screen, engine build), the menu has a fixed place on the right that leaves the
// screen's card visible on its left.
TEST_CASE("Settings menu: without a video, a fixed place that leaves the home card", "[app][panel]") {
  using kirari::app::play::fixed_panel;
  // A large window: the largest width, against the right, full height.
  CHECK(fixed_panel({2524.0F, 1404.0F}, 1375.0F, 650.0F, 727.5F) ==
        PanelRect{1149.0F, 0.0F, 1375.0F, 1404.0F});
  // The 1280 × 720 window at 125%: the menu took the whole width and hid "Open a video"; it now leaves room
  // for the card on the left, at its smallest width if needed.
  const PanelRect small = fixed_panel({1244.0F, 684.0F}, 1244.0F, 650.0F, 727.5F);
  CHECK(small.width == 650.0F);
  CHECK(small.x == 594.0F);
  // A window narrower than the minimum: the menu fills it, without going outside.
  CHECK(fixed_panel({500.0F, 400.0F}, 500.0F, 650.0F, 727.5F) == PanelRect{0.0F, 0.0F, 500.0F, 400.0F});
}
