#include "app/play/ui/menu/panel_size.h"

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::PanelArea;
using kirari::app::play::PanelRect;
using kirari::app::play::PanelSize;

// The settings menu keeps its place as a share of the window: it follows a window resize, and a size dragged
// at the edges or a move becomes the new share.
TEST_CASE("Menu des réglages : la taille suit la fenêtre en proportion", "[app][panel]") {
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

TEST_CASE("Menu des réglages : déplacé, il garde sa place en proportion", "[app][panel]") {
  PanelSize size;
  size.observe(size.target({1600.0F, 900.0F}, {800.0F, 0.0F, 800.0F, 450.0F}));
  // Dragged by its title to the middle of the space.
  size.target({1600.0F, 900.0F}, {});
  size.observe({400.0F, 225.0F, 800.0F, 450.0F});
  CHECK(size.target({1600.0F, 900.0F}, {}) == PanelRect{400.0F, 225.0F, 800.0F, 450.0F});
  // The window doubles: the menu stays in the middle.
  CHECK(size.target({3200.0F, 1800.0F}, {}) == PanelRect{800.0F, 450.0F, 1600.0F, 900.0F});
}

TEST_CASE("Menu des réglages : un rectangle raboté par le minimum ne change pas la part", "[app][panel]") {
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

// Without a video behind (home screen, engine build), the menu has a fixed place on the right that leaves the
// screen's card visible on its left.
TEST_CASE("Menu des réglages : sans vidéo, une place fixe qui laisse la carte de l'accueil", "[app][panel]") {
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
