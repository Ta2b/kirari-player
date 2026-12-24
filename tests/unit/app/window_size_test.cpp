#include "app/play/screen/window_size.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/ui_scale.h"

using kirari::app::play::auto_ui_scale;
using kirari::app::play::default_window_fit;
using kirari::app::play::default_window_scale;
using kirari::app::play::window_size_for;
using kirari::app::play::WindowSize;

TEST_CASE("Window: without desktop scale (macOS, Wayland, 100%), the requested size", "[app][window]") {
  CHECK(window_size_for(1280, 720, 1.0F, 1920, 1040) == WindowSize{1280, 720});
  CHECK(window_size_for(1280, 720, 0.0F, 0, 0) == WindowSize{1280, 720});
  // Even on a small screen: nothing changes outside scaled Windows and X11.
  CHECK(window_size_for(1280, 720, 1.0F, 1024, 700) == WindowSize{1280, 720});
}

TEST_CASE("Window: at 150% under Windows, in points as elsewhere", "[app][window]") {
  CHECK(window_size_for(1280, 720, 1.5F, 2880, 1752) == WindowSize{1920, 1080});
  CHECK(window_size_for(1280, 720, 1.25F, 0, 0) == WindowSize{1600, 900});
}

TEST_CASE("Window: bounded to 9/10 of the display, proportions kept", "[app][window]") {
  // A 1920 × 1200 laptop at 200%: 2560 × 1440 does not fit, brought down to 1728 × 972.
  const WindowSize size = window_size_for(1280, 720, 2.0F, 1920, 1152);
  CHECK(size == WindowSize{1728, 972});
  CHECK(size.width * 720 == size.height * 1280);
  // Never smaller than the requested size.
  CHECK(window_size_for(1280, 720, 1.5F, 1366, 728) == WindowSize{1280, 720});
}

TEST_CASE("Window: the default one follows the interface where the desktop stays at 100%", "[app][window]") {
  const auto opened = [](float desktop, int height, int usable_width, int usable_height) {
    const float scale = default_window_scale(desktop, auto_ui_scale(desktop, height, false));
    return window_size_for(1280, 720, scale, usable_width, usable_height);
  };
  CHECK(opened(1.0F, 1080, 1920, 1040) == WindowSize{1280, 720});
  CHECK(opened(1.0F, 1440, 2560, 1400) == WindowSize{1600, 900});
  CHECK(opened(1.0F, 2160, 3840, 2120) == WindowSize{1920, 1080});
  // The desktop's own scale is not multiplied again.
  CHECK(opened(1.5F, 2160, 3840, 2120) == WindowSize{1920, 1080});
  // A size chosen in the settings: larger, the window follows; smaller than the desktop's, it keeps its
  // place.
  CHECK(default_window_scale(1.0F, 2.0F) == 2.0F);
  CHECK(default_window_scale(1.5F, 1.0F) == 1.5F);
}

// The image alone filled the 720 usable rows of a 1366 × 768 laptop: the title bar or the controls went off
// it.
TEST_CASE("Window: the default one leaves room for its title bar on a small display", "[app][window]") {
  CHECK(default_window_fit({1280, 720}, 1366, 720) == WindowSize{1152, 648});
  CHECK(default_window_fit({1280, 720}, 1024, 700) == WindowSize{922, 518});
  // Room enough, or an unknown area: as it was.
  CHECK(default_window_fit({1280, 720}, 1920, 1040) == WindowSize{1280, 720});
  CHECK(default_window_fit({1728, 972}, 1920, 1152) == WindowSize{1728, 972});
  CHECK(default_window_fit({1280, 720}, 0, 0) == WindowSize{1280, 720});
}
