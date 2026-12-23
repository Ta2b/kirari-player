// The screen on a software Vulkan device, offscreen: the output it opens in, and what it says of it before
// the next presentation. Skipped without a display server or a Vulkan device.
#include "app/play/screen/placebo_screen.h"

#include <memory>
#include <string>
#include <utility>

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "core/types.h"

namespace kirari::app::play {
namespace {

struct Video {
  bool ready = SDL_InitSubSystem(SDL_INIT_VIDEO);
  Video() = default;
  Video(const Video&) = delete;
  Video& operator=(const Video&) = delete;
  Video(Video&&) = delete;
  Video& operator=(Video&&) = delete;
  ~Video() {
    if (ready) SDL_QuitSubSystem(SDL_INIT_VIDEO);
  }
};

std::unique_ptr<PlaceboScreen> open(HdrMode mode) {
  auto opened = PlaceboScreen::open(ScreenOptions{.width = 64,
                                                  .height = 64,
                                                  .offscreen = true,
                                                  .offscreen_width = 64,
                                                  .offscreen_height = 64,
                                                  .hdr_mode = mode,
                                                  .allow_software = true});
  if (opened) return std::move(*opened);
  if (opened.error().code != RefusalCode::DeviceMismatch &&
      opened.error().code != RefusalCode::LibraryUnavailable)
    FAIL(opened.error().detail);
  SKIP("no screen: " << opened.error().detail);
  return nullptr;
}

}  // namespace

TEST_CASE("screen: without HDR in the system, it opens in SDR", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  for (const HdrMode mode : {HdrMode::Auto, HdrMode::On, HdrMode::Off}) {
    CAPTURE(static_cast<int>(mode));
    const std::unique_ptr<PlaceboScreen> screen = open(mode);
    CHECK_FALSE(screen->hdr_output());
    REQUIRE(screen->show(ShowRequest{}));
    CHECK_FALSE(screen->hdr_output());
  }
}

TEST_CASE("screen: the output asked for is known before the next presentation", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Auto);
  REQUIRE(screen->show(ShowRequest{}));
  const std::string sdr = screen->output_description();
  for (const bool hdr : {true, false}) {
    CAPTURE(hdr);
    screen->set_sdr_output(!hdr);
    CHECK(screen->hdr_output() == hdr);
    CHECK((screen->output_description() == sdr) == !hdr);
    REQUIRE(screen->show(ShowRequest{}));
    CHECK(screen->hdr_output() == hdr);
  }
}

}  // namespace kirari::app::play
