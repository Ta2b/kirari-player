// What the menu changed during a preparation, replayed on the chain that opened (loading_settings.h).
#include "app/play/ui/loading_settings.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"

using namespace kirari::app::play;

TEST_CASE("A setting changed during the preparation keeps the HDR output of the opening",
          "[app][loading_settings]") {
  PlaySettings asked;
  asked.hdr_native = false;  // unknown before the opening
  LoadingChange loading;
  CHECK(loading.begin(asked) == asked);
  PlaySettings menu = asked;
  menu.audio_delay_ms = 80;
  loading.live = menu;

  PlaySettings opened = asked;
  opened.hdr_native = true;
  const auto replayed = loading.replay(opened);
  REQUIRE(replayed);
  CHECK(replayed->audio_delay_ms == 80);
  CHECK(replayed->hdr_native);
  // Applied once.
  CHECK_FALSE(loading.replay(opened));
}

TEST_CASE("A chain rebuilt for Vulkan keeps its own stages and the menu's change",
          "[app][loading_settings]") {
  PlaySettings cuda;
  cuda.work_height = 1080;
  LoadingChange loading;
  loading.begin(cuda);
  PlaySettings menu = cuda;
  menu.audio_delay_ms = -40;
  loading.live = menu;

  // The verdict refused CUDA: the preparation starts again with a lighter chain.
  PlaySettings vulkan = cuda;
  vulkan.work_height = 720;
  const PlaySettings shown = loading.begin(vulkan);
  CHECK(shown.work_height == 720);
  CHECK(shown.audio_delay_ms == -40);
  const auto replayed = loading.replay(vulkan);
  REQUIRE(replayed);
  CHECK(replayed->work_height == 720);
  CHECK(replayed->audio_delay_ms == -40);
}

TEST_CASE("Without a change in the menu, nothing is replayed", "[app][loading_settings]") {
  LoadingChange loading;
  loading.begin(PlaySettings{});
  CHECK_FALSE(loading.replay(PlaySettings{}));
}
