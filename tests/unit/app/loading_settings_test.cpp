// What the menu changed during a preparation, replayed on the chain that opened (loading_settings.h).
#include "app/play/ui/loading_settings.h"

#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/player_run.h"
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

TEST_CASE("The window closed before the chain opens: the applied settings are not lost",
          "[app][loading_settings]") {
  PlaySettings before;
  LoadingChange loading;
  loading.begin(before);
  // Nothing was asked: play.toml stays as it is.
  CHECK_FALSE(loading.left_by_close(std::nullopt, before));

  // "Apply (reloads the video)", then the close button during the loading.
  PlaySettings applied = before;
  applied.work_height = 720;
  loading.begin(applied);
  CHECK(loading.left_by_close(applied, applied) == applied);

  // A live setting changed in the menu during that loading joins them; on its own, it is kept too.
  PlaySettings menu = applied;
  menu.audio_delay_ms = 80;
  loading.live = menu;
  const auto both = loading.left_by_close(applied, applied);
  REQUIRE(both);
  CHECK(both->work_height == 720);
  CHECK(both->audio_delay_ms == 80);
  loading.live = menu;
  const auto alone = loading.left_by_close(std::nullopt, applied);
  REQUIRE(alone);
  CHECK(alone->audio_delay_ms == 80);
}

TEST_CASE("Another video dropped during the preparation: the setting changed in the menu is kept",
          "[app][loading_settings]") {
  PlaySettings asked;
  LoadingChange loading;
  loading.begin(asked);
  // Nothing changed in the menu: the settings that were being prepared.
  const Reopen untouched = reopen_stopped(loading, asked, "next.mkv");
  CHECK(untouched.settings == asked);
  CHECK(untouched.next_file == "next.mkv");

  PlaySettings menu = asked;
  menu.deband = !asked.deband;
  loading.live = menu;
  const Reopen dropped = reopen_stopped(loading, asked, "next.mkv");
  CHECK(dropped.next_file == "next.mkv");
  CHECK(dropped.settings.deband == menu.deband);  // written before the next video, which reads it

  // Without a dropped video, the menu's own request.
  loading.calibrate = true;
  const Reopen measured = reopen_stopped(loading, asked, std::nullopt);
  CHECK(measured.calibrate);
  CHECK_FALSE(measured.next_file);
  CHECK(measured.settings.deband == menu.deband);
}
