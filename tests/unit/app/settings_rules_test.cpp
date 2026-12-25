// Rules of the settings panel: audio device, RIFE's 720p copy, upscaling off, typed folder.
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_engines.h"
#include "app/play/ui/menu/settings_sound.h"

namespace kirari::app::play {

// Another device's delay is not set live on the current device.
TEST_CASE("Audio device: the new device's delay waits for the reopening (C23-01)", "[app][settings]") {
  PlaySettings running;
  running.audio_device = "A";
  PlaySettings draft = running;
  draft.audio_device_delays_ms["B"] = 200;
  draft.audio_device = "B";
  switch_device_delay(draft, "A", {});
  REQUIRE(draft.audio_delay_ms == 200);
  const PlaySettings live = live_part(running, draft, false, nullptr);
  CHECK(live.audio_device == "A");
  CHECK(live.audio_delay_ms == running.audio_delay_ms);
  CHECK(live.audio_device_delays_ms == running.audio_device_delays_ms);
  // Once the device is applied, the draft's delay applies.
  PlaySettings applied_running = draft;
  draft.audio_delay_ms = 250;
  CHECK(live_part(applied_running, draft, false, nullptr).audio_delay_ms == 250);
}

// Without upscaling, nothing of SPAN's settings reloads anything.
TEST_CASE("Settings: without upscaling, \"SPAN reloads\" is not announced (C22-05)", "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  PlaySettings wanted = running;
  wanted.restore_lines = !running.restore_lines;
  CHECK(change_between(live_part(running, wanted, false, nullptr), wanted, false).cost != ChangeCost::Reopen);
  CHECK(live_part(running, wanted, false, nullptr).restore_lines == wanted.restore_lines);
}

// Without upscaling nothing reads the upscaler's height: a reload would give back the same image.
TEST_CASE("Settings: without upscaling, the upscaler's working height applies live", "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  running.work_height = 720;
  for (const int height : {480, 1080, 0}) {
    INFO(height);
    PlaySettings wanted = running;
    wanted.work_height = height;
    const PlaySettings live = live_part(running, wanted, false);
    CHECK(live.work_height == height);
    CHECK(change_between(live, wanted, false).cost == ChangeCost::None);
    CHECK(change_between(running, wanted, false).cost == ChangeCost::Live);
  }
  // Turned on with another height: SPAN loads at that height, the whole gesture waits.
  PlaySettings on = running;
  on.upscale = true;
  on.work_height = 1080;
  CHECK(live_part(running, on, false).work_height == 720);
  CHECK(change_between(running, on, false).cost == ChangeCost::Reopen);
}

TEST_CASE("Settings: the working height without upscaling reloads the chain that plays it",
          "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  PlaySettings wanted = running;
  wanted.work_height_off = 540;
  CHECK(live_part(running, wanted, false).work_height_off == 0);
  CHECK(change_between(running, wanted, false).cost == ChangeCost::Reopen);
  // Upscaling turned off or on along with it: the whole gesture waits.
  running.upscale = true;
  CHECK(live_part(running, wanted, false).work_height_off == 0);
  CHECK(change_between(running, wanted, false).cost == ChangeCost::Reopen);
  // Under upscaling nothing reads it.
  wanted.upscale = true;
  CHECK(live_part(running, wanted, false).work_height_off == 540);
  CHECK(change_between(running, wanted, false).cost == ChangeCost::Live);
}

// The A/V delay belongs to a device: the keys change the current output's while another one waits for
// "Apply".
TEST_CASE("Audio device: a delay changed elsewhere stays with the device that plays", "[app][settings]") {
  PlaySettings seen;
  seen.audio_delay_ms = 50;
  seen.audio_device_delays_ms = {{"", 50}};
  PlaySettings draft = seen;
  draft.audio_device = "Headset";
  switch_device_delay(draft, "", {});
  REQUIRE(draft.audio_delay_ms == 0);
  PlaySettings running = seen;
  running.audio_delay_ms = 60;  // Ctrl+Plus, on the system output
  const PlaySettings followed = follow_running(draft, seen, running);
  CHECK(followed.audio_device == "Headset");
  CHECK(followed.audio_delay_ms == 0);
  CHECK(followed.audio_device_delays_ms.at("") == 60);
  // The card the system takes, chosen by its name: the same device, its delay follows.
  PlaySettings named = seen;
  named.audio_device_delays_ms.clear();
  PlaySettings unnamed = named;
  named.audio_device = "Speakers";
  switch_device_delay(named, "", "Speakers");
  PlaySettings later = unnamed;
  later.audio_delay_ms = 60;
  CHECK(follow_running(named, unnamed, later).audio_delay_ms == 60);
  // The same device on both sides: the draft follows the key.
  CHECK(follow_running(seen, seen, running).audio_delay_ms == 60);
}

// Only the list of choices picks the tracks at opening: the language and the version it was built from do
// not.
TEST_CASE("Languages: a language that changes no choice applies live", "[app][settings]") {
  PlaySettings running;
  running.own_language = "eng";
  running.language_presets = {{.audio = "jpn", .subtitles = "eng"}};
  PlaySettings wanted = running;
  wanted.own_language = "fre";
  const PlaySettings live = live_part(running, wanted, false);
  CHECK(live.own_language == "fre");
  CHECK(change_between(live, wanted, false).cost == ChangeCost::None);
  CHECK(change_between(running, wanted, false).cost == ChangeCost::Live);
  // With the choices it makes, it waits for "Apply" like them: "Discard changes" leaves both.
  wanted.language_presets.front().subtitles = "fre";
  CHECK(change_between(running, wanted, false).cost == ChangeCost::Reopen);
  CHECK(live_part(running, wanted, false).own_language == "eng");
}

// save_settings writes the rest of the file only when the refusal names its key.
TEST_CASE("Settings: every refused color value names its play.toml key", "[app][settings]") {
  const auto refused = [](auto change) {
    PlaySettings s;
    change(s.grade_values);
    const auto valid = validate(s);
    return valid ? std::string("accepted") : valid.error().key;
  };
  CHECK(refused([](render::GradeSettings& g) { g.anime_contrast = 300; }) == "colors.contrast");
  CHECK(refused([](render::GradeSettings& g) { g.anime_saturation = -1; }) == "colors.saturation");
  CHECK(refused([](render::GradeSettings& g) { g.shadows = 5.0F; }) == "colors.deep_blacks");
}

// Explorer's "Copy as path" gives a path in quotes.
TEST_CASE("Installation folder: quotes and edge blanks removed (C23-08)", "[app][settings]") {
  CHECK(clean_folder_text("\"D:\\Engines\"") == "D:\\Engines");
  CHECK(clean_folder_text("  D:\\Engines \t") == "D:\\Engines");
  CHECK(clean_folder_text(" \"D:\\My engines\" ") == "D:\\My engines");
  CHECK(clean_folder_text("/home/a b/engines") == "/home/a b/engines");
  CHECK(clean_folder_text("\"").empty() == false);  // a lone quote is not a pair
  CHECK(clean_folder_text("").empty());
}

}  // namespace kirari::app::play
