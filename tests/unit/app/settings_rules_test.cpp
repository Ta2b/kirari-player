// Rules of the settings panel: audio device, RIFE's 720p copy, upscaling off, typed folder.
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_engines.h"
#include "app/play/ui/menu/settings_sound.h"

namespace kirari::app::play {

// Another device's delay is not set live on the current device.
TEST_CASE("Appareil audio : le délai du nouvel appareil attend la réouverture (C23-01)", "[app][settings]") {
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

// The 720p copy's note reads the chain's condition.
TEST_CASE("RIFE : la copie 720p suit la taille de travail jouée (C23-04)", "[app][settings]") {
  PlaySettings s;
  s.upscale = true;
  s.work_height = 0;
  CHECK(rife_motion_reduced(chain_work_size(s, 1920, 1080), true));
  s.work_height = 720;
  CHECK_FALSE(rife_motion_reduced(chain_work_size(s, 1920, 1080), true));
  s.work_height = 1080;  // a 4K source reduced to 1080p: the 720p copy is made too
  CHECK(rife_motion_reduced(chain_work_size(s, 3840, 2160), true));
}

// Without upscaling, neither the model nor line art reloads anything; the working height says so without
// mentioning SPAN.
TEST_CASE("Réglages : sans agrandissement, « SPAN reloads » ne s'annonce pas (C22-05)", "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  PlaySettings wanted = running;
  wanted.restore_lines = !running.restore_lines;
  CHECK(change_between(live_part(running, wanted, false, nullptr), wanted, false).cost != ChangeCost::Reopen);
  CHECK(live_part(running, wanted, false, nullptr).restore_lines == wanted.restore_lines);
  PlaySettings height = running;
  height.work_height = running.work_height == 540 ? 720 : 540;
  const Change reopen = change_between(running, height, false);
  CHECK(reopen.cost == ChangeCost::Reopen);
  CHECK(reopen.reason.find("SPAN") == std::string::npos);
}

// Explorer's "Copy as path" gives a path in quotes.
TEST_CASE("Dossier d'installation : guillemets et blancs de bord retirés (C23-08)", "[app][settings]") {
  CHECK(clean_folder_text("\"D:\\Moteurs\"") == "D:\\Moteurs");
  CHECK(clean_folder_text("  D:\\Moteurs \t") == "D:\\Moteurs");
  CHECK(clean_folder_text(" \"D:\\Mes moteurs\" ") == "D:\\Mes moteurs");
  CHECK(clean_folder_text("/home/a b/moteurs") == "/home/a b/moteurs");
  CHECK(clean_folder_text("\"").empty() == false);  // a lone quote is not a pair
  CHECK(clean_folder_text("").empty());
}

}  // namespace kirari::app::play
