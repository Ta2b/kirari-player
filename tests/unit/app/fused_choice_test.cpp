// The fused interpolation engines: when playback tries them (fused_choice.h), play.toml's "rife_fused" and
// "drba_fused" settings and what changing them during playback costs.
#include "chain/plan/fused_choice.h"

#include <filesystem>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "chain/plan/model_choice.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- RIFE ---

TEST_CASE("RIFE fusionné : essayé par défaut, avec la raison de chaque renoncement", "[app][rife_fused]") {
  const PlaySettings defaults;
  CHECK(defaults.rife_fused);  // on by default
  CHECK(rife_fused_declined(defaults, true, kernels::kRifeInputChannels).empty());

  PlaySettings off;
  off.rife_fused = false;
  CHECK(rife_fused_declined(off, true, kernels::kRifeInputChannels) == "réglage éteint");
  // An engine that does not do it (Vulkan): the whole RIFE, without an error.
  CHECK(rife_fused_declined(defaults, false, kernels::kRifeInputChannels) == "ce moteur ne le fait pas");
  // The v2 exports (7 planes) and the other motion engines are not cut.
  CHECK(rife_fused_declined(defaults, true, kernels::kRifeV2InputChannels) == "modèle à entrée v2");
  PlaySettings apple;
  apple.motion_engine = MotionEngine::Apple;
  CHECK_FALSE(rife_fused_declined(apple, true, kernels::kRifeInputChannels).empty());
  // Very high: GMFSS in the middle, the other instants by RIFE, fused as in High.
  PlaySettings very_high;
  very_high.motion_engine = MotionEngine::Gmfss;
  CHECK(rife_fused_declined(very_high, true, kernels::kRifeInputChannels).empty());
}

TEST_CASE("RIFE fusionné : le réglage recharge la lecture", "[app][rife_fused][settings]") {
  // play.toml no longer keeps it (neither screen nor option): settings_test.cpp reads back an old file that
  // carries it.

  // Changing it asks to reopen playback (the engines are not the same), provided RIFE interpolates.
  PlaySettings running;
  running.rife_factor = 3;
  PlaySettings wanted = running;
  wanted.rife_fused = false;
  const Change change = change_between(running, wanted, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("whole RIFE") != std::string::npos);
  wanted.rife_factor = 0;
  running.rife_factor = 0;
  CHECK(change_between(running, wanted, false).cost != ChangeCost::Reopen);
}

// --- DistilDRBA ---

TEST_CASE("DistilDRBA fusionné : essayé par défaut avec DistilDRBA, avec la raison de chaque renoncement",
          "[app][drba_fused]") {
  PlaySettings drba;
  drba.motion_engine = MotionEngine::DistilDrba;
  CHECK(drba.drba_fused);  // on by default
  CHECK(drba_fused_declined(drba, true).empty());

  PlaySettings off = drba;
  off.drba_fused = false;
  CHECK(drba_fused_declined(off, true) == "réglage éteint");
  // An engine that does not do it (Vulkan): the whole DistilDRBA, without an error.
  CHECK(drba_fused_declined(drba, false) == "ce moteur ne le fait pas");
  // The other motion engines are not cut here.
  PlaySettings rife;
  rife.motion_engine = MotionEngine::Rife;
  CHECK(drba_fused_declined(rife, true) == "moteur du mouvement autre que DistilDRBA");
  PlaySettings apple;
  apple.motion_engine = MotionEngine::Apple;
  CHECK_FALSE(drba_fused_declined(apple, true).empty());
}

TEST_CASE("DistilDRBA fusionné : le réglage recharge la lecture", "[app][drba_fused][settings]") {
  // play.toml no longer keeps it (neither screen nor option): settings_test.cpp reads back an old file that
  // carries it.

  // Changing it asks to reopen playback (the engines are not the same), provided DistilDRBA interpolates.
  PlaySettings running;
  running.rife_factor = 3;
  running.motion_engine = MotionEngine::DistilDrba;
  PlaySettings wanted = running;
  wanted.drba_fused = false;
  const Change change = change_between(running, wanted, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("whole DistilDRBA") != std::string::npos);
  // With RIFE, the DistilDRBA setting costs nothing.
  running.motion_engine = MotionEngine::Rife;
  wanted.motion_engine = MotionEngine::Rife;
  CHECK(change_between(running, wanted, true).cost != ChangeCost::Reopen);
  wanted.rife_factor = 0;
  running.rife_factor = 0;
  CHECK(change_between(running, wanted, false).cost != ChangeCost::Reopen);
}

}  // namespace kirari::app::play
