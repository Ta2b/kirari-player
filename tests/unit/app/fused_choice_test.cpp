// Les moteurs fusionnés de l'interpolation : quand la lecture les essaie (fused_choice.h), les réglages
// « rife_fused » et « drba_fused » de play.toml et ce que leur changement en cours de lecture coûte.
#include "app/play/chain/plan/fused_choice.h"

#include <filesystem>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "app/play/chain/plan/model_choice.h"
#include "app/play/settings/settings.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- RIFE ---

TEST_CASE("RIFE Vulkan stable : seulement le réseau image, sans changer les choix TensorRT",
          "[app][rife_fused]") {
  CHECK(rife_image_required(false, "vulkan"));
  CHECK(rife_image_required(true, "vulkan"));
  CHECK_FALSE(rife_image_required(false, "tensorrt"));
  CHECK(rife_image_required(true, "tensorrt"));
  CHECK_FALSE(rife_image_required(false, "autre"));
}

TEST_CASE("RIFE fusionné : essayé par défaut, avec la raison de chaque renoncement", "[app][rife_fused]") {
  const PlaySettings defaults;
  CHECK(defaults.rife_fused);  // allumé par défaut
  CHECK(rife_fused_declined(defaults, true, kernels::kRifeInputChannels, defaults.motion_precision).empty());

  PlaySettings off;
  off.rife_fused = false;
  CHECK(rife_fused_declined(off, true, kernels::kRifeInputChannels, off.motion_precision) ==
        "réglage éteint");
  // Un moteur qui ne le fait pas (Vulkan) : le RIFE entier, sans erreur.
  CHECK(rife_fused_declined(defaults, false, kernels::kRifeInputChannels, defaults.motion_precision) ==
        "ce moteur ne le fait pas");
  // Les crans FP8 et FP32 chargent un autre graphe (« _fp8 », « _fp32 ») que la découpe ne connaît pas.
  PlaySettings fast;
  fast.motion_precision = PrecisionTier::Performance;
  CHECK_FALSE(rife_fused_declined(fast, true, kernels::kRifeInputChannels, fast.motion_precision).empty());
  PlaySettings quality;
  quality.motion_precision = PrecisionTier::Quality;
  CHECK_FALSE(
      rife_fused_declined(quality, true, kernels::kRifeInputChannels, quality.motion_precision).empty());
  // A31-06 : un cran dont le graphe manque retombe sur le modèle livré, que la découpe connaît ; c'est le
  // cran rendu qui décide, pas celui du réglage (aucun graphe FP8 de RIFE n'est publié).
  CHECK(rife_fused_declined(fast, true, kernels::kRifeInputChannels, PrecisionTier::Balanced).empty());
  CHECK(rife_fused_declined(quality, true, kernels::kRifeInputChannels, PrecisionTier::Balanced).empty());
  CHECK(model_tier(std::filesystem::path("m/rife_v4.25.onnx")) == PrecisionTier::Balanced);
  CHECK(model_tier(std::filesystem::path("m/rife_v4.25_fp8.onnx")) == PrecisionTier::Performance);
  CHECK(model_tier(std::filesystem::path("m/rife_v4.25_fp32.onnx")) == PrecisionTier::Quality);
  CHECK(model_tier(std::nullopt) == PrecisionTier::Balanced);
  // Les exports v2 (7 plans) et les autres moteurs du mouvement ne sont pas coupés.
  CHECK(rife_fused_declined(defaults, true, kernels::kRifeV2InputChannels, defaults.motion_precision) ==
        "modèle à entrée v2");
  PlaySettings apple;
  apple.motion_engine = MotionEngine::Apple;
  CHECK_FALSE(rife_fused_declined(apple, true, kernels::kRifeInputChannels, apple.motion_precision).empty());
  // Très élevé : GMFSS au milieu, les autres instants par RIFE, fusionné comme en Élevé.
  PlaySettings very_high;
  very_high.motion_engine = MotionEngine::Gmfss;
  CHECK(
      rife_fused_declined(very_high, true, kernels::kRifeInputChannels, very_high.motion_precision).empty());
}

TEST_CASE("RIFE fusionné : le réglage voyage dans play.toml et recharge la lecture",
          "[app][rife_fused][settings]") {
  PlaySettings s;
  s.rife_fused = false;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK_FALSE(back->rife_fused);
  CHECK(*back == s);
  // Un fichier d'avant sans la clé garde le défaut.
  const auto old_file = parse_settings("[interpolation]\nkeep_poses = true\n");
  REQUIRE(old_file);
  CHECK(old_file->rife_fused);
  const auto off_file = parse_settings("[interpolation]\nrife_fused = false\n");
  REQUIRE(off_file);
  CHECK_FALSE(off_file->rife_fused);

  // Le changer demande de rouvrir la lecture (les moteurs ne sont pas les mêmes), à condition d'interpoler
  // avec RIFE.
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
  CHECK(drba.drba_fused);  // allumé par défaut
  CHECK(drba_fused_declined(drba, true).empty());

  PlaySettings off = drba;
  off.drba_fused = false;
  CHECK(drba_fused_declined(off, true) == "réglage éteint");
  // Un moteur qui ne le fait pas (Vulkan) : le DistilDRBA entier, sans erreur.
  CHECK(drba_fused_declined(drba, false) == "ce moteur ne le fait pas");
  // Le cran ne se juge plus ici mais sur le modèle trouvé (drba_tier).
  PlaySettings fast = drba;
  fast.motion_precision = PrecisionTier::Performance;
  CHECK(drba_fused_declined(fast, true).empty());
  // Les autres moteurs du mouvement ne sont pas coupés ici.
  PlaySettings rife;
  rife.motion_engine = MotionEngine::Rife;
  CHECK(drba_fused_declined(rife, true) == "moteur du mouvement autre que DistilDRBA");
  PlaySettings apple;
  apple.motion_engine = MotionEngine::Apple;
  CHECK_FALSE(drba_fused_declined(apple, true).empty());
}

TEST_CASE("DistilDRBA : le cran rendu décide du graphe et du fusionné", "[app][drba_fused]") {
  const TierSupport none{};
  const TierSupport both{.performance = true, .quality = true};
  // Équilibre : le modèle livré, fusionné s'il s'essaie, sans un mot.
  CHECK(drba_tier(PrecisionTier::Balanced, true, both).fused);
  CHECK(drba_tier(PrecisionTier::Balanced, true, both).tier == PrecisionTier::Balanced);
  CHECK(drba_tier(PrecisionTier::Balanced, true, both).why.empty());
  CHECK_FALSE(drba_tier(PrecisionTier::Balanced, false, both).fused);
  // A31-06 : Performance sans graphe FP8 ou sans moteur FP8 (toujours sous Windows), Qualité sans graphe FP32
  // : le modèle livré, donc fusionné, au lieu du moteur entier plus lent qu'Équilibre.
  for (const PrecisionTier asked : {PrecisionTier::Performance, PrecisionTier::Quality}) {
    const DrbaTier plan = drba_tier(asked, true, none);
    CHECK(plan.tier == PrecisionTier::Balanced);
    CHECK(plan.fused);
    CHECK_FALSE(plan.why.empty());
  }
  // A31-07 : Performance avec le graphe FP8 présent : la chaîne fusionnée FP16 d'abord, plus rapide et plus
  // juste.
  const DrbaTier fast = drba_tier(PrecisionTier::Performance, true, both);
  CHECK(fast.tier == PrecisionTier::Balanced);
  CHECK(fast.fused);
  // Sans chaîne fusionnée (réglage éteint, moteur qui ne la fait pas), le graphe FP8 sert.
  const DrbaTier whole = drba_tier(PrecisionTier::Performance, false, both);
  CHECK(whole.tier == PrecisionTier::Performance);
  CHECK_FALSE(whole.fused);
  CHECK(whole.why.empty());
  // Qualité avec son graphe : le FP32 entier, jamais la chaîne coupée du modèle FP16.
  const DrbaTier best = drba_tier(PrecisionTier::Quality, true, both);
  CHECK(best.tier == PrecisionTier::Quality);
  CHECK_FALSE(best.fused);
  CHECK(drba_tier(PrecisionTier::Quality, false, none).tier == PrecisionTier::Balanced);
}

TEST_CASE("DistilDRBA fusionné : le réglage voyage dans play.toml et recharge la lecture",
          "[app][drba_fused][settings]") {
  PlaySettings s;
  s.drba_fused = false;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK_FALSE(back->drba_fused);
  CHECK(*back == s);
  // Un fichier d'avant sans la clé garde le défaut.
  const auto old_file = parse_settings("[interpolation]\nkeep_poses = true\n");
  REQUIRE(old_file);
  CHECK(old_file->drba_fused);
  const auto off_file = parse_settings("[interpolation]\ndrba_fused = false\n");
  REQUIRE(off_file);
  CHECK_FALSE(off_file->drba_fused);

  // Le changer demande de rouvrir la lecture (les moteurs ne sont pas les mêmes), à condition d'interpoler
  // avec DistilDRBA.
  PlaySettings running;
  running.rife_factor = 3;
  running.motion_engine = MotionEngine::DistilDrba;
  PlaySettings wanted = running;
  wanted.drba_fused = false;
  const Change change = change_between(running, wanted, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("whole DistilDRBA") != std::string::npos);
  // Avec RIFE, le réglage DistilDRBA ne coûte rien.
  running.motion_engine = MotionEngine::Rife;
  wanted.motion_engine = MotionEngine::Rife;
  CHECK(change_between(running, wanted, true).cost != ChangeCost::Reopen);
  wanted.rife_factor = 0;
  running.rife_factor = 0;
  CHECK(change_between(running, wanted, false).cost != ChangeCost::Reopen);
}

}  // namespace kirari::app::play
