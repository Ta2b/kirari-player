#include "app/play/engines/span_auto.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "app/play/chain/plan/model_choice.h"
#include "app/play/engines/engine_install.h"
#include "app/play/engines/span_int8.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;
namespace fs = std::filesystem;

TEST_CASE("le mode Performance dit pourquoi il manque, et ce qu'il faut faire", "[span_auto]") {
  kirari::app::play::FrenchUi french;
  // Possible : rien à dire.
  CHECK(span_fp8_unavailable_reason({.backend_name = "tensorrt",
                                     .gpu_name = "RTX 4050",
                                     .vendor = GpuVendor::Nvidia,
                                     .capability = true})
            .empty());
  // Moteur TensorRT absent.
  const std::string absent = span_fp8_unavailable_reason(
      {.backend_name = "vulkan", .gpu_name = "RTX 4050", .vendor = GpuVendor::Nvidia});
  CHECK(absent.contains("moteur TensorRT non installé"));
  CHECK(absent.contains("Paramètres > Vidéo > Général"));
  // Installé mais pas celui en service.
  const std::string other = span_fp8_unavailable_reason({.backend_name = "vulkan",
                                                         .gpu_name = "RTX 4050",
                                                         .vendor = GpuVendor::Nvidia,
                                                         .tensorrt_present = true});
  CHECK(other.contains("installé"));
  CHECK(other.contains("choisissez TensorRT"));
  // TensorRT en service, mais la carte n'est pas une Ada (sur un système où le mode existe : sous Windows,
  // system_pending vaut true par défaut).
  const std::string old = span_fp8_unavailable_reason({.backend_name = "tensorrt",
                                                       .gpu_name = "NVIDIA GeForce RTX 3060",
                                                       .vendor = GpuVendor::Nvidia,
                                                       .tensorrt_present = true,
                                                       .system_pending = false});
  CHECK(old.contains("RTX 3060"));
  CHECK(old.contains("RTX 40"));
  // Sous Windows, les noyaux ne sont pas encore construits : la phrase ne blâme pas la carte (B02-09).
  const std::string windows = span_fp8_unavailable_reason({.backend_name = "tensorrt",
                                                           .gpu_name = "NVIDIA GeForce RTX 4070 Ti",
                                                           .vendor = GpuVendor::Nvidia,
                                                           .tensorrt_present = true,
                                                           .system_pending = true});
  CHECK(windows.contains("Windows"));
  CHECK_FALSE(windows.contains("RTX 40"));
  // Une carte AMD ou Intel : ni installer ni choisir TensorRT n'y changerait rien, la phrase ne le demande
  // pas.
  for (const GpuVendor vendor : {GpuVendor::Amd, GpuVendor::Intel}) {
    const std::string elsewhere = span_fp8_unavailable_reason(
        {.backend_name = "vulkan", .gpu_name = "AMD Radeon RX 9070 XT", .vendor = vendor});
    CHECK(elsewhere.contains("RX 9070 XT"));
    CHECK(elsewhere.contains("NVIDIA RTX"));
    CHECK(elsewhere.contains("RX 9000"));  // le moteur Vulkan le calcule sur une RDNA 4
    CHECK(elsewhere.contains("FP16"));
    CHECK_FALSE(elsewhere.contains("installez"));
    CHECK_FALSE(elsewhere.contains("choisissez"));
  }
  // Une RDNA 4 dont le moteur Vulkan a les matrices FP8 : rien à dire.
  CHECK(span_fp8_unavailable_reason({.backend_name = "vulkan",
                                     .gpu_name = "AMD Radeon RX 9070 XT",
                                     .vendor = GpuVendor::Amd,
                                     .capability = true})
            .empty());
  // Même avec un module TensorRT resté d'une ancienne carte NVIDIA.
  const std::string leftover = span_fp8_unavailable_reason(
      {.backend_name = "vulkan", .gpu_name = "", .vendor = GpuVendor::Amd, .tensorrt_present = true});
  CHECK(leftover.contains("cette carte"));
  CHECK_FALSE(leftover.contains("choisissez"));
}

TEST_CASE("une RDNA 4 se reconnaît à son nom, pas une RDNA 3", "[span_auto]") {
  CHECK(rdna4_presumed("AMD Radeon RX 9070 XT"));
  CHECK(rdna4_presumed("AMD Radeon RX 9060 XT (RADV GFX1200)"));
  CHECK(rdna4_presumed("AMD Radeon Graphics (RADV GFX1201)"));
  CHECK(rdna4_presumed("AMD Radeon AI PRO R9700"));
  CHECK_FALSE(rdna4_presumed("AMD Radeon RX 7900 XTX"));
  CHECK_FALSE(rdna4_presumed("AMD Radeon RX 6800 (RADV NAVI21)"));
  CHECK_FALSE(rdna4_presumed("AMD Radeon 890M Graphics (RADV GFX1150)"));
  CHECK_FALSE(rdna4_presumed("NVIDIA GeForce RTX 4090"));
}

TEST_CASE("rien n'exclut à tort une RTX 4050 de portable : Ada, calcul 8.9", "[span_auto]") {
  kirari::app::play::FrenchUi french;
  // Le nom de la carte suffit à la reconnaître quand nvidia-smi manque (graphique hybride, Optimus).
  CHECK(cuda_arch_from_name("NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(cuda_arch_from_name("NVIDIA GeForce RTX 4060 Laptop GPU") == "sm89");
  CHECK(cuda_arch_from_name("NVIDIA GeForce RTX 4070 Ti") == "sm89");
  CHECK(cuda_arch_from_name("NVIDIA RTX 2000 Ada Generation Laptop GPU") != "sm120");
  CHECK(cuda_arch_from_name("NVIDIA RTX 5000 Ada Generation") == "sm89");  // pas une RTX 50
  CHECK(cuda_arch_from_name("Quadro RTX 4000") == "sm75");                 // Turing, pas une RTX 40
  CHECK(effective_cuda_arch("", "NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(effective_cuda_arch("sm89", "NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
}

TEST_CASE("le cran Performance de SPAN est offert dès que le moteur sait les noyaux, sans paquet",
          "[span_auto]") {
  kirari::app::play::FrenchUi french;
  const fs::path dir = fs::temp_directory_path() / "kirari-span-auto-tiers";
  fs::create_directories(dir);
  const fs::path model = dir / "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx";
  std::ofstream(model) << "modele";
  // Pas de paquet dans le dossier : l'offre ne dépend plus de lui.
  CHECK(span_tiers(model, dir / "modeles", false, true).performance);
  CHECK_FALSE(span_tiers(model, dir / "modeles", false, false).performance);
  // Le modèle de 48 canaux aussi, depuis l'étape 3.2c (rangé en 64 canaux).
  const fs::path small = dir / "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx";
  std::ofstream(small) << "modele";
  CHECK(span_tiers(small, dir / "modeles", false, true).performance);
  // ArtCNN n'est pas un SPAN : les noyaux CUTLASS ne le prennent pas, le cran n'est pas offert sans variante
  // FP8 faite à la main (sa préparation serait refusée après coup).
  for (const std::string_view name : {kLightSpanModel, kLightestSpanModel}) {
    const fs::path artcnn = dir / std::string(name);
    std::ofstream(artcnn) << "modele";
    CHECK_FALSE(span_fp8_cutlass_model(artcnn));
    CHECK_FALSE(span_tiers(artcnn, dir / "modeles", false, true).performance);
  }
  CHECK(span_fp8_cutlass_model(model));
  fs::remove_all(dir);
}

namespace {

SpanPrepare offered_with(int& runs, bool succeed = true) {
  SpanPrepare prepare;
  prepare.offered = true;
  prepare.run = [&runs, succeed](SpanDeriveProgress& progress,
                                 const std::stop_token&) -> std::expected<std::string, Refusal> {
    ++runs;
    progress.set(0.5F, "calibration");
    if (!succeed)
      return std::unexpected(Refusal{RefusalCode::ReceiptInvalid, "Mode Performance refusé : PSNR 20 dB"});
    return std::string("Mode Performance prêt");
  };
  return prepare;
}

}  // namespace

TEST_CASE("la préparation automatique part au cran Performance, une fois par modèle et vidéo",
          "[span_auto]") {
  kirari::app::play::FrenchUi french;
  int runs = 0;
  SpanPrepare prepare = offered_with(runs);
  CHECK(should_start_span_auto(PrecisionTier::Performance, prepare, false, "m|v", ""));
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Balanced, prepare, false, "m|v", ""));  // autre cran
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Quality, prepare, false, "m|v", ""));
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Performance, prepare, true, "m|v", ""));  // déjà en cours
  CHECK_FALSE(
      should_start_span_auto(PrecisionTier::Performance, prepare, false, "m|v", "m|v"));  // déjà tentée
  CHECK(should_start_span_auto(PrecisionTier::Performance, prepare, false, "m|autre", "m|v"));
  SpanPrepare ready = prepare;
  ready.ready = true;
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Performance, ready, false, "m|v", ""));
  SpanPrepare refused = prepare;
  refused.refused =
      true;  // un reçu de cette vidéo l'a déjà refusée : pas de boucle de 40 s à chaque ouverture
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Performance, refused, false, "m|v", ""));
  SpanPrepare not_offered = prepare;
  not_offered.offered = false;
  CHECK_FALSE(should_start_span_auto(PrecisionTier::Performance, not_offered, false, "m|v", ""));
}

TEST_CASE("la boucle du lecteur annonce la progression, puis le paquet prêt pour la vidéo suivante (P3.24)",
          "[span_auto]") {
  kirari::app::play::FrenchUi french;
  int runs = 0;
  const SpanPrepare prepare = offered_with(runs);
  SpanJob job;
  const SpanAutoTick first = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  REQUIRE(first.notify);
  CHECK(first.notify->str().starts_with("Préparation du mode Performance…"));
  CHECK(first.notify->str().ends_with(" %"));
  job.note->pending->wait();
  const SpanAutoTick done = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  REQUIRE(done.notify);
  CHECK(done.notify->str().contains("vidéo suivante"));
  // Une fois lu, rien de plus : pas de nouvelle tâche pour la même clé.
  const SpanAutoTick after = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  CHECK_FALSE(after.notify.has_value());
  CHECK(runs == 1);
}

TEST_CASE("posé par un préréglage, le cran Performance se prépare en silence, sans rouvrir (3.6)",
          "[span_auto]") {
  kirari::app::play::FrenchUi french;
  int runs = 0;
  const SpanPrepare prepare = offered_with(runs);
  SpanJob job;
  const SpanAutoTick first = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v", true);
  CHECK_FALSE(first.notify.has_value());
  job.note->pending->wait();
  const SpanAutoTick done = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v", true);
  CHECK_FALSE(done.notify.has_value());
  CHECK(runs == 1);
}

TEST_CASE("un refus des garde-fous est dit avec ses dB, la lecture reste en FP16, sans réessai",
          "[span_auto]") {
  kirari::app::play::FrenchUi french;
  int runs = 0;
  const SpanPrepare prepare = offered_with(runs, false);
  SpanJob job;
  tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  job.note->pending->wait();
  const SpanAutoTick done = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  REQUIRE(done.notify);
  CHECK(done.notify->str().contains("lecture en FP16"));
  CHECK_FALSE(done.notify->str().contains("PSNR"));  // le détail technique est au journal, pas à l'écran
  tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v");
  CHECK(runs == 1);
}

TEST_CASE("fermer le lecteur arrête et attend la tâche", "[span_auto]") {
  kirari::app::play::FrenchUi french;
  PrepareNote note;
  SpanPrepare prepare;
  prepare.offered = true;
  prepare.run = [](SpanDeriveProgress&, const std::stop_token& stop) -> std::expected<std::string, Refusal> {
    while (!stop.stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return std::unexpected(Refusal{RefusalCode::Cancelled, "préparation interrompue"});
  };
  REQUIRE(start_span_prepare(prepare, note));
  stop_and_wait(note);
  CHECK(note.pending == nullptr);
  CHECK_FALSE(span_device_loss(note));  // annulation ordinaire, pas un appareil perdu
}

TEST_CASE("un DeviceLost de la préparation SPAN automatique reste fatal et empêche un nouvel essai",
          "[span_auto]") {
  SpanPrepare prepare;
  prepare.offered = true;
  prepare.run = [](SpanDeriveProgress&, const std::stop_token&) -> std::expected<std::string, Refusal> {
    return std::unexpected(Refusal{RefusalCode::DeviceLost, "appareil perdu"});
  };
  SpanJob job;
  tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v", true);
  REQUIRE(job.note->pending);
  job.note->pending->wait();
  const SpanAutoTick done = tick_span_auto(PrecisionTier::Performance, prepare, job, "m|v", true);
  REQUIRE(done.device_lost);
  CHECK(done.device_lost->code == RefusalCode::DeviceLost);
  CHECK_FALSE(done.notify);
  CHECK(span_device_loss(*job.note));  // un autre tour de la lecture ne perd pas la cause
  CHECK_FALSE(start_span_prepare(prepare, *job.note));
}

TEST_CASE("arrêter et attendre SPAN conserve une perte de l'appareil plutôt que l'annulation demandée",
          "[span_auto]") {
  PrepareNote note;
  SpanPrepare prepare;
  prepare.offered = true;
  prepare.run = [](SpanDeriveProgress&, const std::stop_token& stop) -> std::expected<std::string, Refusal> {
    while (!stop.stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return std::unexpected(Refusal{RefusalCode::DeviceLost, "fin non prouvée"});
  };
  REQUIRE(start_span_prepare(prepare, note));
  stop_and_wait(note);
  CHECK(note.pending == nullptr);
  const auto lost = span_device_loss(note);
  REQUIRE(lost);
  CHECK(lost->code == RefusalCode::DeviceLost);
}
