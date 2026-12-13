#include "app/play/ui/first_run.h"

#include <algorithm>
#include <array>
#include <filesystem>

#include <catch2/catch_test_macros.hpp>

#include "core/settings.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
const GpuFacts kRtx{.name = "NVIDIA GeForce RTX 4070 Ti",
                    .vendor = GpuVendor::Nvidia,
                    .vram_bytes = 12 * kGiB,
                    .tensor_cores = true};
// Les moteurs proposés dépendent du système : ces cas sont ceux de Linux, sur tout hôte.
const EnginesHere kHere{.os = core::Os::Linux, .on_cuda = true};

const EngineRow* row_of(const FirstRunView& view, core::EngineId id) {
  const auto found = std::ranges::find(view.engines, id, [](const EngineRow& row) { return row.offer.id; });
  return found == view.engines.end() ? nullptr : &*found;
}
// La ligne pointe dans la vue : une vue temporaire meurt avant qu'on la lise (ASan).
const EngineRow* row_of(FirstRunView&& view, core::EngineId id) = delete;

}  // namespace

TEST_CASE("Resizable BAR : actif si le tas visible approche la VRAM, inactif à 256 Mo", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  GpuFacts gpu = kRtx;
  CHECK(rebar_text(gpu).empty());  // le pilote n'expose aucun tas visible
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK(rebar_text(gpu) == "actif, 12 Go");
  CHECK(gpu_line(gpu) == "NVIDIA GeForce RTX 4070 Ti · 12 Go · Resizable BAR actif, 12 Go · cœurs Tensor");
  gpu.host_visible_vram_bytes = 256ULL << 20U;
  CHECK(rebar_text(gpu) == "inactif, 256 Mo");
  gpu.vendor = GpuVendor::Intel;
  CHECK(rebar_text(gpu).empty());
}

TEST_CASE("Bienvenue : la ligne du GPU suit la langue de l'interface (A25-12)", "[app][first_run]") {
  GpuFacts gpu = kRtx;
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK(gpu_line(gpu) == "NVIDIA GeForce RTX 4070 Ti · 12 GB · Resizable BAR active, 12 GB · Tensor cores");
  gpu.host_visible_vram_bytes = 256ULL << 20U;
  CHECK(rebar_text(gpu) == "inactive, 256 MB");
  // L'état ne dépend pas de la langue : le conseil BIOS du journal sort aussi en anglais.
  CHECK(rebar_inactive(gpu));
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK_FALSE(rebar_inactive(gpu));
  gpu.host_visible_vram_bytes = 0;
  CHECK_FALSE(rebar_inactive(gpu));  // inconnu : rien à conseiller
}

TEST_CASE("Une RTX de 12 Go : TensorRT coché, profil 1", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  CHECK(gpu_line(kRtx) == "NVIDIA GeForce RTX 4070 Ti · 12 Go · cœurs Tensor");
  const FirstRunView view = first_run_view(kRtx, kHere);
  const EngineRow* vulkan = row_of(view, core::EngineId::Vulkan);
  const EngineRow* on_cuda = row_of(view, core::EngineId::Cuda);
  REQUIRE(vulkan != nullptr);
  REQUIRE(on_cuda != nullptr);
  CHECK(vulkan->chosen);
  CHECK(on_cuda->chosen);
  CHECK(std::ranges::contains(on_cuda->offer.badges, core::Badge::Recommended));
  CHECK(view.engines.size() == 2);  // Vulkan et TensorRT seulement
}

TEST_CASE("Sous Windows, TensorRT coché, sans offre DirectML", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  EnginesHere here = kHere;
  here.os = core::Os::Windows;
  const FirstRunView view = first_run_view(kRtx, here);
  const EngineRow* on_cuda = row_of(view, core::EngineId::Cuda);
  REQUIRE(on_cuda != nullptr);
  CHECK(on_cuda->chosen);
  CHECK(view.engines.size() == 2);
}

TEST_CASE("Sur Mac, seul Vulkan est proposé", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts m2{.name = "Apple M2", .vendor = GpuVendor::Apple, .vram_bytes = 16 * kGiB};
  const FirstRunView view = first_run_view(m2, EnginesHere{.os = core::Os::MacOs});
  REQUIRE(view.engines.size() == 1);
  CHECK(view.engines.front().offer.id == core::EngineId::Vulkan);
  CHECK(view.engines.front().chosen);
  CHECK(view.engines.front().usable);
}

TEST_CASE("Unités matricielles AMD : RDNA3 et RDNA4 dédiées, et Strix Halo", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  CHECK(amd_matrix_cores("AMD Radeon RX 9070 XT"));
  CHECK(amd_matrix_cores("AMD Radeon RX 9070 XT (RADV GFX1201)"));
  CHECK(amd_matrix_cores("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
  CHECK(amd_matrix_cores("AMD Radeon RX 7600S"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon RX 6800 XT"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon RX 6500M (RADV NAVI24)"));
  // Les APU RDNA3 hors Strix Halo : l'instruction, pas la puissance.
  CHECK(amd_matrix_cores("AMD Radeon 8060S Graphics (RADV GFX1151)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 780M Graphics (RADV GFX1103_R1)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 890M Graphics (RADV GFX1150)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 860M Graphics (RADV GFX1152)"));
}

TEST_CASE("Unités XMX d'Intel : Arc A et B, Lunar Lake ; pas les iGPU Xe-LP ni Xe-LPG", "[app][first_run]") {
  CHECK(intel_matrix_cores("Intel(R) Arc(tm) A770 Graphics (DG2)"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) A770 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) B580 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Graphics (BMG G21)"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) Pro A60 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) 140V GPU (16GB)"));
  CHECK(intel_matrix_cores("Intel(R) Graphics (LNL)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(tm) Graphics (MTL)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(TM) Graphics"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(TM) 140T GPU (16GB)"));  // Arrow Lake H : Xe-LPG
  CHECK_FALSE(intel_matrix_cores("Intel(R) Iris(R) Xe Graphics (TGL GT2)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) UHD Graphics 770 (ADL-S GT1)"));
  // Sans matrices coopératives annoncées, rien : le fait les demande en plus du nom (host_facts.cpp).
  CHECK_FALSE(matrix_units(GpuFacts{.vendor = GpuVendor::Intel}));
  CHECK(matrix_units(GpuFacts{.vendor = GpuVendor::Intel, .xmx = true}));
  CHECK(matrix_units(GpuFacts{.vendor = GpuVendor::Amd, .wmma = true}));
  CHECK_FALSE(matrix_units(GpuFacts{.vendor = GpuVendor::Amd}));
}

TEST_CASE("Commencer écrit des moteurs valides pour settings.toml", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  FirstRunView view = first_run_view(kRtx, kHere);
  const core::Settings all = settings_after(view, core::Settings{});
  CHECK(all.first_run_done);
  CHECK(core::validate_settings(all).has_value());
  CHECK(std::ranges::contains(all.chosen_engines, core::EngineId::Cuda));
  CHECK(all.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda);
  CHECK(chosen_line(all) == "Vulkan, CUDA");

  // Décocher TensorRT : Vulkan seul, toujours valide.
  for (EngineRow& row : view.engines) {
    if (row.offer.id != core::EngineId::Vulkan) row.chosen = false;
  }
  const core::Settings vulkan = settings_after(view, core::Settings{});
  CHECK(core::validate_settings(vulkan).has_value());
  CHECK(vulkan.chosen_engines == std::vector{core::EngineId::Vulkan});

  // --first-run ensuite : l'écran repart du choix enregistré, pas de la présélection.
  const FirstRunView again = first_run_view(kRtx, kHere, vulkan);
  const EngineRow* on_cuda = row_of(again, core::EngineId::Cuda);
  REQUIRE(on_cuda != nullptr);
  CHECK_FALSE(on_cuda->chosen);
}

TEST_CASE("Sans moteur d'inférence, la chaîne garde l'image source et le dit", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  PlaySettings s;
  s.upscale = true;
  s.rife_factor = 3;
  s.hdr_native = true;
  core::Settings vulkan;
  vulkan.first_run_done = true;
  core::Settings none = vulkan;
  none.chosen_engines.clear();
  std::vector<std::string> notes;
  const PlaySettings plain = within_engines(s, none, notes);
  CHECK_FALSE(plain.upscale);
  CHECK(plain.rife_factor == 0);
  CHECK(plain.hdr_native);
  CHECK(notes.size() == 1);

  // Vulkan seul (AMD, Intel) : SPAN et RIFE passent par le backend Vulkan.
  notes.clear();
  core::Settings vulkan_only = vulkan;
  vulkan_only.chosen_engines = {core::EngineId::Vulkan};
  const PlaySettings on_vulkan = within_engines(s, vulkan_only, notes);
  CHECK(on_vulkan.upscale);
  CHECK(on_vulkan.rife_factor == 3);
  CHECK(notes.empty());

  notes.clear();
  const core::Settings all = settings_after(first_run_view(kRtx, kHere), core::Settings{});
  const PlaySettings kept = within_engines(s, all, notes);
  CHECK(kept.upscale);
  CHECK(kept.rife_factor == 3);
  CHECK(kept.hdr_native);
  CHECK(notes.empty());
}

TEST_CASE("TensorRT n'est essayé que s'il a été choisi", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  const std::array<std::filesystem::path, 2> candidates{"base/kirari_backend_cuda.so",
                                                        "base/kirari_backend_vulkan.so"};
  core::Settings vulkan_only;
  vulkan_only.chosen_engines = {core::EngineId::Vulkan};
  const auto without = backends_within(candidates, vulkan_only);
  REQUIRE(without.size() == 1);
  CHECK(without.front().filename() == "kirari_backend_vulkan.so");

  core::Settings both = vulkan_only;
  both.chosen_engines.push_back(core::EngineId::Cuda);
  CHECK(backends_within(candidates, both).size() == 2);
}

TEST_CASE("Les moteurs retirés ne sont jamais essayés", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  core::Settings settings;
  settings.chosen_engines = {core::EngineId::Vulkan};
  const std::array<std::filesystem::path, 5> candidates{
      "base/kirari_backend_coreml.so", "base/kirari_backend_tensorrt.so", "base/kirari_backend_zml.so",
      "base/kirari_backend_vulkan.so", "base/kirari_backend_cuda.so"};
  CHECK(backends_within(candidates, settings).size() == 1);
  settings.chosen_engines.push_back(core::EngineId::Cuda);
  const auto selected = backends_within(candidates, settings);
  REQUIRE(selected.size() == 2);
  CHECK(selected[0].filename() == "kirari_backend_vulkan.so");
  CHECK(selected[1].filename() == "kirari_backend_cuda.so");
}

TEST_CASE("Résumé : la ligne Moteurs, et le moteur recommandé qui n'est pas pris (P3.4)",
          "[app][first_run]") {
  EngineRow vulkan{.offer = {.id = kirari::core::EngineId::Vulkan}, .usable = true, .chosen = true};
  EngineRow trt{.offer = {.id = kirari::core::EngineId::Cuda}, .usable = true, .chosen = true};
  const auto both = engines_summary({vulkan, trt});
  REQUIRE(both.size() == 1);
  CHECK(both[0].find("CUDA") != std::string::npos);
  // Le moteur recommandé pour la carte laissé décoché : dit, la lecture prendrait l'autre (A25-02).
  trt.chosen = false;
  CHECK(engines_summary({vulkan, trt}).size() == 1);  // sans badge Recommandé : rien à dire
  trt.offer.badges = {kirari::core::Badge::Recommended};
  const auto unchecked = engines_summary({vulkan, trt});
  REQUIRE(unchecked.size() == 2);
  CHECK(unchecked[0].find("CUDA") == std::string::npos);
  CHECK(unchecked[1].find("CUDA") != std::string::npos);
  trt.usable = false;  // pas installable ici : rien à cocher, mais la raison se lit (A25-13)
  CHECK(engines_summary({vulkan, trt}).size() == 1);
  trt.status = "NVIDIA driver 580 or newer required, you have 575.02";
  const auto locked = engines_summary({vulkan, trt});
  REQUIRE(locked.size() == 2);
  CHECK(locked[1].find("CUDA") != std::string::npos);
  CHECK(locked[1].find("575.02") != std::string::npos);
}

TEST_CASE("Pilote NVIDIA lu avant le téléchargement de TensorRT (P3.6)", "[app][first_run]") {
  GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = kirari::GpuVendor::Nvidia};
  gpu.driver = std::to_string((575U << 22U) | (64U << 14U));
  const auto old = nvidia_driver(gpu);
  REQUIRE(old);
  CHECK(old->first == 575);
  CHECK(old->second == 64);
  gpu.driver = std::to_string((580U << 22U) | (82U << 14U));
  CHECK(nvidia_driver(gpu)->first >= kCudaDriverMajor);
  gpu.vendor = kirari::GpuVendor::Amd;
  CHECK_FALSE(nvidia_driver(gpu));
}

TEST_CASE("Pilote trop ancien ou NVK : TensorRT dit pourquoi (A37-08, A37-11)", "[app][first_run]") {
  GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = kirari::GpuVendor::Nvidia};
  gpu.driver = std::to_string((575U << 22U) | (64U << 14U));
  CHECK(cuda_driver_problem(gpu).find("575.64") != std::string::npos);
  gpu.driver = std::to_string((580U << 22U) | (95U << 14U));
  CHECK(cuda_driver_problem(gpu).empty());
#ifdef __linux__
  // CUDA 13 demande 580.65 sous Linux : 580.40 ne suffit pas.
  gpu.driver = std::to_string((580U << 22U) | (40U << 14U));
  CHECK(cuda_driver_problem(gpu).find("580.65") != std::string::npos);
#else
  // Et 580.88 sous Windows (B34-07) : 580.82 ne suffit pas.
  gpu.driver = std::to_string((580U << 22U) | (82U << 14U));
  CHECK(cuda_driver_problem(gpu).find("580.88") != std::string::npos);
#endif
  // NVK : la version est celle de Mesa, elle ne se lit pas comme celle de NVIDIA.
  gpu.mesa_nvk = true;
  gpu.driver = std::to_string((25U << 22U) | (2U << 12U));
  CHECK_FALSE(nvidia_driver(gpu));
  CHECK(cuda_driver_problem(gpu).find("nvidia-open") != std::string::npos);
  gpu.vendor = kirari::GpuVendor::Amd;
  CHECK(cuda_driver_problem(gpu).empty());
}

TEST_CASE("Le module CUDA absent ou refusé par le pilote : Vulkan seul", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  const FirstRunView absent = first_run_view(kRtx, EnginesHere{.os = core::Os::Linux});
  CHECK_FALSE(row_of(absent, core::EngineId::Cuda)->usable);
  CHECK_FALSE(row_of(absent, core::EngineId::Cuda)->chosen);
  const core::Settings after = settings_after(absent, {});
  CHECK_FALSE(chosen(after, core::EngineId::Cuda));
  CHECK_FALSE(std::ranges::contains(after.installed_engines, core::EngineId::Cuda));
  CHECK(chosen(after, core::EngineId::Vulkan));
  GpuFacts old = kRtx;
  old.driver = std::to_string((575U << 22U) | (64U << 14U));
  const FirstRunView refused = first_run_view(old, kHere);
  CHECK_FALSE(row_of(refused, core::EngineId::Cuda)->usable);
  CHECK(row_of(refused, core::EngineId::Cuda)->status.find("575.64") != std::string::npos);
}

TEST_CASE("Assistant déjà fini : le moteur gardé prime sur la présélection (C25-04)", "[app][first_run]") {
  core::Settings saved;
  saved.first_run_done = true;
  saved.chosen_engines = {core::EngineId::Vulkan};
  const FirstRunView declined = first_run_view(kRtx, kHere, saved);
  CHECK_FALSE(row_of(declined, core::EngineId::Cuda)->chosen);
  saved.chosen_engines = {core::EngineId::Vulkan, core::EngineId::Cuda};
  const FirstRunView kept = first_run_view(kRtx, kHere, saved);
  CHECK(row_of(kept, core::EngineId::Cuda)->chosen);
  // Pas encore fini : la présélection pour la carte.
  saved.first_run_done = false;
  saved.chosen_engines = {core::EngineId::Vulkan};
  const FirstRunView fresh = first_run_view(kRtx, kHere, saved);
  CHECK(row_of(fresh, core::EngineId::Cuda)->chosen);
}
