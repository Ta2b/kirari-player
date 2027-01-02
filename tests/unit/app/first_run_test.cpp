#include "app/play/ui/first_run.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/bench/calibration_offer.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/player/player_notices.h"
#include "app/play/ui/engine_screen.h"
#include "core/file_sync.h"
#include "core/settings.h"
#include "core/text_file.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
const GpuFacts kRtx{.name = "NVIDIA GeForce RTX 4070 Ti",
                    .vendor = GpuVendor::Nvidia,
                    .vram_bytes = 12 * kGiB,
                    .tensor_cores = true};
// The offered engines depend on the system: these cases are Linux's, on any host.
const EnginesHere kHere{.os = core::Os::Linux, .on_cuda = true};

const EngineRow* row_of(const FirstRunView& view, core::EngineId id) {
  const auto found = std::ranges::find(view.engines, id, [](const EngineRow& row) { return row.offer.id; });
  return found == view.engines.end() ? nullptr : &*found;
}
// The line points into the view: a temporary view dies before it is read (ASan).
const EngineRow* row_of(FirstRunView&& view, core::EngineId id) = delete;

}  // namespace

TEST_CASE("Resizable BAR: on if the visible heap approaches the VRAM, off at 256 MiB", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  GpuFacts gpu = kRtx;
  CHECK(rebar_text(gpu).empty());  // the driver exposes no visible heap
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK(rebar_text(gpu) == "actif, 12 Go");
  CHECK(gpu_line(gpu) == "NVIDIA GeForce RTX 4070 Ti · 12 Go · Resizable BAR actif, 12 Go · cœurs Tensor");
  gpu.host_visible_vram_bytes = 256ULL << 20U;
  CHECK(rebar_text(gpu) == "inactif, 256 Mo");
  gpu.vendor = GpuVendor::Intel;
  CHECK(rebar_text(gpu).empty());
}

TEST_CASE("Welcome: the GPU line follows the interface language (A25-12)", "[app][first_run]") {
  GpuFacts gpu = kRtx;
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK(gpu_line(gpu) == "NVIDIA GeForce RTX 4070 Ti · 12 GB · Resizable BAR active, 12 GB · Tensor cores");
  gpu.host_visible_vram_bytes = 256ULL << 20U;
  CHECK(rebar_text(gpu) == "inactive, 256 MB");
  // The state does not depend on the language: the log's BIOS advice also comes out in English.
  CHECK(rebar_inactive(gpu));
  gpu.host_visible_vram_bytes = 12ULL << 30U;
  CHECK_FALSE(rebar_inactive(gpu));
  gpu.host_visible_vram_bytes = 0;
  CHECK_FALSE(rebar_inactive(gpu));  // unknown: nothing to advise
}

TEST_CASE("An RTX with 12 GiB: TensorRT checked, profile 1", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  CHECK(gpu_line(kRtx) == "NVIDIA GeForce RTX 4070 Ti · 12 Go · cœurs Tensor");
  const FirstRunView view = first_run_view(kRtx, kHere);
  const EngineRow* vulkan = row_of(view, core::EngineId::Vulkan);
  const EngineRow* on_cuda = row_of(view, core::EngineId::Cuda);
  REQUIRE(vulkan != nullptr);
  REQUIRE(on_cuda != nullptr);
  CHECK(vulkan->chosen);
  CHECK(on_cuda->chosen);
  CHECK(on_cuda->offer.recommended);
  CHECK(view.engines.size() == 2);  // Vulkan and TensorRT only
}

TEST_CASE("Under Windows, TensorRT checked, without a DirectML offer", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  EnginesHere here = kHere;
  here.os = core::Os::Windows;
  const FirstRunView view = first_run_view(kRtx, here);
  const EngineRow* on_cuda = row_of(view, core::EngineId::Cuda);
  REQUIRE(on_cuda != nullptr);
  CHECK(on_cuda->chosen);
  CHECK(view.engines.size() == 2);
}

TEST_CASE("On Mac, Vulkan and Metal are both offered", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts m2{.name = "Apple M2", .vendor = GpuVendor::Apple, .vram_bytes = 16 * kGiB};
  const FirstRunView view = first_run_view(m2, EnginesHere{.os = core::Os::MacOs});
  REQUIRE(view.engines.size() == 2);
  const EngineRow* on_vk = row_of(view, core::EngineId::Vulkan);
  const EngineRow* on_metal = row_of(view, core::EngineId::Metal);
  REQUIRE(on_vk != nullptr);
  REQUIRE(on_metal != nullptr);
  CHECK(on_vk->chosen);
  CHECK(on_vk->usable);
  CHECK(on_metal->chosen);
  CHECK(on_metal->usable);
}

TEST_CASE("AMD matrix units: dedicated RDNA3 and RDNA4, and Strix Halo", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  CHECK(amd_matrix_cores("AMD Radeon RX 9070 XT"));
  CHECK(amd_matrix_cores("AMD Radeon RX 9070 XT (RADV GFX1201)"));
  CHECK(amd_matrix_cores("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
  CHECK(amd_matrix_cores("AMD Radeon RX 7600S"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon RX 6800 XT"));
  // Strix Halo: the same chip under the AMD driver as under RADV.
  CHECK(amd_matrix_cores("AMD Radeon(TM) 8060S Graphics"));
  CHECK(amd_matrix_cores("AMD Radeon 8060S Graphics (RADV GFX1151)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon(TM) 890M Graphics"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon RX 6500M (RADV NAVI24)"));
  // RDNA3 APUs other than Strix Halo: the instruction, not the power.
  CHECK(amd_matrix_cores("AMD Radeon 8060S Graphics (RADV GFX1151)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 780M Graphics (RADV GFX1103_R1)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 890M Graphics (RADV GFX1150)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 860M Graphics (RADV GFX1152)"));
}

// One rule with the Vulkan backend: the 16 × 16 × 16 float16 tile with float sums (device/profile.cpp), on a
// card and driver the backend does not set aside.
TEST_CASE("matrix units: only where the Vulkan backend uses its tiles", "[app][first_run]") {
  // Arc B580 under ANV: the 8 × 16 × 16 tile only (coopmat_m8, never timed). No matrix units for the plan.
  CHECK_FALSE(matrix_units_of(GpuVendor::Intel, "Intel(R) Graphics (BMG G21)", false, false).xmx);
  CHECK(matrix_units_of(GpuVendor::Intel, "Intel(R) Graphics (BMG G21)", true, false).xmx);
  // An RTX under NVK: the backend excludes NVIDIA outside its own driver.
  CHECK_FALSE(
      matrix_units_of(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4070 Ti (NVK AD104)", true, true).tensor_cores);
  CHECK(matrix_units_of(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4070 Ti", true, false).tensor_cores);
  CHECK(matrix_units_of(GpuVendor::Amd, "AMD Radeon RX 7900 XTX (RADV NAVI31)", true, false).wmma);
  CHECK_FALSE(matrix_units_of(GpuVendor::Amd, "AMD Radeon RX 6800 XT", true, false).wmma);
  const GpuFacts arc{.vendor = GpuVendor::Intel, .vram_bytes = 12ULL << 30U, .xmx = false};
  CHECK_FALSE(matrix_units(arc));
}

TEST_CASE("Intel XMX units: Arc A and B, Lunar Lake; not the Xe-LP or Xe-LPG iGPUs", "[app][first_run]") {
  CHECK(intel_matrix_cores("Intel(R) Arc(tm) A770 Graphics (DG2)"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) A770 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) B580 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Graphics (BMG G21)"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) Pro A60 Graphics"));
  CHECK(intel_matrix_cores("Intel(R) Arc(TM) 140V GPU (16GB)"));
  CHECK(intel_matrix_cores("Intel(R) Graphics (LNL)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(tm) Graphics (MTL)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(TM) Graphics"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) Arc(TM) 140T GPU (16GB)"));  // Arrow Lake H: Xe-LPG
  CHECK_FALSE(intel_matrix_cores("Intel(R) Iris(R) Xe Graphics (TGL GT2)"));
  CHECK_FALSE(intel_matrix_cores("Intel(R) UHD Graphics 770 (ADL-S GT1)"));
  // Without announced cooperative matrices, nothing: the fact requires them in addition to the name
  // (host_facts.cpp).
  CHECK_FALSE(matrix_units(GpuFacts{.vendor = GpuVendor::Intel}));
  CHECK(matrix_units(GpuFacts{.vendor = GpuVendor::Intel, .xmx = true}));
  CHECK(matrix_units(GpuFacts{.vendor = GpuVendor::Amd, .wmma = true}));
  CHECK_FALSE(matrix_units(GpuFacts{.vendor = GpuVendor::Amd}));
}

TEST_CASE("Start writes valid engines for settings.toml", "[app][first_run]") {
  kirari::app::play::FrenchUi french;
  FirstRunView view = first_run_view(kRtx, kHere);
  const core::Settings all = settings_after(view, core::Settings{});
  CHECK(all.first_run_done);
  CHECK(core::validate_settings(all).has_value());
  CHECK(std::ranges::contains(all.chosen_engines, core::EngineId::Cuda));
  CHECK(all.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda);
  CHECK(chosen_line(all) == "Vulkan, CUDA");

  // Unticking TensorRT: Vulkan alone, always valid.
  for (EngineRow& row : view.engines) {
    if (row.offer.id != core::EngineId::Vulkan) row.chosen = false;
  }
  const core::Settings vulkan = settings_after(view, core::Settings{});
  CHECK(core::validate_settings(vulkan).has_value());
  CHECK(vulkan.chosen_engines == std::vector{core::EngineId::Vulkan});

  // --first-run afterwards: the screen starts again from the recorded choice, not from the preselection.
  const FirstRunView again = first_run_view(kRtx, kHere, vulkan);
  const EngineRow* on_cuda = row_of(again, core::EngineId::Cuda);
  REQUIRE(on_cuda != nullptr);
  CHECK_FALSE(on_cuda->chosen);
}

TEST_CASE("Without an inference engine, the chain keeps the source frame and says so", "[app][first_run]") {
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

  // Vulkan alone (AMD, Intel): SPAN and RIFE go through the Vulkan backend.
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

TEST_CASE("TensorRT is only tried if it was chosen", "[app][first_run]") {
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

TEST_CASE("Retired engines are never tried", "[app][first_run]") {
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

TEST_CASE("Summary: the Engines line, and the recommended engine that is not taken (P3.4)",
          "[app][first_run]") {
  EngineRow vulkan{.offer = {.id = kirari::core::EngineId::Vulkan}, .usable = true, .chosen = true};
  EngineRow trt{.offer = {.id = kirari::core::EngineId::Cuda}, .usable = true, .chosen = true};
  const auto both = engines_summary({vulkan, trt});
  REQUIRE(both.size() == 1);
  CHECK(both[0].find("CUDA") != std::string::npos);
  // The engine recommended for the card left unticked: stated, playback would take the other.
  trt.chosen = false;
  CHECK(engines_summary({vulkan, trt}).size() == 1);  // without the Recommended badge: nothing to say
  trt.offer.recommended = true;
  const auto unchecked = engines_summary({vulkan, trt});
  REQUIRE(unchecked.size() == 2);
  CHECK(unchecked[0].find("CUDA") == std::string::npos);
  CHECK(unchecked[1].find("CUDA") != std::string::npos);
  trt.usable = false;  // not installable here: nothing to tick, but the reason can be read
  CHECK(engines_summary({vulkan, trt}).size() == 1);
  trt.status = "NVIDIA driver 580 or newer required, you have 575.02";
  const auto locked = engines_summary({vulkan, trt});
  REQUIRE(locked.size() == 2);
  CHECK(locked[1].find("CUDA") != std::string::npos);
  CHECK(locked[1].find("575.02") != std::string::npos);
}

TEST_CASE("NVIDIA driver read before the TensorRT download (P3.6)", "[app][first_run]") {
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

TEST_CASE("Driver too old or NVK: TensorRT says why (A37-08, A37-11)", "[app][first_run]") {
  GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = kirari::GpuVendor::Nvidia};
  gpu.driver = std::to_string((575U << 22U) | (64U << 14U));
  CHECK(cuda_driver_problem(gpu).find("575.64") != std::string::npos);
  gpu.driver = std::to_string((580U << 22U) | (95U << 14U));
  CHECK(cuda_driver_problem(gpu).empty());
#ifdef __linux__
  // CUDA 13 asks for 580.65 on Linux: 580.40 is not enough.
  gpu.driver = std::to_string((580U << 22U) | (40U << 14U));
  CHECK(cuda_driver_problem(gpu).find("580.65") != std::string::npos);
#else
  // And 580.88 on Windows: 580.82 is not enough.
  gpu.driver = std::to_string((580U << 22U) | (82U << 14U));
  CHECK(cuda_driver_problem(gpu).find("580.88") != std::string::npos);
#endif
  // NVK: the version is Mesa's, it does not read like NVIDIA's.
  gpu.mesa_nvk = true;
  gpu.driver = std::to_string((25U << 22U) | (2U << 12U));
  CHECK_FALSE(nvidia_driver(gpu));
  CHECK(cuda_driver_problem(gpu).find("nvidia-open") != std::string::npos);
  gpu.vendor = kirari::GpuVendor::Amd;
  CHECK(cuda_driver_problem(gpu).empty());
}

TEST_CASE("CUDA module missing or refused by the driver: Vulkan only", "[app][first_run]") {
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

// D38-02: a driver too old at the first launch does not write CUDA off for good, and the result says why.
TEST_CASE("CUDA refused by an old driver stays chosen and is said on the result", "[app][first_run]") {
  GpuFacts old = kRtx;
  old.driver = std::to_string((575U << 22U) | (64U << 14U));
  const FirstRunView refused = first_run_view(old, kHere);
  const core::Settings after = settings_after(refused, {});
  CHECK(chosen(after, core::EngineId::Cuda));
  // Refused by settings.toml, the assistant's choices were lost, and it came back at each launch.
  CHECK(core::validate_settings(after));
  CHECK(engine_to_open(old, kHere, after) == core::EngineId::Vulkan);
  const auto summary = engines_summary(refused.engines);
  CHECK(std::ranges::any_of(summary, [](const std::string& line) { return line.contains("575.64"); }));
  // Driver updated: the next look at the engines offers CUDA as chosen and usable.
  const FirstRunView updated = first_run_view(kRtx, kHere, after);
  CHECK(row_of(updated, core::EngineId::Cuda)->usable);
  CHECK(row_of(updated, core::EngineId::Cuda)->chosen);
}

TEST_CASE("Wizard already finished: the kept engine prevails over the preselection (C25-04)",
          "[app][first_run]") {
  core::Settings saved;
  saved.first_run_done = true;
  saved.chosen_engines = {core::EngineId::Vulkan};
  const FirstRunView declined = first_run_view(kRtx, kHere, saved);
  CHECK_FALSE(row_of(declined, core::EngineId::Cuda)->chosen);
  saved.chosen_engines = {core::EngineId::Vulkan, core::EngineId::Cuda};
  const FirstRunView kept = first_run_view(kRtx, kHere, saved);
  CHECK(row_of(kept, core::EngineId::Cuda)->chosen);
  // Not finished yet: the preselection for the card.
  saved.first_run_done = false;
  saved.chosen_engines = {core::EngineId::Vulkan};
  const FirstRunView fresh = first_run_view(kRtx, kHere, saved);
  CHECK(row_of(fresh, core::EngineId::Cuda)->chosen);
}

TEST_CASE("notices that cannot be read are not written over", "[app][first_run]") {
  const kirari::test::ScratchDir dir("notices-held");
  const auto notices = dir / "notices.toml";
  const GpuFacts radeon{.name = "AMD Radeon RX 6600", .vendor = GpuVendor::Amd, .vram_bytes = 8 * kGiB};
  const core::Settings engines = settings_after(first_run_view(radeon, kHere), {});
  REQUIRE_FALSE(engine_offer(notices, kRtx, kHere, engines).empty());
  REQUIRE(save_noticed(notices, "kept"));
  // Past the size the player reads: refused, as while an antivirus holds the file.
  const auto size = std::filesystem::file_size(notices);
  std::filesystem::resize_file(notices, core::kMaxTextFileBytes + 1);
  GpuFacts other = kRtx;
  other.name = "NVIDIA GeForce RTX 5070";
  CHECK_FALSE(save_noticed(notices, "new"));
  CHECK(engine_offer(notices, other, kHere, engines).empty());  // nothing says it was not offered already
  std::filesystem::resize_file(notices, size);
  CHECK(load_noticed(notices) == "kept");
  CHECK(engine_offer(notices, kRtx, kHere, engines).empty());
  CHECK_FALSE(engine_offer(notices, other, kHere, engines).empty());
}

TEST_CASE("an RTX that arrives after the first launch is offered CUDA once", "[app][first_run]") {
  const kirari::test::ScratchDir dir("engine-offer");
  const auto notices = dir / "notices.toml";
  // The first launch on a card without CUDA, then the RTX replaces it.
  const GpuFacts radeon{.name = "AMD Radeon RX 6600", .vendor = GpuVendor::Amd, .vram_bytes = 8 * kGiB};
  const GpuFacts gtx{.name = "NVIDIA GeForce GTX 1660", .vendor = GpuVendor::Nvidia, .vram_bytes = 6 * kGiB};
  const core::Settings engines = settings_after(first_run_view(radeon, kHere), {});
  CHECK(settings_after(first_run_view(gtx, kHere), {}) == engines);
  CHECK(engine_offer(notices, radeon, kHere, engines).empty());
  CHECK(engine_offer(notices, gtx, kHere, engines).empty());

  // What the file already holds stays.
  REQUIRE(core::write_text_atomically(notices, "[calibration]\nnoticed = \"kept\"\n"));
  const i18n::Translated offered = engine_offer(notices, kRtx, kHere, engines);
  CHECK(offered.str().contains("CUDA"));
  CHECK(offered.str().contains("Video > General > Backend"));
  CHECK(load_noticed(notices) == "kept");
  // Ignored or refused: never again on this card, another one is offered it once.
  CHECK(engine_offer(notices, kRtx, kHere, engines).empty());
  GpuFacts other = kRtx;
  other.name = "NVIDIA GeForce RTX 5070";
  CHECK_FALSE(engine_offer(notices, other, kHere, engines).empty());
  CHECK(engine_offer(notices, other, kHere, engines).empty());
  CHECK(engine_offer(notices, kRtx, kHere, engines).empty());

  // Taken from the Backend box: nothing left to offer, whatever the file says.
  CHECK(engine_offer(dir / "none.toml", kRtx, kHere, using_engine(engines, core::EngineId::Cuda)).empty());
}

TEST_CASE("CUDA is not offered to whoever had it at hand, nor when it cannot play", "[app][first_run]") {
  const kirari::test::ScratchDir dir("engine-offer-none");
  const auto notices = dir / "notices.toml";
  const core::Settings on_rtx = settings_after(first_run_view(kRtx, kHere), {});
  // Vulkan picked in the Backend box, then the assistant run again.
  const core::Settings vulkan = using_engine(on_rtx, core::EngineId::Vulkan);
  CHECK(engine_offer(notices, kRtx, kHere, vulkan).empty());
  CHECK(engine_offer(notices, kRtx, kHere, settings_after(first_run_view(kRtx, kHere, vulkan), vulkan))
            .empty());
  // CUDA unticked in the assistant: known on this machine, not chosen.
  core::Settings unticked = on_rtx;
  unticked.chosen_engines = {core::EngineId::Vulkan};
  unticked.preferred = {core::EngineId::Vulkan, core::EngineId::Vulkan};
  CHECK(engine_offer(notices, kRtx, kHere, unticked).empty());

  core::Settings before;  // the first launch on another card
  before.first_run_done = true;
  CHECK(engine_offer(notices, kRtx, EnginesHere{.os = core::Os::Linux}, before).empty());
  GpuFacts old = kRtx;
  old.driver = std::to_string((575U << 22U) | (64U << 14U));
  CHECK(engine_offer(notices, old, kHere, before).empty());
  GpuFacts nvk = kRtx;
  nvk.mesa_nvk = true;
  CHECK(engine_offer(notices, nvk, kHere, before).empty());
  // The assistant not seen yet: it chooses CUDA itself.
  CHECK(engine_offer(notices, kRtx, kHere, core::Settings{}).empty());
  // None of these counts as an offer made.
  CHECK_FALSE(std::filesystem::exists(notices));
  CHECK_FALSE(engine_offer(notices, kRtx, kHere, before).empty());
}

TEST_CASE("CUDA chosen on a machine whose RTX does not render: said once per card", "[app][first_run]") {
  const kirari::test::ScratchDir dir("idle-rtx");
  const auto notices = dir / "notices.toml";
  const GpuFacts radeon{
      .name = "AMD Radeon RX 9070 XT", .vendor = GpuVendor::Amd, .vram_bytes = 16 * kGiB, .wmma = true};
  const std::vector<std::string> both{radeon.name, "NVIDIA GeForce RTX 3050"};
  const core::Settings cuda = using_engine(core::Settings{}, core::EngineId::Cuda);
  CHECK(idle_rtx_notice(notices, radeon, std::vector{radeon.name}, kHere, cuda).empty());  // no RTX here
  CHECK(idle_rtx_notice(notices, kRtx, both, kHere, cuda).empty());                        // it renders
  CHECK(idle_rtx_notice(notices, radeon, both, EnginesHere{.os = core::Os::Linux}, cuda).empty());
  CHECK(idle_rtx_notice(notices, radeon, both, kHere, using_engine(cuda, core::EngineId::Vulkan)).empty());
  CHECK_FALSE(std::filesystem::exists(notices));

  const i18n::Translated said = idle_rtx_notice(notices, radeon, both, kHere, cuda);
  CHECK(said.str().contains(radeon.name));
  CHECK(said.str().contains("Settings > Video > General"));
  CHECK(idle_rtx_notice(notices, radeon, both, kHere, cuda).empty());  // the next launches
}

TEST_CASE("Before any video, the menu and the report name the engine that will open", "[app][first_run]") {
  constexpr core::EngineId kVulkan = core::EngineId::Vulkan;
  const core::Settings cuda = using_engine(core::Settings{}, core::EngineId::Cuda);
  const GpuFacts radeon{
      .name = "AMD Radeon RX 9070 XT", .vendor = GpuVendor::Amd, .vram_bytes = 16 * kGiB, .wmma = true};
  const GpuFacts gtx{.name = "NVIDIA GeForce GTX 1660", .vendor = GpuVendor::Nvidia, .vram_bytes = 6 * kGiB};
  GpuFacts old = kRtx;
  old.driver = std::to_string((575U << 22U) | (64U << 14U));
  GpuFacts nvk = kRtx;
  nvk.mesa_nvk = true;
  nvk.tensor_cores = false;

  CHECK(engine_to_open(kRtx, kHere, cuda) == core::EngineId::Cuda);
  CHECK(fallback_note(cuda, engine_to_open(kRtx, kHere, cuda), kRtx).empty());
  // The choice stays in the settings, Vulkan plays meanwhile, and the note says what CUDA lacks.
  struct Case {
    GpuFacts gpu;
    const char* reason;
  };
  for (const auto& [gpu, reason] :
       {Case{radeon, "needs an NVIDIA RTX card"}, Case{gtx, "needs an NVIDIA RTX card"},
        Case{old, "is too old"}, Case{nvk, "needs the NVIDIA driver"}}) {
    INFO(gpu.name << ", " << reason);
    CHECK(engine_to_open(gpu, kHere, cuda) == kVulkan);
    CHECK(fallback_note(cuda, kVulkan, gpu).contains(reason));
    CHECK(wizard_tier(gpu, kHere, cuda) ==
          wizard_tier(gpu, kHere, using_engine(cuda, core::EngineId::Vulkan)));
  }
  CHECK(engine_to_open(kRtx, EnginesHere{.os = core::Os::Linux}, cuda) == kVulkan);
  CHECK(engine_to_open(kRtx, kHere, using_engine(cuda, kVulkan)) == kVulkan);
  core::Settings none;
  none.preferred = {};
  CHECK_FALSE(engine_to_open(kRtx, kHere, none));
}

// E58-02: the assistant's level is the engine's, like playback's and the menu's, not the table's CUDA rank.
TEST_CASE("the wizard's level follows the engine that will play", "[app][first_run]") {
  const GpuFacts rtx4070ti{.name = "NVIDIA GeForce RTX 4070 Ti",
                           .vendor = GpuVendor::Nvidia,
                           .vram_bytes = 12 * kGiB,
                           .tensor_cores = true};
  core::Settings cuda;
  cuda.preferred[static_cast<std::size_t>(core::Usage::Upscale)] = core::EngineId::Cuda;
  CHECK(plays_on_cuda(rtx4070ti, kHere, cuda));
  CHECK(wizard_tier(rtx4070ti, kHere, cuda) == Tier::Quality);
  // CUDA unticked: Vulkan plays, one tier lower.
  const core::Settings vulkan;
  CHECK_FALSE(plays_on_cuda(rtx4070ti, kHere, vulkan));
  CHECK(wizard_tier(rtx4070ti, kHere, vulkan) == Tier::Normal);
  // CUDA ticked but its module absent, or a driver that does not run it: Vulkan too.
  CHECK(wizard_tier(rtx4070ti, EnginesHere{.os = core::Os::Linux}, cuda) == Tier::Normal);
  GpuFacts old = rtx4070ti;
  old.driver = std::to_string((575U << 22U) | (64U << 14U));
  CHECK_FALSE(plays_on_cuda(old, kHere, cuda));
  CHECK(wizard_tier(old, kHere, cuda) == Tier::Normal);
  // The same level as the by-hand Custom chain then freezes: Normal, half the display and the light models.
  const PlaySettings by_hand = settings_by_hand(
      PlaySettings{},
      Machine{.tier = wizard_tier(old, kHere, cuda), .display_height = 1080, .display_hz = 60.0});
  CHECK(by_hand.work_height == 540);
  CHECK(by_hand.rife_model == kLightRifeModel);
  // An RTX 3060 is at Fast already, the floor under Vulkan: SPAN and RIFE stay.
  const GpuFacts rtx3060{.name = "NVIDIA GeForce RTX 3060",
                         .vendor = GpuVendor::Nvidia,
                         .vram_bytes = 12 * kGiB,
                         .tensor_cores = true};
  CHECK(wizard_tier(rtx3060, kHere, cuda) == Tier::Fast);
  CHECK(wizard_tier(rtx3060, kHere, vulkan) == Tier::Fast);
  // A GTX 1080 Ti, ranked for Vulkan: Fast either way.
  const GpuFacts gtx{
      .name = "NVIDIA GeForce GTX 1080 Ti", .vendor = GpuVendor::Nvidia, .vram_bytes = 11 * kGiB};
  CHECK(wizard_tier(gtx, kHere, vulkan) == Tier::Fast);
}

// F38-02: run again, the assistant keeps the Engine box's choice instead of turning CUDA back on.
TEST_CASE("the assistant run again keeps the Engine box choice", "[app][first_run]") {
  const core::Settings done = settings_after(first_run_view(kRtx, kHere), core::Settings{});
  REQUIRE(done.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda);
  const core::Settings current =
      using_engine(using_engine(done, core::EngineId::Cuda), core::EngineId::Vulkan);
  const core::Settings after = settings_after(first_run_view(kRtx, kHere, current), current);
  CHECK(after.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Vulkan);
  CHECK(after.preferred[static_cast<std::size_t>(core::Usage::Interpolate)] == core::EngineId::Vulkan);
  CHECK(chosen(after, core::EngineId::Cuda));  // still chosen, back with one click in the Engine box
  // The first run follows the card's recommendation.
  CHECK(settings_after(first_run_view(kRtx, kHere), core::Settings{})
            .preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda);
}

TEST_CASE("the assistant run again keeps a CUDA this machine cannot play today", "[app][first_run]") {
  constexpr auto kUpscale = static_cast<std::size_t>(core::Usage::Upscale);
  const core::Settings cuda =
      using_engine(settings_after(first_run_view(kRtx, kHere), core::Settings{}), core::EngineId::Cuda);
  const GpuFacts radeon{.name = "AMD Radeon RX 6600", .vendor = GpuVendor::Amd, .vram_bytes = 8 * kGiB};
  // The Radeon renders in the RTX's place, or the module is missing.
  for (const auto& [gpu, here] :
       {std::pair{radeon, kHere}, std::pair{kRtx, EnginesHere{.os = core::Os::Linux}}}) {
    INFO(gpu.name);
    const FirstRunView view = first_run_view(gpu, here, cuda);
    CHECK_FALSE(view.facts.steady_recommended);
    const core::Settings after = settings_after(view, cuda);
    CHECK(chosen(after, core::EngineId::Cuda));
    CHECK(after.preferred == cuda.preferred);
    CHECK(core::validate_settings(after));  // settings.toml takes it, and the calibration's players with it
    CHECK(engine_to_open(gpu, here, after) == core::EngineId::Vulkan);
    CHECK(engine_to_open(kRtx, kHere, after) == core::EngineId::Cuda);
    // Vulkan picked in the Engine box stays the engine that plays.
    const core::Settings vulkan = using_engine(cuda, core::EngineId::Vulkan);
    CHECK(settings_after(first_run_view(gpu, here, vulkan), vulkan).preferred[kUpscale] ==
          core::EngineId::Vulkan);
  }
  // Nothing of it at a first launch on the Radeon.
  CHECK_FALSE(chosen(settings_after(first_run_view(radeon, kHere), core::Settings{}), core::EngineId::Cuda));
}

TEST_CASE("the steadier picture is recommended when CUDA plays, not when it is only installed",
          "[app][first_run]") {
  CHECK(first_run_view(kRtx, kHere).facts.steady_recommended);
  // Vulkan set in the menu, CUDA still ticked in the Engine box.
  const core::Settings done = settings_after(first_run_view(kRtx, kHere), core::Settings{});
  const core::Settings vulkan = using_engine(done, core::EngineId::Vulkan);
  REQUIRE(chosen(vulkan, core::EngineId::Cuda));
  CHECK_FALSE(first_run_view(kRtx, kHere, vulkan).facts.steady_recommended);
  CHECK(first_run_view(kRtx, kHere, done).facts.steady_recommended);
  // Its module absent.
  CHECK_FALSE(first_run_view(kRtx, EnginesHere{.os = core::Os::Linux}).facts.steady_recommended);
}
