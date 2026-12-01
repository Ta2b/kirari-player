// La télémétrie NVML : l'UUID tel que NVML le nomme, les raisons d'écrêtage, la ligne de l'OSD et
// l'avertissement de sous-cadencement. NVML lui-même n'est pas appelé ici.
#include "app/play/player/gpu_telemetry.h"

#include <catch2/catch_test_macros.hpp>

#include "french_ui.h"

namespace kirari::app::play {
namespace {

TEST_CASE("UUID NVML : GPU- et cinq groupes d'octets", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  DeviceUuid uuid{};
  for (std::size_t i = 0; i < uuid.size(); ++i) uuid[i] = static_cast<std::uint8_t>(0x10 + i);
  CHECK(nvml_uuid_text(uuid) == "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f");
}

TEST_CASE("Raisons d'écrêtage : puissance et chaleur comptent, le ralenti non", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  CHECK(throttle_text(0x1 | 0x2).empty());  // GpuIdle, ApplicationsClocksSetting
  CHECK(throttle_text(0x4) == "limite de puissance");
  CHECK(throttle_text(0x4 | 0x20) == "limite de puissance + chaleur");
  CHECK(throttle_text(0x40 | 0x80) == "chaleur + frein de puissance");
}

TEST_CASE("Version du pilote : plus ancien que, et prudence si illisible", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  CHECK(nvidia_driver_older_than("535.104.05", 550));
  CHECK_FALSE(nvidia_driver_older_than("615.78.08", 550));
  CHECK(nvidia_driver_older_than("580.65.06", 580, 82, 7));
  CHECK_FALSE(nvidia_driver_older_than("580.82.07", 580, 82, 7));
  CHECK_FALSE(nvidia_driver_older_than("580.82.09", 580, 82, 7));
  CHECK_FALSE(nvidia_driver_older_than("Mesa 25.1.4", 550));
  CHECK_FALSE(nvidia_driver_older_than("", 550));
}

TEST_CASE("Ligne de l'OSD et avertissement de sous-cadencement", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  GpuSample s{.sm_mhz = 2520,
              .sm_max_mhz = 3105,
              .mem_mhz = 10501,
              .pstate = 2,
              .power_mw = 188000,
              .power_limit_mw = 285000,
              .temperature_c = 61,
              .gpu_percent = 93,
              .pcie_generation = 4,
              .pcie_width = 16};
  CHECK(telemetry_line(s) == "GPU 2520 / 3105 MHz · P2 · 188 / 285 W · 61 °C · 93 % · PCIe 4 x16");
  CHECK(telemetry_warning(s).empty());
  s.sm_mhz = 1200;
  CHECK(telemetry_warning(s).find("horloges basses") != std::string::npos);
  s.gpu_percent = 30;  // peu chargée : descendre en horloge est normal
  CHECK(telemetry_warning(s).empty());
  s.throttle = 0x4;
  CHECK(telemetry_line(s).ends_with(" · limite de puissance"));
}

}  // namespace
}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("amdgpu : pp_dpm_sclk donne l'horloge étoilée et la plus haute", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  const DpmClocks clocks = parse_amdgpu_dpm("0: 500Mhz \n1: 1900Mhz \n2: 2900Mhz *\n");
  CHECK(clocks.current_mhz == 2900);
  CHECK(clocks.max_mhz == 2900);
  const DpmClocks idle = parse_amdgpu_dpm("0: 500Mhz *\n1: 1900Mhz \n2: 2900Mhz \n");
  CHECK(idle.current_mhz == 500);
  CHECK(idle.max_mhz == 2900);
  const DpmClocks none = parse_amdgpu_dpm("");
  CHECK(none.current_mhz == 0);
  CHECK(none.max_mhz == 0);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("amdgpu : génération PCIe de current_link_speed", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  CHECK(parse_pcie_generation("16.0 GT/s PCIe\n") == 4);
  CHECK(parse_pcie_generation("32.0 GT/s PCIe") == 5);
  CHECK(parse_pcie_generation("2.5 GT/s PCIe") == 1);
  CHECK(parse_pcie_generation("Unknown") == 0);
  CHECK(parse_pcie_generation("") == 0);
}

TEST_CASE("Ligne de l'OSD avec la mémoire vidéo", "[app][telemetry]") {
  kirari::app::play::FrenchUi french;
  const GpuSample s{
      .sm_mhz = 2900, .sm_max_mhz = 2900, .gpu_percent = 50, .vram_used_mib = 7373, .vram_total_mib = 16384};
  CHECK(telemetry_line(s) == "GPU 2900 / 2900 MHz · 0 °C · 50 % · VRAM 7,2 / 16,0 Go");
}

TEST_CASE("Ligne de l'OSD en anglais : unité, point décimal et chaleur traduits (A11-10, A11-14)",
          "[app][telemetry]") {
  const GpuSample s{.sm_mhz = 2900,
                    .sm_max_mhz = 2900,
                    .gpu_percent = 50,
                    .vram_used_mib = 7373,
                    .vram_total_mib = 16384,
                    .throttle = 0x20};  // ralentissement thermique logiciel
  CHECK(telemetry_line(s) == "GPU 2900 / 2900 MHz · 0 °C · 50 % · VRAM 7.2 / 16.0 GB · heat");
  kirari::app::play::FrenchUi french;
  CHECK(telemetry_line(s) == "GPU 2900 / 2900 MHz · 0 °C · 50 % · VRAM 7,2 / 16,0 Go · chaleur");
}

}  // namespace kirari::app::play

TEST_CASE("Énergie : millijoules par image neuve, compteur absent ou qui recule ignoré", "[app][telemetry]") {
  using kirari::app::play::millijoules_per_frame;
  REQUIRE(millijoules_per_frame(1000, 3400, 100));
  CHECK(*millijoules_per_frame(1000, 3400, 100) == 24.0);
  CHECK_FALSE(millijoules_per_frame(0, 3400, 100));     // compteur absent au début
  CHECK_FALSE(millijoules_per_frame(3400, 1000, 100));  // il recule
  CHECK_FALSE(millijoules_per_frame(1000, 1000, 100));
  CHECK_FALSE(millijoules_per_frame(1000, 3400, 0));
}

TEST_CASE("Smooth Motion : grisé hors RTX 40 et 50 et sous le pilote 580.82.07 (C37-03)", "[app][gpu]") {
  using kirari::app::play::smooth_motion_block;
  using kirari::app::play::SmoothMotionBlock;
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 4070 Ti", "580.82.07") == SmoothMotionBlock::None);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 5090", "590.44.01") == SmoothMotionBlock::None);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 5090", "580.65.06") == SmoothMotionBlock::None);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 5090", "580.65.05") == SmoothMotionBlock::Driver);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 4070 Ti", "580.65.06") == SmoothMotionBlock::Driver);
  CHECK(smooth_motion_block("NVIDIA RTX 2000 Ada Generation", "580.95.05") == SmoothMotionBlock::None);
  CHECK(smooth_motion_block("NVIDIA RTX PRO 6000 Blackwell", "580.95.05") == SmoothMotionBlock::None);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 3060", "580.95.05") == SmoothMotionBlock::Gpu);
  CHECK(smooth_motion_block("NVIDIA GeForce GTX 1660 SUPER", "580.95.05") == SmoothMotionBlock::Gpu);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 2080", "580.95.05") == SmoothMotionBlock::Gpu);
  CHECK(smooth_motion_block("NVIDIA RTX A4000", "580.95.05") == SmoothMotionBlock::Gpu);
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 4080", "575.64.05") == SmoothMotionBlock::Driver);
  // Pilote inconnu : rien n'est grisé pour lui.
  CHECK(smooth_motion_block("NVIDIA GeForce RTX 4080", "") == SmoothMotionBlock::None);
}
