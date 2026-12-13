// Le GPU de rendu tel que l'écran l'a ouvert, et ce qui s'en déduit sans texte d'interface : unités
// matricielles d'AMD, système vu par core::recommend_engines, version du pilote NVIDIA. Le plan de la chaîne
// (gpu_tier, model_choice) et l'assistant (first_run.h) le lisent.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "core/engines.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

// Le GPU de rendu, tel que l'écran l'a ouvert.
struct GpuFacts {
  std::string name;  // « NVIDIA GeForce RTX 4070 Ti »
  std::string
      driver;  // version du pilote (VkPhysicalDeviceProperties::driverVersion, en décimal) ; vide : inconnue
  GpuVendor vendor = GpuVendor::Other;
  std::uint64_t vram_bytes = 0;
  std::uint64_t host_visible_vram_bytes = 0;  // tas VRAM visible de l'hôte : toute la VRAM avec Resizable BAR
  bool tensor_cores = false;                  // NVIDIA avec matrices coopératives Vulkan : une RTX
  bool wmma = false;                          // AMD RDNA3 ou RDNA4 avec matrices coopératives Vulkan
  bool mesa_nvk = false;                      // A37-11 : carte NVIDIA sous NVK, sans le pilote de NVIDIA
  bool xmx = false;  // Intel à unités XMX (Arc A et B, Lunar Lake) avec matrices coopératives Vulkan
};

// La carte AMD a-t-elle des unités matricielles (WMMA : RDNA3, RDNA4) ? Par le nom du pilote :
// la puce chez RADV (« (RADV GFX1201) »), le produit ailleurs (« RX 9070 XT »).
bool amd_matrix_cores(std::string_view gpu_name);
// La carte Intel a-t-elle des unités XMX que le backend Vulkan emploie (Alchemist, Xe2) ? Par le nom : la
// puce chez Mesa (« (DG2) », « (BMG …) », « (LNL) »), le produit ailleurs (« Arc A770 », « Arc B580 », « Arc
// 140V »). Les iGPU Xe-LPG (Meteor Lake, Arrow Lake) n'en ont pas pour le backend (device/family.cpp).
bool intel_matrix_cores(std::string_view gpu_name);
// Des unités matricielles que les réseaux emploient : sans elles, SPAN et GMFSS ne tiennent pas la lecture
// (auto_config.h : Machine::matrices).
constexpr bool matrix_units(const GpuFacts& gpu) {
  return gpu.tensor_cores || gpu.wmma || gpu.xmx;
}

core::SystemInfo system_of(const GpuFacts& gpu, core::Os os);
// P3.6 : le pilote NVIDIA que demande le module CUDA livré (CUDA 13), et la version lue du pilote (majeure,
// mineure) ; rien hors NVIDIA, sous NVK (version de Mesa, A37-11) ou sans version lisible.
inline constexpr int kCudaDriverMajor = 580;
std::optional<std::pair<int, int>> nvidia_driver(const GpuFacts& gpu);
// A37-08, B34-07 : le minimum de CUDA 13 avec sa mineure, d'après le tableau « minimum driver version » des
// notes de version de CUDA 13.0 : 580.65 sous Linux, 580.88 sous Windows (à revérifier avec un pilote 580.65
// à 580.87 sous Windows, que l'assistant refuse pour CUDA : ui/first_run.cpp).
#ifdef __linux__
inline constexpr std::pair<int, int> kCudaDriverMinimum{kCudaDriverMajor, 65};
#else
inline constexpr std::pair<int, int> kCudaDriverMinimum{kCudaDriverMajor, 88};
#endif

}  // namespace kirari::app::play
