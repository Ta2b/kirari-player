// Les compteurs GPU de Windows (PDH, ceux du Gestionnaire des tâches) : la charge et la mémoire vidéo d'une
// carte qui n'a pas NVML, AMD ou Intel. Ni horloge ni température : seul le SDK de chaque fabricant les
// donne. Les instances se nomment « pid_1234_luid_0x00000000_0x0000D1C8_phys_0_eng_0_engtype_3D » (GPU
// Engine) et « luid_0x00000000_0x0000D1C8_phys_0 » (GPU Adapter Memory) ; le LUID est celui que Vulkan
// donne de la carte (VkPhysicalDeviceIDProperties::deviceLUID).
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "app/play/player/gpu_telemetry.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

// --- Lectures pures ---

// Un relevé d'une instance de compteur : son nom et sa valeur.
struct CounterValue {
  std::string name;
  double value = 0.0;
};

// Le LUID tel que PDH l'écrit dans ses instances : « luid_0x00000000_0x0000d1c8 » (partie haute, puis basse,
// en minuscules ; la comparaison ignore la casse).
std::string pdh_luid_text(const DeviceLuid& luid);

// La charge de la carte, comme le Gestionnaire des tâches : par moteur (luid, phys, eng), la somme des
// processus ; puis le moteur le plus chargé, borné à 100 %. 0 sans instance de cette carte.
unsigned engine_percent(std::span<const CounterValue> engines, std::string_view luid_text);

// La somme des instances de cette carte (octets de GPU Adapter Memory), en Mio.
unsigned adapter_mib(std::span<const CounterValue> memory, std::string_view luid_text);

// --- Relevé (Windows) ---

// Rien hors Windows, ou si PDH refuse ses compteurs.
class WindowsGpuCounters {
 public:
  static std::unique_ptr<WindowsGpuCounters> open(const DeviceLuid& luid);
  ~WindowsGpuCounters();
  WindowsGpuCounters(const WindowsGpuCounters&) = delete;
  WindowsGpuCounters& operator=(const WindowsGpuCounters&) = delete;

  // La charge et la mémoire vidéo ; les autres champs restent à 0 (inconnus).
  std::optional<GpuSample> sample();

 private:
  struct Impl;
  explicit WindowsGpuCounters(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::app::play
