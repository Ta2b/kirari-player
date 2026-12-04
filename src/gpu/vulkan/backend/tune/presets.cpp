// Tables pré-réglées du moteur Vulkan (tune/presets.h), générées par tools/vk/presets_from_cache.py
// depuis le cache de l'autotuner d'un PC de référence : ne pas modifier à la main. Version des
// candidats : c13 ; abaissement : 18.
#include "gpu/vulkan/backend/tune/presets.h"

#include <array>
#include <span>

namespace kirari::gpu::vk::net {

std::span<const PresetTable> preset_tables() {
  static constexpr std::array<PresetTable, 0> kTables{};
  return kTables;
}

}  // namespace kirari::gpu::vk::net
