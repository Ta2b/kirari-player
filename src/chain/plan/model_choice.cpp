// Le choix des modèles SPAN et RIFE d'une lecture ; le contrat est dans model_choice.h.
#include "chain/plan/model_choice.h"

#include <algorithm>
#include <string_view>
#include <system_error>

#include "core/utf8_path.h"

namespace kirari::app::play {

std::span<const std::string_view> rife_preference(const GpuFacts& gpu) {
  if ((gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores) || (gpu.vendor == GpuVendor::Amd && gpu.wmma))
    return kRifeForRtx;
  return kRifeForOthers;
}

std::vector<RifeEntry> rife_menu(const std::vector<std::string>& available) {
  std::vector<RifeEntry> menu;
  menu.reserve(kRifeCatalogue.size());
  for (const std::string_view file : kRifeCatalogue)
    menu.push_back({.file = std::string(file), .present = std::ranges::contains(available, file)});
  return menu;
}

std::filesystem::path tier_variant(const std::filesystem::path& model, PrecisionTier tier) {
  // Le cran FP8 des réseaux de mouvement est retiré (ADR 0018) : Performance charge le graphe livré.
  if (tier != PrecisionTier::Quality) return model;
  // Par path et non par string : un nom Unicode ne passe pas par la page de code sous Windows.
  std::filesystem::path name = model.stem();
  name += "_fp32";
  name += model.extension();
  std::filesystem::path variant = model;
  variant.replace_filename(name);
  std::error_code error;
  return std::filesystem::is_regular_file(variant, error) ? variant : model;
}

PrecisionTier model_tier(const std::optional<std::filesystem::path>& model) {
  if (!model) return PrecisionTier::Balanced;
  const std::string stem = core::to_utf8(model->stem());
  return stem.ends_with("_fp32") ? PrecisionTier::Quality : PrecisionTier::Balanced;
}

TierSupport sibling_tiers(const std::filesystem::path& model) {
  return TierSupport{.quality = tier_variant(model, PrecisionTier::Quality) != model};
}

}  // namespace kirari::app::play
