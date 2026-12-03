// Les crans des sommes des morceaux du GMFSS natif (docs/moteurs.md) : les trois lignes et la queue du
// GridNet de la fusion ; le FeatureNet et le MetricNet de la paire. Le mélange est fixé (gmfss_trial.cpp,
// sans chrono). En-tête sans CUDA : les tests sur hôte le lisent.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/gmfss/parts.h"

namespace kirari::gpu::cuda::gmfss_mix {

// Les crans d'un morceau, du plus rapide au plus juste : sommes f16 ; f16 et tête f32 ; mixtes ; f32. La
// tête : les couches qui écrivent une sortie du réseau (l'image de la fusion, les caractéristiques, la
// métrique) ; « f16 et tête f32 » n'est proposé qu'à un morceau qui en a une.
inline constexpr std::array<RifeNativePrecision, 4> kLadder{{
    {.body = ConvSums::kF16, .head = ConvSums::kF16},
    {.body = ConvSums::kF16, .head = ConvSums::kF32},
    {.body = ConvSums::kMixed, .head = ConvSums::kMixed},
    {.body = ConvSums::kF32, .head = ConvSums::kF32},
}};
inline constexpr std::array<const char*, 4> kLadderNames{"f16", "f16 et tête f32", "mixtes", "f32"};
inline constexpr int kF16 = 0;
inline constexpr int kHeadF32 = 1;
inline constexpr int kMixed = 2;
inline constexpr int kF32 = 3;

// Les formes ordinaires sont des indices locaux, pas des décisions exécutables de confiance.
std::string conv_hints_text(std::span<const GmfssConvTuned> shapes);
std::optional<std::vector<GmfssConvTuned>> parse_conv_hints(std::string_view text);

// Les sommes de chaque morceau pour des options.
std::vector<RifeNativePrecision> precisions(const std::vector<int>& options);
// « ligne 0 f16, ligne 1 mixtes, … » : le nom de chaque morceau et son cran.
std::string mix_name(const std::vector<std::string>& pieces, const std::vector<int>& options);

}  // namespace kirari::gpu::cuda::gmfss_mix
