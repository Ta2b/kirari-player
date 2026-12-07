// Données que l'hôte prépare pour les noyaux : tables de poids du rééchantillonnage séparable et
// paramètres d'écran des fonctions de transfert, rendus par la référence (kernels/ref) : les noyaux ne les
// recalculent pas, et ils sont au bit près ceux des tests de parité.
#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "core/types.h"
#include "kernels/ref/transfer.h"
#include "kernels/spec/resample.h"

namespace kirari::gpu::vk {

// Table de dst sorties sur src entrées : start[i] premier indice source (avant le miroir),
// w[i × taps + j] poids normalisés. Même contenu, au bit près, que kernels/ref compute_weights.
struct WeightTable {
  std::uint32_t taps = 0;
  std::uint32_t src = 0;
  std::uint32_t dst = 0;
  std::vector<std::int32_t> start;
  std::vector<float> w;
};

// Refus : InputMismatch (dimensions hors de [1, kMaxDimension], Area qui agrandirait),
// FieldOutOfRange (décalage non fini ou hors de [−1, 1], Area décalé).
std::expected<WeightTable, Refusal> compute_weights(int src, int dst, double shift, kernels::Filter filter);

// Écrans HLG (pic Lw dans [400, 2000] cd/m²) et BT.1886 (blanc Lw > noir Lb ≥ 0) : ceux de la référence.
using HlgDisplay = kernels::ref::HlgDisplay;
using Bt1886Display = kernels::ref::Bt1886Display;
std::expected<HlgDisplay, Refusal> hlg_display(float peak_nits);                 // refus FieldOutOfRange
std::expected<Bt1886Display, Refusal> bt1886_display(float white, float black);  // refus FieldOutOfRange

}  // namespace kirari::gpu::vk
