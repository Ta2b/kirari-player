// Le choix déduit d'une couche sans mesure ni table (tune/deduced.h).
#include "gpu/vulkan/backend/tune/deduced.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/tune/presets.h"

namespace kirari::gpu::vk::net {

namespace {

const KernelChoice* find(std::span<const KernelChoice> candidates, std::string_view variant,
                         std::span<const std::uint32_t> tuning) {
  const auto it = std::ranges::find_if(candidates, [&](const KernelChoice& c) {
    return c.variant == variant && std::ranges::equal(c.tuning, tuning);
  });
  return it == candidates.end() ? nullptr : &*it;
}

}  // namespace

const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates) {
  const KernelChoice& first = candidates.front();
  if (target.matrix_first && matrix_variant(first)) return first;
  // Winograd F(2×2, 3×3) : ses candidats n'existent que pour une conv 3 × 3 qui s'y prête et sans unités
  // matricielles (lower_conv.cpp) ; un quad, 64 invocations, la taille de sous-groupe du pilote.
  const std::array<std::uint32_t, 2> wino{1, 64};
  if (const KernelChoice* c = find(candidates, "winograd_f16p", wino)) return *c;
  if (const KernelChoice* c = find(candidates, "winograd", wino)) return *c;
  // Le direct en fp16 empaqueté, aux quads du défaut (premier direct), deux pixels par invocation.
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  if (direct != candidates.end() && !direct->tuning.empty()) {
    const std::array<std::uint32_t, 3> two{direct->tuning[0], 64, 2};
    if (const KernelChoice* c = find(candidates, "direct_f16p", two)) return *c;
    const std::array<std::uint32_t, 2> one{direct->tuning[0], 64};
    if (const KernelChoice* c = find(candidates, "direct_f16p", one)) return *c;
  }
  return first;
}

bool cn_wino_choice(const KernelChoice& choice) {
  const std::string_view v = choice.variant;
  return v.starts_with('c') && (v.ends_with("_wino") || v.ends_with("_wino_f32"));
}

// chosen rendu tel quel quand rien ne le remplace : chaque appelant passe un rang de table ou un candidat,
// jamais un temporaire.
// NOLINTBEGIN(bugprone-return-const-ref-from-parameter)
const KernelChoice& trial_choice(const Target& target, const KernelChoice& chosen,
                                 std::span<const KernelChoice> candidates, std::uint64_t pixels) {
  // À 64 canaux, cN_wino perd contre le coopmat de la table sur une grande grille (SPAN b8f64 en 1080p, +33 %
  // sur RTX 4070 Ti) : le choix reste. Sur une petite, où coopmat n'occupe pas la carte, c64_wino_f32 gagne
  // (RIFE 4.25, bloc 3, 64 canaux à 136 × 240 : 0,051 ms contre 0,086 en coopmat_tb, profil par dispatch, RTX
  // 4070 Ti, 12 décembre 2026).
  const bool small_grid = pixels != 0 && pixels <= detail::kMatrixSplitMaxPixels;
  if (target.wino_cn) {
    const auto it = std::ranges::find_if(candidates, [small_grid](const KernelChoice& c) {
      return cn_wino_choice(c) && (small_grid || !c.variant.starts_with("c64_"));
    });
    if (it != candidates.end()) return *it;
  }
  const bool coopmat = chosen.variant == "coopmat" || chosen.variant == "coopmat_acc16";
  // Huitième réglage à 1 : déjà par tuiles ; septième au-delà de 1 : découpe de K, sans jumeau par tuiles.
  if (!target.tile_weights || !coopmat || (chosen.tuning.size() > 7 && chosen.tuning[7] != 0) ||
      (chosen.tuning.size() > 6 && chosen.tuning[6] > 1))
    return chosen;
  KernelChoice twin = chosen;
  twin.tuning.resize(8, 0);
  twin.tuning[6] = 1;
  twin.tuning[7] = 1;
  const auto it = std::ranges::find(candidates, twin);
  return it == candidates.end() ? chosen : *it;
}
// NOLINTEND(bugprone-return-const-ref-from-parameter)

std::vector<KernelChoice> with_trials(const Target& target, std::span<const KernelChoice> ranks,
                                      std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out;
  for (const KernelChoice& rank : ranks) {
    for (const KernelChoice* c : {&trial_choice(target, rank, candidates), &rank})
      if (!std::ranges::contains(out, *c)) out.push_back(*c);
  }
  return out;
}

}  // namespace kirari::gpu::vk::net
