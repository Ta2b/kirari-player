// Le choix déduit d'une couche sans mesure ni table (tune/deduced.h).
#include "gpu/vulkan/backend/tune/deduced.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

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

}  // namespace kirari::gpu::vk::net
