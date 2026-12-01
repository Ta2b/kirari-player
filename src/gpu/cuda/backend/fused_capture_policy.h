// Pression des jetons d'un moteur dans les graphes composés : une place logique disponible ne
// garantit pas un contexte physique disponible. Pur, testé sans carte.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace kirari::gpu::cuda {

// Une boucle vivante plus large que la réserve ne chasse jamais ses clés à chaque tour. Ce seuil
// provisoire est en tirages du registre (non en secondes), à qualifier sur les clés réellement vues.
inline constexpr std::uint64_t kFusedCaptureStaleAfter = 64;
inline constexpr std::uint64_t kFusedCaptureSaturationRetry = 8;

struct CaptureVictim {
  std::size_t index = 0;
  std::uint64_t last_used = 0;
  bool holds_owner = false;
  bool retiring = false;
};

inline std::optional<std::size_t> oldest_stale_capture(std::span<const CaptureVictim> candidates,
                                                       std::uint64_t now) {
  const CaptureVictim* oldest = nullptr;
  for (const auto& candidate : candidates) {
    if (!candidate.holds_owner || candidate.retiring || now <= candidate.last_used ||
        now - candidate.last_used <= kFusedCaptureStaleAfter)
      continue;
    if (!oldest || candidate.last_used < oldest->last_used) oldest = &candidate;
  }
  if (!oldest) return std::nullopt;
  return oldest->index;
}

}  // namespace kirari::gpu::cuda
