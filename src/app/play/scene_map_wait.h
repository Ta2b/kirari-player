// Admission expérimentale d'une carte exacte à l'échéance de sa paire. Ce budget est un garde-fou
// prédictif de lecture, pas une garantie temps réel : le pilote et l'ordonnanceur hôte ne sont pas bornés.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "core/clock.h"
#include "core/frame.h"

namespace kirari::app::play {

inline constexpr int kSceneWaitMaxUs = 5'000;
inline constexpr std::int64_t kSceneWaitGuardUs = 1'000;

struct SceneWaitBudget {
  std::int64_t granted_us = 0;
  std::string_view reason = "désactivé";
};

// Réserver un span entier de source (les passes fixes peuvent coûter plus d'un instant synthétique),
// ou le service Rapide s'il est supérieur, puis le retard médian soumission→prêt et une marge fixe.
// Sans horloge courante, PTS, span ou mesure de retard, aucune attente de diagnostic en lecture/export.
inline SceneWaitBudget scene_wait_budget(std::int64_t requested_us, const ClockSnapshot& clock,
                                         std::uint32_t epoch, std::int64_t host_us, std::int64_t first_pts,
                                         std::int64_t source_span_us, std::int64_t latency_us,
                                         std::int64_t service_us = 0) {
  if (requested_us <= 0) return {};
  if (!clock.valid || clock.epoch != epoch || !std::isfinite(clock.rate) || clock.rate <= 0.0)
    return {.reason = "horloge absente/ancienne/arrêtée"};
  if (first_pts == kNoPts || source_span_us <= 0) return {.reason = "PTS/span inconnu"};
  if (latency_us <= 0) return {.reason = "retard non mesuré"};
  const long double rate = clock.rate;
  const long double slack =
      (static_cast<long double>(first_pts) - static_cast<long double>(clock.media_at(host_us))) / rate;
  const long double reserve =
      std::max(static_cast<long double>(source_span_us) / rate, static_cast<long double>(service_us)) +
      static_cast<long double>(latency_us) + kSceneWaitGuardUs;
  const long double room = slack - reserve;
  if (!(room >= 1.0L)) return {.reason = "réserve d'échéance"};
  return {.granted_us = static_cast<std::int64_t>(std::min(
              room, static_cast<long double>(std::min<std::int64_t>(requested_us, kSceneWaitMaxUs)))),
          .reason = "avance suffisante"};
}

}  // namespace kirari::app::play
