// Heure Unix de l'hôte, sur l'horloge murale : les dates écrites dans un fichier ou envoyées au réseau
// (relance, jetons des listes, vérification des mises à jour, temps restant de Discord). Une durée se mesure
// sur host_now_us (core/clock.h), que l'horloge murale peut faire reculer.
// Fait partie de core_types : aucune dépendance hors bibliothèque standard.
#pragma once

#include <chrono>
#include <cstdint>

namespace kirari::core {

inline std::int64_t unix_now_s() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

inline std::int64_t unix_now_ms() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

}  // namespace kirari::core
