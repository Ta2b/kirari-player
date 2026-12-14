// Les artefacts que build() vient de lire et de vérifier, repris par load() sans relecture (C45-07). La
// réserve est celle du module, pas d'une instance : le lecteur construit avec une instance (p.builder) et
// charge avec celle de la chaîne, et un moteur fusionné vérifie tous ses morceaux avant d'en charger un. Une
// réserve par instance et d'une seule place ne servait donc jamais dans le lecteur : chaque réseau était lu,
// désérialisé et vérifié deux fois par ouverture.
//
// Bornée en octets (la taille des fichiers) et dans le temps : une construction suivie d'aucun chargement
// (fenêtre fermée pendant l'ouverture) ne garde pas sa mémoire au-delà.
#pragma once

#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/net/artifact.h"

namespace kirari::gpu::vk::net {

class CheckedArtifacts {
 public:
  using Clock = std::chrono::steady_clock;

  struct Limits {
    std::size_t bytes = std::size_t{256}
                        << 20;  // plus que toute une chaîne (SPAN, RIFE, DistilDRBA, TemporalFix)
    Clock::duration age = std::chrono::minutes(10);
  };

  explicit CheckedArtifacts(Limits limits) : limits_(limits) {}
  CheckedArtifacts(const CheckedArtifacts&) = delete;
  CheckedArtifacts& operator=(const CheckedArtifacts&) = delete;
  CheckedArtifacts(CheckedArtifacts&&) = delete;
  CheckedArtifacts& operator=(CheckedArtifacts&&) = delete;
  ~CheckedArtifacts() = default;

  // La réserve du module.
  static CheckedArtifacts& shared();

  // Garde data, lu à path (bytes octets) et vérifié pour l'appareil device_key. Une entrée du même chemin et
  // du même appareil est remplacée ; les plus anciennes partent au-delà des bornes.
  void keep(std::filesystem::path path, std::string device_key, ArtifactData data, std::size_t bytes,
            Clock::time_point now = Clock::now());

  // L'artefact gardé pour path et device_key, retiré de la réserve ; rien sinon, et load() relit le fichier.
  std::optional<ArtifactData> take(const std::filesystem::path& path, std::string_view device_key,
                                   Clock::time_point now = Clock::now());

  std::size_t size() const;
  std::size_t bytes() const;

 private:
  struct Entry {
    std::filesystem::path path;
    std::string device_key;
    ArtifactData data;
    std::size_t bytes = 0;
    Clock::time_point kept;
  };

  void expire(Clock::time_point now);

  Limits limits_;
  mutable std::mutex mutex_;
  std::deque<Entry> entries_;  // de la plus ancienne à la plus récente
  std::size_t bytes_ = 0;
};

}  // namespace kirari::gpu::vk::net
