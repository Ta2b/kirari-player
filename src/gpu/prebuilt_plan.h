// Contrat facultatif et versionné pour les plans TensorRT autorisés par le lecteur.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace kirari::gpu {

class Backend;
struct BackendInit;

// Même borne que le lecteur de plans TensorRT (8 Gio, au-delà des modèles livrés).
inline constexpr std::uint64_t kMaxPrebuiltPlanBytes = std::uint64_t{8} << 30U;

struct PrebuiltPlan {
  std::string name;            // nom de classe portable, calculé indépendamment par prepare
  std::filesystem::path path;  // chemin local du paquet qui porte le manifeste signé
  std::uint64_t size = 0;
  std::string sha256;
};

// Point d'entrée facultatif « kirari_backend_create_prebuilt_v1 », après les contrôles d'ABI habituels.
// Ces structures sont une vue valable jusqu'au retour de create : le module en garde une copie. L'absence
// du point d'entrée ne doit jamais autoriser un import. Toute évolution du contrat prend un nouveau suffixe.
using BackendCreatePrebuiltV1Fn = Backend* (*)(int, const BackendInit*, const PrebuiltPlan*,
                                               std::size_t) noexcept;

}  // namespace kirari::gpu
