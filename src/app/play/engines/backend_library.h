// Une bibliothèque de backend chargée à l'exécution (dlopen, LoadLibraryExW), ses points d'entrée vérifiés
// (check_backend_abi), et les instances qu'elle crée.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include "core/dynamic_library.h"
#include "core/types.h"
#include "gpu/backend.h"

namespace kirari::app::play {

class BackendLibrary {
 public:
  // Le premier fichier présent de candidates. Refus : aucun (LibraryUnavailable), symbole
  // absent, ABI ou empreinte différentes (AbiMismatch).
  static std::expected<std::shared_ptr<BackendLibrary>, Refusal> open(
      std::span<const std::filesystem::path> candidates);
  ~BackendLibrary();
  BackendLibrary(const BackendLibrary&) = delete;
  BackendLibrary& operator=(const BackendLibrary&) = delete;

  const std::filesystem::path& path() const { return path_; }
  // Les candidats écartés avant celui-ci par choose, avec leur raison (une ligne chacun), vide sinon.
  const std::string& passed_over() const { return passed_over_; }
  // Le code du premier refus de passed_over (le moteur préféré, essayé d'abord) : C31-04, la page Moteurs dit
  // « mettre à jour le pilote » pour SdkRejected.
  std::optional<RefusalCode> passed_over_code() const { return passed_over_code_; }
  // Le fichier a changé depuis l'ouverture (moteur réinstallé ou mis à jour) : il faut la rouvrir, une fois
  // celle-ci relâchée, pour charger le nouveau.
  bool replaced_on_disk() const;

  struct Destroy {
    gpu::BackendDestroyFn destroy = nullptr;
    std::shared_ptr<BackendLibrary> library;  // la bibliothèque survit à ses instances
    void operator()(gpu::Backend* backend) const;
  };
  using Instance = std::unique_ptr<gpu::Backend, Destroy>;

  // Le premier backend de candidates qui accepte l'appareil de rendu de init : TensorRT sur une
  // carte NVIDIA, Vulkan ailleurs (AMD, Intel). Chaque candidat est ouvert puis essayé par une
  // instance aussitôt détruite ; un candidat absent, d'une autre ABI ou qui refuse l'appareil
  // laisse sa place au suivant. Refus : LibraryUnavailable, avec la raison de chaque candidat.
  static std::expected<std::shared_ptr<BackendLibrary>, Refusal> choose(
      std::span<const std::filesystem::path> candidates, const gpu::BackendInit& init,
      const std::filesystem::path& update_state = {});

  // Garde library ouverte jusqu'au prochain choose (P2.12) : open du même fichier, inchangé, la rend au lieu
  // de recharger TensorRT (plusieurs secondes sous Windows) entre la vérification de version et le choix.
  static void keep_open(std::shared_ptr<BackendLibrary> library);

  // Une instance de plus, pour un seul thread. Refus : celui du backend.
  static std::expected<Instance, Refusal> create(const std::shared_ptr<BackendLibrary>& library,
                                                 const gpu::BackendInit& init);

 private:
  BackendLibrary() = default;
  std::optional<DynamicLibrary> handle_;
  std::filesystem::path path_;
  std::string passed_over_;
  std::optional<RefusalCode> passed_over_code_;
  std::filesystem::file_time_type stamp_{};
  std::uintmax_t size_ = 0;  // la taille du fichier à l'ouverture, avec stamp_ (C21-03)
  gpu::BackendCreateFn create_ = nullptr;
  gpu::BackendDestroyFn destroy_ = nullptr;
  // Le fichier des révocations du lecteur choisi. Relu pour chaque nouvelle instance, pas pour chaque plan.
  std::mutex prebuilt_mutex_;
  std::filesystem::path prebuilt_update_state_;
};

}  // namespace kirari::app::play
