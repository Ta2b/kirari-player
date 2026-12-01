#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "core/gpu_device.h"

namespace kirari::bake::span_native {

inline constexpr std::size_t kRgbInputBytes = 3 * 1920 * 1080 * 2;
inline constexpr std::size_t kRgbOutputBytes = 3 * 3840 * 2160 * 2;

struct BufferRange {
  std::uintptr_t buffer;
  std::size_t offset;
  std::size_t bytes;
};

struct Point {
  std::uintptr_t semaphore;
  std::uint64_t value;
};

// Une paire de vues immuables, réutilisable tant que les tampons existent. Une seule file soumet
// toutes les passes. Éviter les appels concurrents sur les passes du même SharedSpan.
class SpanPass {
 public:
  ~SpanPass();
  SpanPass(const SpanPass&) = delete;
  SpanPass& operator=(const SpanPass&) = delete;

  // Soumet le graphe sans attente hôte. Dépendance et fin appartiennent au VkDevice emprunté.
  void submit(Point ready, Point done);
  // Attente bornée réservée au retrait de la passe ou à un contrôle. Les consommateurs aval
  // peuvent encore conserver la sortie après le retrait.
  bool drain();

 private:
  friend class SharedSpan;
  struct State;
  explicit SpanPass(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

class SharedSpan {
 public:
  // Le périphérique et ses callbacks de file doivent rester valides jusqu'à la fin des passes.
  // Le constructeur charge les poids immuables. À appeler hors de la boucle image.
  SharedSpan(const std::filesystem::path& package, const GpuDevice& render);
  ~SharedSpan();
  SharedSpan(const SharedSpan&) = delete;
  SharedSpan& operator=(const SharedSpan&) = delete;

  // RGB FP16 NCHW sans rembourrage, 1920×1080 vers 3840×2160. La durée de vie du VkBuffer,
  // des valeurs de timeline et des sémaphores appartient à l'appelant. Le producteur écrit l'entrée
  // avant ready, puis la garde intacte jusqu'à done. Aucun lecteur ne réutilise la sortie pendant
  // la passe. Joindre à ready le point de retrait de la sortie si le consommateur précédent la tient.
  std::unique_ptr<SpanPass> bind(BufferRange rgb_in, BufferRange rgb_out);

 private:
  friend class SpanPass;
  struct State;
  std::shared_ptr<State> state_;
};

}  // namespace kirari::bake::span_native
