// Essai de transport rigide local : candidat distinct de sa preuve, hors classes globales et plaque.
#pragma once
#include <optional>

#include "kernels/ref/scene_flow.h"
namespace kirari::kernels::ref {
struct SceneSecondaryHistory {
  SceneCamera camera;
  int flow_width = 0;
  int flow_height = 0;
  int divisor = 0;
  void clear() { *this = {}; }
};
struct SceneSecondaryCandidate {
  SceneCameraRequest request;
  int flow_width = 0;
  int flow_height = 0;
  int divisor = 0;
  bool tracked = false;
};
// Appeler clear à toute coupe, nouvelle époque, discontinuité ou erreur. La carte globale reste intacte.
// Sans historique, proposer une affine à partir des décalages résolus sous la caméra primaire ; ensuite,
// repartir du modèle propre pour conserver son identité lorsque les rôles primaire/secondaire changent.
std::optional<SceneSecondaryCandidate> scene_secondary_request(const SceneFlowTiles& tiles,
                                                               const SceneCamera& primary,
                                                               const SceneMotion& global,
                                                               SceneSecondaryHistory& history);
// Le résultat est un transport rigide vérifié sur deux paires, pas une identification sémantique du décor.
// La composition doit garder ses protections de contour/occlusion. Jamais de plaque ni de classes globales.
// L'orchestrateur doit associer refined au ticket EXACT de candidate ; aucun résultat tardif sur une autre
// paire.
std::optional<SceneDecorPlane> scene_secondary_verify(const SceneFlowTiles& tiles,
                                                      const SceneSecondaryCandidate& candidate,
                                                      const SceneCameraRefined& refined,
                                                      SceneSecondaryHistory& history);
}  // namespace kirari::kernels::ref
