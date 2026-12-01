// Reproduction CPU minimale du chemin planificateur réel : une première contradiction de décor ne doit
// pas laisser le couloir d'un acteur rapide aux calques, même si le modèle secondaire le revendique.
#include <cstdio>

#include "app/play/layer_plan.h"

using namespace kirari;
using namespace kirari::app::play;

int main() {
  kernels::SceneMotion scene;
  scene.camera = {1., 1., 0., 0., 0., 1.};
  scene.camera_fit = scene.camera_refined = true;
  scene.residual = .2;
  scene.tile_px = 8;
  scene.cols = 20;
  scene.rows = 8;
  scene.tiles.assign(160, {.kind = kernels::SceneClass::Background, .confidence = .9F});
  scene.secondary_decor.emplace();
  auto& plane = *scene.secondary_decor;
  plane.camera[0] = 3.;
  plane.residual = .1F;
  plane.decor.assign(160, 0);
  const auto index = [](int c, int r) { return static_cast<std::size_t>(r * 20 + c); };
  for (int r = 4; r < 8; ++r) {
    for (int c = 0; c < 20; ++c) {
      scene.tiles[index(c, r)].confidence = 0.F;
      plane.decor[index(c, r)] = 1;
    }
  }
  for (int r : {3, 4}) {
    auto& actor = scene.tiles[index(2, r)];
    actor.kind =
        kernels::SceneClass::Background;  // classe historique tenue, observation nouvelle contradictoire
    actor.confidence = kernels::scene::kContradicted;
    actor.changed = true;
    actor.dx = 80.F;
    plane.decor[index(2, r)] = 1;
  }
  bool borrowed = false;
  const auto plans = plan_layer_planes(scene, std::nullopt, 160, 64, borrowed);
  if (!plans.primary || !plans.secondary) return 2;  // ne pas gagner en éteignant les deux plans
  int primary = 0, secondary = 0;
  for (int r = 2; r <= 5; ++r) {
    for (int c = 1; c <= 13; ++c) {
      primary += plans.primary->decor[index(c, r)];
      secondary += plans.secondary->decor[index(c, r)];
    }
  }
  std::printf("couloir de 52 tuiles : primaire autorise %d, secondaire %d ; hors couloir %d/%d\n", primary,
              secondary, plans.primary->decor[index(7, 0)], plans.secondary->decor[index(7, 7)]);
  return (primary == 0 && secondary == 0 && plans.primary->decor[index(7, 0)] &&
          plans.secondary->decor[index(7, 7)])
             ? 0
             : 1;
}
