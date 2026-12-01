#include "app/play/layer_plan.h"

#include <limits>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "app/play/chain_setup.h"
#include "app/play/layer_stage.h"
#include "app/play/settings.h"
#include "doubles.h"
#include "kernels/ref/layers.h"
#include "upscale_rig.h"

using namespace kirari;
using namespace kirari::app::play;
using Catch::Matchers::WithinAbs;
using kirari::kernels::SceneClass;
using kirari::kernels::SceneMotion;

namespace {

// Une carte de 64 × 36 pixels de travail en tuiles de 8 (8 × 5 tuiles, la dernière ligne tronquée), toute en
// décor sûr, caméra de dx pixels vers la droite.
SceneMotion pan(double dx) {
  SceneMotion s;
  s.camera = {dx, 1.0, 0.0, 0.0, 0.0, 1.0};
  s.camera_fit = true;
  s.camera_refined = true;
  s.residual = 0.2;
  s.tile_px = 8;
  s.cols = 8;
  s.rows = 5;
  s.tiles.assign(40, {.kind = SceneClass::Background, .confidence = 0.9F});
  return s;
}

}  // namespace

// Un seul test pour les décisions : la carte absente ou douteuse ne change rien, l'érosion autour d'un
// dessin, la grille portée à la sortie, la plaque qui suit la caméra et se renouvelle.
TEST_CASE("calques : décisions d'une paire et suivi de la plaque", "[layers]") {
  // Sans carte, ou carte douteuse : pas de calques, pour une raison nommée.
  CHECK(plan_layers(std::nullopt, 64, 36).error() == LayerSkip::NoMap);
  SceneMotion cut = pan(4.0);
  cut.cut_likely = true;
  CHECK(plan_layers(cut, 64, 36).error() == LayerSkip::Cut);
  SceneMotion loose = pan(4.0);
  loose.residual = 0.8;
  CHECK(plan_layers(loose, 64, 36).error() == LayerSkip::Residual);
  SceneMotion unfit = pan(4.0);
  unfit.camera_fit = false;
  CHECK(plan_layers(unfit, 64, 36).error() == LayerSkip::NoCamera);
  SceneMotion raw = pan(4.0);
  raw.camera_refined = false;  // caméra de NVOF seule : son cisaillement sur les panoramiques lents
  CHECK(plan_layers(raw, 64, 36).error() == LayerSkip::Unrefined);
  // Un zoom de 2 % autour du coin : la caméra passe des centres continus aux indices, M(x + ½) − ½.
  SceneMotion zoom = pan(0.0);
  zoom.camera = {0.0, 1.02, 0.0, 0.0, 0.0, 1.02};
  const auto zoomed = plan_layers(zoom, 64, 36);
  REQUIRE(zoomed);
  CHECK_THAT(zoomed->camera[0], WithinAbs(0.01, 1e-12));
  CHECK_THAT(zoomed->camera[1], WithinAbs(1.02, 1e-12));
  SceneMotion crowd = pan(4.0);
  for (auto& tile : crowd.tiles) tile.kind = SceneClass::Drawing;
  CHECK(plan_layers(crowd, 64, 36).error() == LayerSkip::FewTiles);
  for (const auto skip : {LayerSkip::NoMap, LayerSkip::Unrefined, LayerSkip::Grid})
    CHECK_FALSE(name(skip).empty());

  // Un dessin en (3, 2) : lui et ses huit voisines gardent RIFE ; un aplat qui ne change pas reste décor.
  SceneMotion scene = pan(4.0);
  scene.tiles[2 * 8 + 3].kind = SceneClass::Drawing;
  scene.tiles[0].kind = SceneClass::Uncertain;
  const auto layers = plan_layers(scene, 64, 36);
  REQUIRE(layers);
  CHECK(layers->decor[2 * 8 + 3] == 0);
  CHECK(layers->decor[1 * 8 + 2] == 0);
  CHECK(layers->decor[3 * 8 + 4] == 0);
  CHECK(layers->decor[2 * 8 + 5] == 1);
  CHECK(layers->decor[0] == 1);
  CHECK_THAT(layers->share, WithinAbs(31.0 / 40.0, 1e-12));
  scene.roundtrip.emplace();
  scene.roundtrip->tiles.resize(scene.tiles.size());
  scene.roundtrip->tiles[2 * 8 + 5].photo_b = 2;  // à côté du bord que la carte protège déjà
  scene.roundtrip->tiles[0].photo_b = 16;         // loin du dessin, le doute seul ne suffit pas
  const auto measured = plan_layers(scene, 64, 36);
  REQUIRE(measured);
  CHECK(measured->roundtrip_edges == 1);
  CHECK(measured->roundtrip_camera_edges == 0);
  scene.camera[0] = 8.0;  // le centre de la tuile b revient dans la précédente en a
  scene.roundtrip_photo_edge_a.resize(scene.tiles.size());
  scene.roundtrip_photo_edge_a[2 * 8 + 5] = 1;
  // Le contrôle sous la caméra est ancré en a, pas dans la tuile b qui porte le retour.
  CHECK(plan_layers(scene, 64, 36)->roundtrip_camera_edges == 0);
  scene.roundtrip_photo_edge_a[2 * 8 + 4] = 1;
  scene.roundtrip_photo_edge_a[0] = 1;
  const auto corroborated = plan_layers(scene, 64, 36);
  REQUIRE(corroborated);
  CHECK(corroborated->roundtrip_camera_edges == 1);
  CHECK(corroborated->decor == layers->decor);
  const auto guarded = plan_layers(scene, 64, 36, true);
  REQUIRE(guarded);
  auto expected_tiles = layers->decor;
  expected_tiles[2 * 8 + 5] = 0;
  CHECK(guarded->decor == expected_tiles);
  CHECK(guarded->roundtrip_protected == 1);
  // Un affinage en retard ne désactive pas la garde demandée : même masque avec la caméra voisine.
  auto late_guard = scene;
  late_guard.camera_refined = false;
  const NeighbourCamera guard_camera{.camera = scene.camera, .residual = scene.residual};
  bool borrowed_guard = false;
  const auto guarded_neighbour = plan_with_neighbour(late_guard, guard_camera, 64, 36, borrowed_guard, true);
  REQUIRE(guarded_neighbour);
  CHECK(borrowed_guard);
  CHECK(guarded_neighbour->decor == guarded->decor);
  CHECK(guarded_neighbour->roundtrip_protected == 1);
  const auto measured_neighbour =
      plan_with_neighbour(late_guard, guard_camera, 64, 36, borrowed_guard, false);
  REQUIRE(measured_neighbour);
  CHECK(measured_neighbour->decor == measured->decor);
  CHECK(measured_neighbour->roundtrip_protected == 0);
  scene.roundtrip_photo_edge_a.pop_back();
  CHECK(plan_layers(scene, 64, 36)->roundtrip_camera_edges == 0);
  CHECK(plan_layers(scene, 64, 36, true)->decor == layers->decor);
  CHECK(measured->decor == layers->decor);  // ici, le retour mesure les candidats uniquement

  // Un personnage rapide : cinq tuiles vers la droite d'une image à l'autre, tout son chemin garde RIFE.
  SceneMotion fast = pan(4.0);
  fast.tiles[2 * 8].kind = SceneClass::Drawing;
  fast.tiles[2 * 8].dx = 40.0F;
  const auto swept = plan_layers(fast, 64, 36);
  REQUIRE(swept);
  CHECK(swept->decor[1 * 8 + 3] == 0);
  CHECK(swept->decor[3 * 8 + 6] == 0);
  CHECK(swept->decor[2 * 8 + 7] == 1);
  CHECK(swept->decor[0] == 1);
  // Une tuile dessin sans vecteur (déplacement non fini) : seule sa zone proche garde RIFE.
  SceneMotion lost = pan(4.0);
  lost.tiles[2 * 8 + 3].kind = SceneClass::Drawing;
  lost.tiles[2 * 8 + 3].dx = std::numeric_limits<float>::quiet_NaN();
  const auto near = plan_layers(lost, 64, 36);
  REQUIRE(near);
  CHECK(near->decor == layers->decor);  // la même zone que le dessin immobile plus haut

  // Sortie ×2 : tuiles de 16, déplacements de ±4 pixels de sortie à t = ½ (8 de caméra en sortie).
  const kirari::kernels::LayerGrid grid = layer_grid(*layers, 128, 72);
  CHECK(grid.tile_w == 16.0F);
  CHECK_FALSE(grid.get(3, 2));
  CHECK(grid.get(5, 2));
  const auto params = pair_params(*layers, 128, 72, 0.5, false);
  REQUIRE(params);
  CHECK(params->count == 2);
  CHECK_THAT(params->sources[0].shift[0], WithinAbs(-4.0, 1e-5));
  CHECK_THAT(params->sources[1].shift[0], WithinAbs(4.0, 1e-5));
  CHECK_THAT(params->sources[1].weight, WithinAbs(0.5, 1e-7));

  // Plaque : la première paire sûre fait la clé ; les suivantes s'en servent au mouvement cumulé ; quand la
  // clé ne couvre plus les trois quarts de l'image, une nouvelle clé ; une paire sans caméra coupe tout.
  PlateTrack track;
  const auto step4 = plan_layers(pan(4.0), 64, 36);
  CHECK(track.step(step4, true).action == PlateAction::Refresh);
  const PlateStep used = track.step(step4, true);
  CHECK(used.action == PlateAction::Use);
  CHECK_THAT(used.key_to_b[0], WithinAbs(4.0, 1e-12));
  CHECK(track.step(step4, true).action == PlateAction::Use);  // 8 pixels sur 64 : la clé couvre encore
  CHECK(track.step(step4, true).action == PlateAction::Use);  // 12
  CHECK(track.step(step4, true).action == PlateAction::Use);  // 16 : un quart, encore couvert
  CHECK(track.step(step4, true).action == PlateAction::Refresh);
  CHECK(track.step(plan_layers(std::nullopt, 64, 36), true).action == PlateAction::None);
  CHECK(track.step(step4, true).action == PlateAction::Refresh);
  CHECK(track.step(step4, false).action == PlateAction::Refresh);  // saut ou coupe : nouvelle clé
  CHECK_THAT(plate_cover(kirari::kernels::kIdentityAffine, 64, 36), WithinAbs(1.0, 1e-12));
  const auto plate = plate_params(track.key(), *step4, {8.0, 1.0, 0.0, 0.0, 0.0, 1.0}, 128, 72, false);
  REQUIRE(plate);
  CHECK(plate->count == 1);
  CHECK(plate->source_grid.cols == 8);
  CHECK_THAT(plate->sources[0].shift[0], WithinAbs(-16.0, 1e-5));

  // La chaîne : en lecture, avec la carte ; les calques avec RIFE mouvement seul ; rien à l'export.
  ChainEngines c;
  c.layers = true;
  const test::FakeClock clock;
  CHECK_FALSE(layer_setup(c, &clock).layers);  // sans --scene-map
  c.scene_map = true;
  CHECK_FALSE(layer_setup(c, &clock).layers);  // sans RIFE mouvement
  CHECK_FALSE(layer_setup(c, nullptr).layers);

  // play.toml : un ancien fichier sans les clés prend calques et plaque (allumés par défaut) ; un fichier qui
  // les a éteints les garde éteints.
  const auto old = parse_settings("[interpolation]\nsmooth_drawings = true\n");
  REQUIRE(old);
  CHECK(old->layers);
  CHECK(old->background_plate);
  PlaySettings off;
  off.layers = false;
  off.background_plate = false;
  const auto kept = parse_settings(format_settings(off));
  REQUIRE(kept);
  CHECK_FALSE(kept->layers);
  CHECK_FALSE(kept->background_plate);
}

TEST_CASE("plaque : mouvements cumulés et durée de vie de la clé", "[layers]") {
  auto still = plan_layers(pan(0.0), 64, 36);
  REQUIRE(still);
  PlateTrack track;
  REQUIRE(track.step(still, true).action == PlateAction::Refresh);

  auto translated = *still;
  translated.camera[0] = 1.0;
  REQUIRE(track.step(translated, true).action == PlateAction::Use);
  // Une rotation autour du centre après la translation : l'ordre est R ∘ T, pas T ∘ R.
  auto rotated = *still;
  constexpr double angle = 0.01;
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  rotated.camera = {31.5 * (1.0 - c) + 17.5 * s, c, -s, 17.5 * (1.0 - c) - 31.5 * s, s, c};
  const auto moved = track.step(rotated, true);
  REQUIRE(moved.action == PlateAction::Use);
  CHECK_THAT(moved.key_to_b[0], WithinAbs(rotated.camera[0] + c, 1e-12));
  CHECK_THAT(moved.key_to_b[3], WithinAbs(rotated.camera[3] + s, 1e-12));
  const auto params = plate_params(track.key(), rotated, moved.key_to_b, 128, 72, true);
  REQUIRE(params);
  auto back = kernels::kIdentityAffine;
  for (std::size_t i = 0; i < back.size(); ++i) back[i] += params->sources[0].shift[i];
  const auto identity = kernels::compose(kernels::to_output(moved.key_to_b, 64, 36, 128, 72), back);
  for (std::size_t i = 0; i < identity.size(); ++i)
    CHECK_THAT(identity[i], WithinAbs(kernels::kIdentityAffine[i], 1e-6));

  // La grille de la clé reste celle de sa capture, même si un dessin apparaît ensuite dans b.
  auto drawing = *still;
  drawing.decor[0] = 0;
  REQUIRE(track.step(drawing, true).action == PlateAction::Use);
  CHECK(track.key().decor[0] == 1);
  REQUIRE(track.step(std::unexpected(LayerSkip::NoMap), true).action == PlateAction::None);
  REQUIRE(track.step(drawing, true).action == PlateAction::Refresh);
  CHECK(track.key().decor[0] == 0);

  // Une caméra sûre redevenue disponible repart d'une clé, sans reprendre un mouvement perdu.
  REQUIRE(track.step(still, false).action == PlateAction::Refresh);
  for (std::uint32_t age = 1; age <= kPlateMaxAge; ++age)
    REQUIRE(track.step(still, true).action == PlateAction::Use);
  CHECK(track.step(still, true).action == PlateAction::Refresh);
  auto zoomed = *still;
  zoomed.camera = {0.0, 1.02, 0.0, 0.0, 0.0, 1.02};
  CHECK(track.step(zoomed, true).action == PlateAction::Refresh);
}

TEST_CASE("plaque : une carte manquante change la clé des paires suivantes sans emprunter sa géométrie",
          "[layers]") {
  const auto camera = plan_layers(pan(1.0), 64, 36);
  REQUIRE(camera);
  PlateTrack continuous, late;
  REQUIRE(continuous.step(camera, true).action == PlateAction::Refresh);
  REQUIRE(late.step(camera, true).action == PlateAction::Refresh);
  REQUIRE(continuous.step(camera, true).action == PlateAction::Use);
  CHECK(late.step(plan_layers(std::nullopt, 64, 36), true).action == PlateAction::None);
  const auto a = continuous.step(camera, true);
  const auto b = late.step(camera, true);
  CHECK(a.action == PlateAction::Use);
  CHECK_THAT(a.key_to_b[0], WithinAbs(2.0, 1e-12));
  CHECK(b.action == PlateAction::Refresh);  // nouvelle clé b, pas un pont inventé sur la paire perdue
  const auto a_next = continuous.step(camera, true);
  const auto b_next = late.step(camera, true);
  CHECK(a_next.action == PlateAction::Use);
  CHECK(b_next.action == PlateAction::Use);
  CHECK_THAT(a_next.key_to_b[0], WithinAbs(3.0, 1e-12));
  CHECK_THAT(b_next.key_to_b[0], WithinAbs(1.0, 1e-12));
}

// L'affinage en retard : la caméra lk d'une des deux paires d'avant, si elle s'accorde à un demi-pixel près
// avec celle de NVOF ; la plaque, sortie de SPAN de la clé, en lecture avec la carte.
TEST_CASE("calques : caméra voisine, plaque sans second SPAN", "[layers]") {
  SceneMotion late = pan(4.0);
  late.camera_refined = false;
  late.residual = 0.9;  // résidu des vecteurs de NVOF, pas celui de l'image
  const NeighbourCamera near{.camera = {4.3, 1.0, 0.0, 0.1, 0.0, 1.0}, .residual = 0.2};
  const auto borrowed = with_neighbour(late, near, 64, 36);
  REQUIRE(borrowed);
  CHECK(borrowed->camera_refined);
  CHECK(borrowed->camera[0] == 4.3);
  CHECK(borrowed->residual == 0.2);
  // Trop loin de NVOF (0,6 pixel), une voisine qui s'écarte de son modèle, une paire déjà affinée ou coupée.
  CHECK_FALSE(with_neighbour(late, {.camera = {4.6, 1.0, 0.0, 0.0, 0.0, 1.0}, .residual = 0.2}, 64, 36));
  CHECK_FALSE(with_neighbour(late, {.camera = near.camera, .residual = 0.7}, 64, 36));
  CHECK_FALSE(with_neighbour(pan(4.0), near, 64, 36));
  SceneMotion late_cut = late;
  late_cut.cut_likely = true;
  CHECK_FALSE(with_neighbour(late_cut, near, 64, 36));
  // Un cisaillement de NVOF : 0,02 par pixel, 0,7 pixel au bas de l'image ; le centre seul ne suffit pas.
  SceneMotion sheared = late;
  sheared.camera = {4.3, 1.0, 0.02, 0.0, 0.0, 1.0};
  CHECK_FALSE(with_neighbour(sheared, near, 64, 36));

  bool took = false;
  CHECK(plan_with_neighbour(late, near, 64, 36, took));
  CHECK(took);
  CHECK(plan_with_neighbour(late, std::nullopt, 64, 36, took).error() == LayerSkip::Unrefined);
  CHECK_FALSE(took);
  CHECK(plan_with_neighbour(pan(4.0), near, 64, 36, took));
  CHECK_FALSE(took);  // sa propre caméra lk

  // Les voisines : une ou deux paires d'avant, jamais la paire elle-même ni plus vieille.
  NeighbourCameras neighbours;
  neighbours.next();
  CHECK_FALSE(neighbours.for_pair());
  neighbours.seen(near);
  CHECK_FALSE(neighbours.for_pair());  // la paire elle-même
  neighbours.next();
  CHECK(neighbours.for_pair());
  neighbours.next();
  CHECK(neighbours.for_pair());
  neighbours.next();
  CHECK_FALSE(neighbours.for_pair());
  CHECK(refined_camera(pan(4.0)));
  CHECK_FALSE(refined_camera(late));
  neighbours.forget();
  CHECK_FALSE(neighbours.for_pair());

  // La plaque : la sortie de SPAN de la clé, en lecture avec la carte seulement.
  ChainEngines c;
  c.scene_map = true;
  c.plate = true;
  const test::FakeClock clock;
  CHECK(layer_setup(c, &clock).plate_on());
  CHECK_FALSE(layer_setup(c, nullptr).plate_on());
}

TEST_CASE("calques : la plaque écrit uniquement une copie de présentation de SPAN", "[layers][app]") {
  test::FakeBackend backend;
  const LayerSetup setup{.plate = true};
  const gpu::Shape work{.dims = {1, 3, 36, 64}};
  const gpu::Shape out{.dims = {1, 3, 72, 128}};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, work, out, true));
  auto spanned = backend.alloc_tensor(gpu::TensorType::F16, out);
  REQUIRE(spanned);
  const auto& source = (*spanned)->tensor();
  const auto display = [&] { return stage.source_for_presentation(backend, setup, source, true).handle; };
  const PairFacts facts{.same_epoch = true, .scene = pan(2.0)};
  stage.arrive(facts, setup, false, false);  // la clé
  REQUIRE(stage.after_span(backend, setup, source));
  CHECK(display() == source.handle);
  CHECK(backend.count("resample") == 1U);
  CHECK(backend.count("compose_layers") == 0U);
  stage.arrive(facts, setup, false, false);  // b reprend son décor de la clé, à deux pixels
  CHECK(display() == source.handle);         // pas d'écriture SPAN de b : aucune ancienne présentation
  REQUIRE(stage.after_span(backend, setup, source));
  CHECK(display() != source.handle);
  CHECK(display() != source.handle);  // un second slot de cette source reprend la même présentation
  CHECK(backend.count("compose_layers") == 1U);
  CHECK(backend.count("resample") == 2U);
  stage.arrive(facts, setup, false, false);
  REQUIRE(stage.after_span(backend, setup, source));
  stage.suppress_plate_for_grade();
  CHECK(display() == source.handle);  // ne pas présenter un SPAN de la source précédente sous le grade
  stage.arrive(PairFacts{.same_epoch = true}, setup, false, false);
  CHECK(display() == source.handle);
  CHECK(backend.count("compose_layers") == 1U);
}

TEST_CASE("calques : l'étage consomme la caméra précédente relue tard sans franchir les ruptures",
          "[layers][app]") {
  test::FakeBackend backend;
  const LayerSetup setup{.layers = true};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, {.dims = {1, 3, 36, 64}}, {.dims = {1, 3, 72, 128}}, false));
  auto scene = pan(2.0);
  scene.camera_refined = false;
  PairFacts facts{.same_epoch = true, .scene = scene};
  const NeighbourCamera late{.camera = scene.camera, .residual = 0.2};
  stage.arrive(facts, setup, false, false);
  CHECK_FALSE(stage.pair_active());
  stage.arrive(facts, setup, false, false, late);
  CHECK(stage.pair_active());

  stage.forget();
  auto disagree = late;
  disagree.camera[0] += 1.0;
  stage.arrive(facts, setup, false, false, disagree);
  CHECK_FALSE(stage.pair_active());
  stage.forget();
  auto loose = late;
  loose.residual = 0.8;
  stage.arrive(facts, setup, false, false, loose);
  CHECK_FALSE(stage.pair_active());

  facts.same_epoch = false;
  stage.arrive(facts, setup, false, false, late);
  CHECK_FALSE(stage.pair_active());
  facts.same_epoch = true;
  stage.arrive(facts, setup, false, false);
  CHECK_FALSE(stage.pair_active());
  stage.arrive(facts, setup, true, false, late);
  CHECK_FALSE(stage.pair_active());
  stage.arrive(facts, setup, false, false);
  CHECK_FALSE(stage.pair_active());

  facts.scene->cut_likely = true;
  stage.arrive(facts, setup, false, false, late);
  CHECK_FALSE(stage.pair_active());
  facts.scene->cut_likely = false;
  stage.arrive(facts, setup, false, false);
  CHECK_FALSE(stage.pair_active());
  facts.known_cut = true;  // coupe préanalysée, même sans scores relus
  stage.arrive(facts, setup, false, false, late);
  CHECK_FALSE(stage.pair_active());
  facts.known_cut.reset();
  stage.arrive(facts, setup, false, false);
  CHECK_FALSE(stage.pair_active());
}

TEST_CASE("calques : le warp fusionné consomme une seule fois le slot et conserve sa paire",
          "[layers][app][stage]") {
  const bool direct = GENERATE(false, true);
  test::FakeBackend backend;
  backend.offer_layered(true);
  backend.offer_ring_targets(direct);
  const LayerSetup setup{.layers = true, .fused = true};
  const gpu::Shape work{.dims = {1, 3, 36, 64}};
  const gpu::Shape out{.dims = {1, 3, 72, 128}};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, work, out, true));
  auto a = backend.alloc_tensor(gpu::TensorType::F16, out);
  auto b = backend.alloc_tensor(gpu::TensorType::F16, out);
  auto middle = backend.alloc_tensor(gpu::TensorType::F16, out);
  REQUIRE(a);
  REQUIRE(b);
  REQUIRE(middle);
  const PairFacts facts{.same_epoch = true, .scene = pan(2.0)};
  stage.arrive(facts, setup, false, false);
  const RingSlotDesc slot{.width = 128, .height = 72};
  const gpu::Tensor& dst = (*middle)->tensor();
  const auto warp = [&](float t, LayerRingOutput& into) {
    return stage.warp_pair(backend, (*a)->tensor(), (*b)->tensor(), dst, gpu::Motion{}, nullptr, t, true,
                           true, &into);
  };
  for (std::uint64_t i = 0; i < 2; ++i) {
    const gpu::RingTarget ring{.slot = &slot, .sync = {.wait_value = 2 * i, .signal_value = 2 * i + 1}};
    LayerRingOutput into{.target = ring};
    const auto fused = warp(i == 0 ? 0.25F : 0.75F, into);
    REQUIRE(fused);
    CHECK(*fused);
    CHECK(into.written == direct);
    if (!into.written) REQUIRE(backend.write_ring(dst, slot, ring.sync));
  }
  const auto written = backend.written();
  REQUIRE(written.size() == 2);
  CHECK(written[0].wait_value == 0);
  CHECK(written[0].signal_value == 1);
  CHECK(written[1].wait_value == 2);
  CHECK(written[1].signal_value == 3);
  CHECK(backend.count("warp_layered_ring") == (direct ? 1 : 0));
  CHECK(backend.count("warp_layered_ring reprise") == (direct ? 1 : 0));
  CHECK(backend.count("warp_layered") == (direct ? 0 : 1));
  CHECK(backend.count("warp_layered reprise") == (direct ? 0 : 1));
  if (direct) {
    const gpu::RingTarget bad{.slot = &slot, .sync = {.wait_value = 4, .signal_value = 3}};
    LayerRingOutput into{.target = bad};
    const auto failed = warp(0.5F, into);
    REQUIRE_FALSE(failed);
    CHECK(failed.error().code == RefusalCode::SequenceOrder);
    CHECK_FALSE(into.written);
    CHECK(backend.count("warp_layered reprise") == 0);
    CHECK(backend.written().size() == 2);
  }
}

TEST_CASE("calques : un refus de fusion conserve la composition séparée et la paire", "[layers][app]") {
  const bool poses = GENERATE(false, true);
  test::FakeBackend backend;
  backend.offer_ring_targets(true);
  const LayerSetup setup{.layers = true, .fused = true};
  const gpu::Shape shape{.dims = {1, 3, 36, 64}};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, shape, shape, false));
  auto a = backend.alloc_tensor(gpu::TensorType::F16, shape);
  auto b = backend.alloc_tensor(gpu::TensorType::F16, shape);
  auto middle = backend.alloc_tensor(gpu::TensorType::F16, shape);
  REQUIRE(a);
  REQUIRE(b);
  REQUIRE(middle);
  stage.arrive(PairFacts{.same_epoch = true, .scene = pan(2.0)}, setup, false, false);
  const RingSlotDesc slot{.width = 64, .height = 36};
  const gpu::RingTarget ring{.slot = &slot, .sync = {.wait_value = 0, .signal_value = 1}};
  LayerRingOutput into{.target = ring};
  const auto fused = stage.warp_pair(backend, (*a)->tensor(), (*b)->tensor(), (*middle)->tensor(),
                                     gpu::Motion{}, nullptr, 0.5F, poses, true, &into);
  REQUIRE(fused);
  CHECK_FALSE(*fused);
  CHECK_FALSE(into.written);
  CHECK(stage.pair_active());
  REQUIRE(stage.compose_pair(backend, (*a)->tensor(), (*b)->tensor(), (*middle)->tensor(), 0.5F, true));
  CHECK(backend.count("compose_layers") == 1U);
  CHECK(backend.written().empty());

  // Le refus de format du raccourci n'éteint pas non plus une fusion ultérieure disponible.
  backend.offer_layered(true);
  const auto recovered = stage.warp_pair(backend, (*a)->tensor(), (*b)->tensor(), (*middle)->tensor(),
                                         gpu::Motion{}, nullptr, 0.75F, poses, true, &into);
  REQUIRE(recovered);
  CHECK(*recovered);
  CHECK(into.written);
}

TEST_CASE("calques : deuxième décor qualifié, composition séparée et plaque primaire seule",
          "[layers][app]") {
  test::FakeBackend backend;
  backend.offer_layered(true);
  const LayerSetup setup{.layers = true, .plate = true, .fused = true};
  const gpu::Shape shape{.dims = {1, 3, 36, 64}};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, shape, shape, true));
  auto a = backend.alloc_tensor(gpu::TensorType::F16, shape);
  auto b = backend.alloc_tensor(gpu::TensorType::F16, shape);
  auto out = backend.alloc_tensor(gpu::TensorType::F16, shape);
  REQUIRE(a);
  REQUIRE(b);
  REQUIRE(out);
  auto scene = pan(1.7);
  scene.secondary_decor.emplace();
  scene.secondary_decor->camera[0] = 3.0;
  scene.secondary_decor->residual = 0.1F;
  scene.secondary_decor->decor.resize(scene.tiles.size());
  for (int r = 3; r < scene.rows; ++r) {
    for (int c = 0; c < scene.cols; ++c) {
      scene.tiles[static_cast<std::size_t>(r * scene.cols + c)].kind = SceneClass::Drawing;
      scene.secondary_decor->decor[static_cast<std::size_t>(r * scene.cols + c)] = 1;
    }
  }
  // La mauvaise caméra globale n'empêche pas la propre caméra du deuxième plan qualifié.
  scene.residual = 0.9;
  stage.arrive(PairFacts{.same_epoch = true, .scene = scene}, setup, false, false);
  REQUIRE(stage.pair_active());
  REQUIRE(stage.after_span(backend, setup, (*b)->tensor()));
  CHECK(backend.count("resample") == 0U);  // aucune clé de plaque prise du deuxième plan
  const auto fused = stage.warp_pair(backend, (*a)->tensor(), (*b)->tensor(), (*out)->tensor(), gpu::Motion{},
                                     nullptr, 0.5F, true, false);
  REQUIRE(fused);
  CHECK_FALSE(*fused);
  REQUIRE(stage.compose_pair(backend, (*a)->tensor(), (*b)->tensor(), (*out)->tensor(), 0.5F, false));
  CHECK(backend.count("compose_layers") == 1U);
  CHECK(backend.count("warp_layered") == 0U);

  scene.residual = 0.2;
  stage.arrive(PairFacts{.same_epoch = true, .scene = scene}, setup, false, false);
  REQUIRE(stage.after_span(backend, setup, (*b)->tensor()));
  CHECK(backend.count("resample") == 1U);  // la plaque retrouve seulement sa caméra primaire
  REQUIRE(stage.compose_pair(backend, (*a)->tensor(), (*b)->tensor(), (*out)->tensor(), 0.5F, false));
  CHECK(backend.count("compose_layers") == 3U);  // deux masques, un seul fond RIFE
  scene.fade = true;
  stage.arrive(PairFacts{.same_epoch = true, .scene = scene}, setup, false, false);
  CHECK_FALSE(stage.pair_active());
  CHECK(stage.source_for_presentation(backend, setup, (*b)->tensor(), false).handle == (*b)->tensor().handle);
}

TEST_CASE("calques : plans exclusifs, qualification locale et exclusions de sécurité", "[layers]") {
  auto scene = pan(1.7);
  scene.secondary_decor.emplace();
  scene.secondary_decor->camera[0] = 3.0;
  scene.secondary_decor->residual = 0.1F;
  scene.secondary_decor->decor.assign(scene.tiles.size(), 1);
  bool borrowed = false;
  auto planes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  CHECK_FALSE(planes.primary);  // aucune tuile ambiguë n'est attribuée arbitrairement à un plan
  CHECK_FALSE(planes.secondary);
  CHECK(planes.primary.error() == LayerSkip::FewTiles);

  scene.residual = 0.9;
  planes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  CHECK_FALSE(planes.primary);
  REQUIRE(planes.secondary);
  CHECK(planes.secondary->share == 1.0);
  CHECK(planes.secondary->camera[0] == 3.0);
  auto close = scene;
  close.secondary_decor->camera = scene.camera;
  CHECK(plan_layer_planes(close, std::nullopt, 64, 36, borrowed).secondary);
  auto invalid = scene;
  invalid.secondary_decor->decor.pop_back();
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);
  invalid = scene;
  invalid.secondary_decor->residual = 0.6F;
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);
  invalid = scene;
  invalid.secondary_decor->camera[1] = 0.0;
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);
  invalid = scene;
  invalid.secondary_decor->camera[0] = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);
  invalid = scene;
  invalid.cut_likely = true;
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);
  invalid = scene;
  invalid.fade = true;
  CHECK_FALSE(plan_layer_planes(invalid, std::nullopt, 64, 36, borrowed).secondary);

  // Une classe dessin due au mauvais modèle primaire n'interdit pas le masque local certifié. Un effet
  // réel et un dessin hors de ce masque gardent cependant leur couloir élargi sous RIFE.
  for (auto& tile : scene.tiles) tile.kind = SceneClass::Drawing;
  scene.tiles[2 * 8 + 3].kind = SceneClass::Effect;
  planes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  REQUIRE(planes.secondary);
  CHECK(planes.secondary->decor[2 * 8 + 3] == 0);
  CHECK(planes.secondary->decor[1 * 8 + 2] == 0);
  CHECK(planes.secondary->decor[0] == 1);
  scene.tiles[2 * 8 + 3].kind = SceneClass::Drawing;
  scene.secondary_decor->decor[2 * 8 + 3] = 0;
  planes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  REQUIRE(planes.secondary);
  CHECK(planes.secondary->decor[1 * 8 + 2] == 0);
  CHECK(planes.secondary->decor[2 * 8 + 3] == 0);
}

TEST_CASE("calques : un modèle redondant ne retire pas le décor primaire qualifié", "[layers]") {
  auto scene = pan(0.0);
  scene.secondary_decor.emplace();
  scene.secondary_decor->decor.assign(scene.tiles.size(), 1);
  scene.secondary_decor->residual = 0.1F;
  bool borrowed = false;
  for (const double dx : {0.0, 0.0044, 0.04}) {
    scene.secondary_decor->camera[0] = dx;
    const auto planes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
    REQUIRE(planes.primary);
    CHECK(planes.primary->share == 1.0);
    CHECK_FALSE(planes.secondary);  // aucun deuxième passage si son support distinct est vide
  }
  scene.secondary_decor->camera[0] = 0.06;
  auto distinct = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  CHECK_FALSE(distinct.primary);
  CHECK_FALSE(distinct.secondary);  // conflit réel : aucune attribution arbitraire

  // Proches au centre d'une tuile mais distincts sur son bord : comparer les coins, pas seulement le
  // centre. Les six premières colonnes restent sous 0,05 pixel sur tout leur domaine ; les deux autres non.
  scene.secondary_decor->camera = {0.0, 1.001, 0.0, 0.0, 0.0, 1.0};
  const auto partial = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  REQUIRE(partial.primary);
  CHECK_FALSE(partial.secondary);
  CHECK(partial.primary->share == 0.75);
  CHECK(partial.primary->decor[5] == 1);
  CHECK(partial.primary->decor[6] == 0);

  // Le secondaire peut encore remplir un support distinct sans retirer le primaire déjà qualifié.
  scene.secondary_decor->camera = scene.camera;
  for (int r = 0; r < scene.rows; ++r) scene.tiles[static_cast<std::size_t>(r * 8 + 7)].confidence = 0;
  const auto holes = plan_layer_planes(scene, std::nullopt, 64, 36, borrowed);
  REQUIRE(holes.primary);
  REQUIRE(holes.secondary);
  CHECK(holes.primary->share == 0.875);
  CHECK(holes.secondary->share == 0.125);
  for (std::size_t i = 0; i < scene.tiles.size(); ++i) {
    CHECK(holes.primary->decor[i] + holes.secondary->decor[i] == 1);
  }
}

TEST_CASE("calques : le trajet d'un acteur rapide reste à RIFE sur les deux plans", "[layers]") {
  const bool contradicted = GENERATE(false, true);
  INFO("classe décor tenue mais contredite " << contradicted);
  auto scene = pan(1.0);
  scene.cols = 20;
  scene.rows = 8;
  scene.tiles.assign(160, {.kind = SceneClass::Background, .confidence = 0.9F});
  scene.secondary_decor.emplace();
  auto& plane = *scene.secondary_decor;
  plane.camera[0] = 3.0;
  plane.residual = 0.1F;
  plane.decor.assign(scene.tiles.size(), 0);
  const auto index = [&](int c, int r) { return static_cast<std::size_t>(r * scene.cols + c); };
  for (int r = 4; r < scene.rows; ++r) {
    for (int c = 0; c < scene.cols; ++c) {
      scene.tiles[index(c, r)].confidence = 0.0F;
      plane.decor[index(c, r)] = 1;
    }
  }

  // Les deux caméras ont des déplacements distincts et petits devant celui de l'acteur.
  // À mi-paire, leurs échantillons a et b voient tous deux le décor, pas l'acteur traversant.
  for (int r : {3, 4}) {
    auto& actor = scene.tiles[index(2, r)];
    actor.kind = contradicted ? SceneClass::Background : SceneClass::Drawing;
    actor.confidence = contradicted ? kernels::scene::kContradicted : 0.9F;
    actor.changed = true;
    actor.dx = 80.0F;
    plane.decor[index(2, r)] = contradicted ? 1 : 0;  // le plan local ne doit pas effacer la contradiction
  }
  bool borrowed = false;
  const auto planned = plan_layer_planes(scene, std::nullopt, 160, 64, borrowed);
  REQUIRE(planned.primary);
  REQUIRE(planned.secondary);
  // Le masque ne peut se limiter ni à l'entrée ni à la sortie du dessin ; le balayage doit garder tout
  // l'espace entre les deux, sur les deux plans, y compris la marge d'une tuile.
  for (int r = 2; r <= 5; ++r) {
    for (int c = 1; c <= 13; ++c) {
      CHECK(planned.primary->decor[index(c, r)] == 0);
      CHECK(planned.secondary->decor[index(c, r)] == 0);
    }
  }
  CHECK(planned.primary->decor[index(7, 0)] == 1);
  CHECK(planned.secondary->decor[index(7, 7)] == 1);

  // Vérifier la composition réelle de référence : les sources vues sous la caméra ont bien la même
  // luma sur le milieu de la traversée. La garde photométrique seule ne voit donc pas le personnage.
  kernels::RgbImage a(160, 64, 0.4F), b(160, 64, 0.4F);
  for (int y = 24; y < 40; ++y) {
    for (int x = 16; x < 24; ++x) {
      for (std::size_t c = 0; c < 3; ++c) {
        a.planes[c].at(x, y) = 0.9F;
        b.planes[c].at(x + 80, y) = 0.9F;
      }
    }
  }
  for (const bool cubic : {false, true}) {
    for (const double t : {0.25, 0.5, 0.75}) {
      const auto primary = pair_params(*planned.primary, 160, 64, t, cubic);
      const auto secondary = pair_params(*planned.secondary, 160, 64, t, cubic);
      REQUIRE(primary);
      REQUIRE(secondary);
      kernels::RgbImage out(160, 64, 0.123F);  // sentinelle RIFE, non un oracle neuronal
      REQUIRE(kernels::ref::compose_layers(out, a, b, *primary));
      REQUIRE(kernels::ref::compose_layers(out, a, b, *secondary));
      const int x = 16 + static_cast<int>(80 * t);
      for (const int y : {30, 34}) CHECK(out.planes[0].at(x, y) == 0.123F);
      CHECK_THAT(out.planes[0].at(60, 4), WithinAbs(0.4F, 1e-6));
      CHECK_THAT(out.planes[0].at(60, 60), WithinAbs(0.4F, 1e-6));

      auto guard_only = *secondary;
      for (int r = 0; r < scene.rows; ++r)
        for (int c = 0; c < scene.cols; ++c) guard_only.grid.set(c, r);
      kernels::RgbImage unsafe(160, 64, 0.123F);
      REQUIRE(kernels::ref::compose_layers(unsafe, a, b, guard_only));
      CHECK_THAT(unsafe.planes[0].at(x, 34), WithinAbs(0.4F, 1e-6));
    }
  }
}

TEST_CASE("plaque : nouvelle allocation et clé dont la capture a été omise", "[layers][app]") {
  test::FakeBackend backend;
  const LayerSetup setup{.plate = true};
  const gpu::Shape shape{.dims = {1, 3, 36, 64}};
  LayerStage stage;
  REQUIRE(stage.allocate(backend, setup, shape, shape, true));
  auto out = backend.alloc_tensor(gpu::TensorType::F16, shape);
  REQUIRE(out);
  const PairFacts facts{.same_epoch = true, .scene = pan(0.0)};
  stage.arrive(facts, setup, false, false);
  // Cette source n'a pas passé SPAN : la capture décidée n'existe pas encore.
  stage.arrive(facts, setup, false, false);
  REQUIRE(stage.after_span(backend, setup, (*out)->tensor()));
  CHECK(backend.count("resample") == 1U);
  stage.arrive(facts, setup, false, false);
  REQUIRE(stage.after_span(backend, setup, (*out)->tensor()));

  // Même géométrie, nouveau tampon : son contenu ne peut pas être traité comme l'ancienne clé.
  REQUIRE(stage.allocate(backend, setup, shape, shape, true));
  CHECK(stage.source_for_presentation(backend, setup, (*out)->tensor(), false).handle ==
        (*out)->tensor().handle);
  stage.arrive(facts, setup, false, false);
  REQUIRE(stage.after_span(backend, setup, (*out)->tensor()));
  CHECK(backend.count("resample") == 2U);
  CHECK(backend.count("compose_layers") == 0U);
}

TEST_CASE("plaque : une nouvelle géométrie de travail ne réemploie pas la clé", "[layers]") {
  PlateTrack track;
  auto scene = pan(0.0);
  auto small = plan_layers(scene, 64, 36);
  REQUIRE(small);
  REQUIRE(track.step(small, true).action == PlateAction::Refresh);
  REQUIRE(track.step(small, true).action == PlateAction::Use);
  scene.tile_px = 16;
  const auto large = plan_layers(scene, 128, 72);
  REQUIRE(large);
  CHECK(track.step(large, true).action == PlateAction::Refresh);
  CHECK(track.key().work_width == 128);
  CHECK(track.key().work_height == 72);
}

// La règle absolue : calques et plaque allumés sans carte de la scène (AMD, Intel, NVOF refusé) donnent les
// mêmes passes que sans eux ; ni la plaque ni la composition ne tournent.
TEST_CASE("calques : sans carte, l'étage fait exactement ce qu'il faisait", "[layers][app][stage]") {
  const bool layers = GENERATE(false, true);
  INFO("calques " << layers);
  upscale_test::Rig rig;
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);
  rig.backend.motion_max(500.0F);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.layers = {.layers = layers, .plate = layers};
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(14));
  rig.stage.reset();
  using Pair = std::pair<std::uint32_t, std::uint32_t>;
  CHECK(rig.backend.warp_pairs() ==
        std::vector<Pair>{{1, 2}, {1, 2}, {2, 4}, {2, 4}, {4, 5}, {4, 5}, {5, 6}, {5, 6}});
  CHECK(rig.backend.count("engine span") == 5);
  CHECK(rig.backend.count("compose_layers") == 0);
}
