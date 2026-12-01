// Éclats HDR sur les seuls effets, côté lecteur (app/play/effect_book.h) : la carte de la scène réduite pour
// le masque, les notes par paire, et le masque que suivent l'écran et le grade avant le warp.
#include "app/play/effect_book.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/frame.h"

namespace kirari::app::play {
namespace {

kernels::SceneMotion scene(int cols, int rows, kernels::SceneClass kind, float confidence) {
  kernels::SceneMotion s;
  s.tile_px = 32;
  s.cols = cols;
  s.rows = rows;
  s.tiles.assign(static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows),
                 kernels::SceneTile{.kind = kind, .confidence = confidence});
  return s;
}

EffectNote note(std::int64_t from_us, std::int64_t to_us, float value, bool cut = false) {
  render::EffectTiles t;
  t.cols = 4;
  t.rows = 2;
  t.effect.assign(8, value);
  t.cut = cut;
  t.span_us = to_us - from_us;
  return EffectNote{.epoch = 1,
                    .from_us = from_us,
                    .to_us = to_us,
                    .tiles = std::make_shared<const render::EffectTiles>(t)};
}

}  // namespace

TEST_CASE("Éclats des effets : la carte de la scène devient une valeur d'effet par tuile", "[app]") {
  kernels::SceneMotion s = scene(60, 34, kernels::SceneClass::Drawing, 0.8F);
  s.tiles[0].kind = kernels::SceneClass::Effect;
  s.tiles[0].confidence = 0.1F;
  s.tiles[1].kind = kernels::SceneClass::Uncertain;  // aplat qui ne change pas : un ciel, une feuille
  s.tiles[2].kind = kernels::SceneClass::Uncertain;
  s.tiles[2].changed = true;                          // aplat qui change : pas de verdict
  s.tiles[4].kind = kernels::SceneClass::Background;  // décor sûr : une bougie immobile en est un
  s.tiles[4].confidence = 1.0F;
  std::vector<std::uint8_t> proof(s.tiles.size(), 0U);
  proof[0] = 1U;
  const render::EffectTiles t = effect_tiles_of(s, 1920, 1080, 41'708, false, proof);
  REQUIRE(t.cols == 60);
  REQUIRE(t.rows == 34);
  // La marge entière partout, dessin sûr compris : une bougie immobile sortait en décor, puis en dessin (son
  // contour net sur le noir), et perdait 60 % de sa montée.
  for (std::size_t i = 0; i < 5; ++i) CHECK(t.effect[i] == 1.0F);
  // La couche sûre lit la preuve courante, pas la confiance historique.
  REQUIRE(t.sure.size() == t.effect.size());
  CHECK(t.sure[0] == 1.0F);
  CHECK(t.sure[1] == 0.0F);
  CHECK(t.sure[2] == 0.0F);
  CHECK(t.sure[3] == 0.0F);
  CHECK(t.cover_x == 1.0);
  CHECK(t.cover_y > 1.0);  // 34 × 32 = 1 088 lignes pour 1 080
  CHECK_FALSE(t.cut);
  CHECK_FALSE(t.hold);
  s.drawing_held = true;
  CHECK_FALSE(effect_tiles_of(s, 1920, 1080, 41'708, false).hold);
  s.drawing_held = false;
  s.fade = true;
  CHECK_FALSE(effect_tiles_of(s, 1920, 1080, 41'708, false, proof).hold);
  CHECK(effect_tiles_of(s, 1920, 1080, 41'708, false, proof).sure.empty());
  // Une coupe ne donne aucune tuile : la paire enjambe deux plans (NVOF y voyait des effets dans un fond
  // sombre), le masque repart du neutre.
  s.cut_likely = true;
  const render::EffectTiles likely = effect_tiles_of(s, 1920, 1080, 41'708, false);
  CHECK(likely.cut);
  CHECK(likely.effect.empty());
  CHECK(likely.sure.empty());
  const render::EffectTiles cut =
      effect_tiles_of(scene(4, 2, kernels::SceneClass::Effect, 1.0F), 1920, 1080, 0, true);
  CHECK(cut.cut);
  CHECK(cut.effect.empty());
  // Une carte mal formée ne donne rien (le masque revient alors au neutre).
  kernels::SceneMotion bad = scene(4, 2, kernels::SceneClass::Effect, 1.0F);
  bad.tiles.pop_back();
  CHECK(effect_tiles_of(bad, 1920, 1080, 0, false).effect.empty());
}

TEST_CASE("Éclats des effets : la note de la paire de l'image montrée", "[app]") {
  EffectBook book;
  CHECK_FALSE(book.at(1, 100));
  book.add(note(0, 100, 1.0F));
  book.add(note(100, 200, 0.0F));
  REQUIRE(book.at(1, 150));  // le follower doit ensuite vérifier les IDs de cette synthèse
  CHECK(book.at(1, 150)->to_us == 200);
  REQUIRE(book.at(1, 200));
  CHECK(book.at(1, 200)->from_us == 100);
  CHECK(book.at(1, 100)->from_us == 0);  // b de la première paire
  CHECK_FALSE(book.at(1, 0));
  CHECK_FALSE(book.at(2, 150));  // autre époque
  book.clear();
  CHECK_FALSE(book.at(1, 150));
}

TEST_CASE("Éclats des effets : l'écran suit une fois par paire, puis revient au neutre sans carte", "[app]") {
  EffectFollower follower;
  CHECK_FALSE(follower.show(std::nullopt, 0));  // neutre, et le reste
  CHECK(follower.mask().neutral());
  const std::optional<EffectNote> first = note(0, 41'708, 0.0F, true);
  CHECK(follower.show(first, 41'708));
  CHECK_FALSE(follower.mask().neutral());
  // Une représentation au même PTS ne relit pas la paire.
  CHECK_FALSE(follower.show(first, 41'708));
  // Sans carte : un pas par image montrée, au temps écoulé ; une représentation ne compte pas.
  CHECK(follower.show(std::nullopt, 83'416));
  CHECK_FALSE(follower.show(std::nullopt, 83'416));
  for (std::int64_t pts = 125'124; !follower.mask().neutral() && pts < 60'000'000; pts += 41'708)
    follower.show(std::nullopt, pts);
  CHECK(follower.mask().neutral());
}

TEST_CASE("Éclats des effets : une coupe sans tuiles signale la fin du masque après un saut", "[app]") {
  EffectFollower follower;
  REQUIRE(follower.show(note(0, 41'708, 0.0F, true), 41'708));
  REQUIRE_FALSE(follower.mask().neutral());
  render::EffectTiles tiles;
  tiles.cut = true;
  const EffectNote next{.epoch = 2,
                        .from_us = 1'000'000,
                        .to_us = 1'041'708,
                        .tiles = std::make_shared<const render::EffectTiles>(tiles)};
  CHECK(follower.show(next, next.to_us));
  CHECK(follower.mask().neutral());
  CHECK_FALSE(follower.show(next, next.to_us));
}

TEST_CASE("Éclats des effets : après un saut, une image sans carte ne garde pas l'ancien masque", "[app]") {
  const auto old = note(0, 41'708, 0.0F, true);
  EffectFollower follower;
  REQUIRE(follower.show(old, old.to_us, 1));
  REQUIRE_FALSE(follower.mask().neutral());
  CHECK(follower.show(std::nullopt, 25'000, 2));  // PTS réutilisé, mais nouvelle époque
  CHECK(follower.mask().neutral());
  CHECK_FALSE(follower.show(old, 25'000, 2));  // une note de l'ancienne époque ne le réactive pas
  CHECK(follower.mask().neutral());
  auto current = old;
  current.epoch = 2;
  CHECK(follower.show(current, current.to_us, 2));
  CHECK_FALSE(follower.mask().neutral());
}

TEST_CASE("Éclats des effets : la source gradée prend la note exacte de son époque", "[app]") {
  EffectBook book;
  CHECK_FALSE(book.for_source(1, 100));
  book.add(note(0, 100, 1.0F));
  book.add(note(100, 200, 0.0F));
  REQUIRE(book.for_source(1, 200));
  CHECK(book.for_source(1, 200)->to_us == 200);
  // Une source agrandie en avance n'a pas droit à la preuve de la précédente.
  CHECK_FALSE(book.for_source(1, 241));
  CHECK_FALSE(book.for_source(1, kNoPts));
  CHECK_FALSE(book.for_source(2, 200));  // autre époque : rien
  // Le traitement anticipé peut déjà avoir une note du plan d'après.
  book.add(note(200, 300, 1.0F, true));
  REQUIRE(book.for_source(1, 200));
  CHECK_FALSE(book.for_source(1, 241));
  CHECK(book.for_source(1, 200)->to_us == 200);
  CHECK_FALSE(book.for_source(1, 50));
  // Une note reçue tard ne remplace pas la note du PTS demandé.
  book.add(note(100, 150, 1.0F));
  REQUIRE(book.for_source(1, 200));
  CHECK(book.for_source(1, 200)->to_us == 200);
  CHECK_FALSE(book.for_source(1, 301));
}

TEST_CASE("Éclats des effets : le grade avant le warp suit une fois par paire, une époque à la fois",
          "[app]") {
  EffectFollower follower;
  CHECK_FALSE(follower.source(1, 0, std::nullopt));
  const std::optional<EffectNote> first = note(0, 41'708, 0.0F, true);
  CHECK(follower.source(1, 41'708, first));
  CHECK_FALSE(follower.mask().neutral());
  CHECK_FALSE(follower.source(1, 41'708, first));  // la même source
  // Sans note : un pas d'une image vers le neutre par source.
  CHECK(follower.source(1, 83'416, std::nullopt));
  for (std::int64_t pts = 125'124; !follower.mask().neutral() && pts < 60'000'000; pts += 41'708)
    follower.source(1, pts, std::nullopt);
  CHECK(follower.mask().neutral());
  // Une autre époque (saut) efface le masque d'avant, même sans note.
  CHECK(follower.source(1, 41'708, first));
  CHECK(follower.source(2, 41'708, std::nullopt));
  CHECK(follower.mask().neutral());
  // La note d'une autre époque que la source ne vaut pas.
  CHECK_FALSE(follower.source(2, 41'708, first));
  CHECK(follower.mask().neutral());
}

TEST_CASE("Éclats des effets : le journal de fin compte les images et garde les moments marqués", "[app]") {
  EffectTally tally;
  render::EffectMask none;
  tally.count(false, false, none, 0);  // sans carte
  CHECK(tally.images() == 1);
  CHECK(tally.noted() == 0);
  // Un masque posé d'un coup : moitié effet sûr (1), moitié décor sûr (0), dilaté puis flouté.
  const auto mask_of = [](float left, float right) {
    render::EffectTiles t;
    t.cols = 8;
    t.rows = 2;
    t.cut = true;
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 8; ++c) t.effect.push_back(c < 4 ? left : right);
    t.sure = t.effect;
    render::EffectMask m;
    m.update(t);
    return m;
  };
  const render::EffectMask half = mask_of(1.0F, 0.0F);
  const render::EffectMask still = mask_of(0.0F, 0.0F);  // aucun effet : jamais un moment marqué
  tally.count(true, true, half, 5'000'000);
  tally.count(true, true, still, 60'000'000);
  tally.count(true, true, half, 8'000'000);  // à moins de 10 s du premier, pas plus fort : ignoré
  tally.count(true, true, half, 30'000'000);
  tally.count(true, false, half, 40'000'000);  // masque non posé (GPU refusé) : pas compté
  CHECK(tally.images() == 6);
  CHECK(tally.noted() == 5);
  CHECK(tally.masked() == 4);
  CHECK(tally.held() > 0.2);
  CHECK(tally.held() < 1.0);
  CHECK(tally.moments()[0].pts_us == 5'000'000);
  CHECK(tally.moments()[0].effect > 0.4);  // la moitié gauche et sa dilatation
  CHECK(tally.moments()[0].held > 0.0);
  CHECK(tally.moments()[1].pts_us == 30'000'000);
  CHECK(tally.moments()[2].effect == 0.0);  // la troisième place reste vide
  // Le résumé d'une image : ce que le journal d'un instantané dit.
  const EffectSummary seen = effect_summary(half, true);
  CHECK(seen.on);
  CHECK(seen.cols == 8);
  CHECK(seen.rows == 2);
  CHECK(seen.sure > 0.4);
  CHECK(seen.sure < 0.8);
  CHECK(seen.held > 0.2);
  CHECK_FALSE(effect_summary(half, false).on);
  CHECK_FALSE(effect_summary(none, true).on);
}

TEST_CASE("Éclats des effets : la perte de carte suit le temps de présentation", "[app]") {
  EffectFollower follower;
  const auto first = note(0, 41'708, 0.0F, true);
  REQUIRE(follower.show(first, 41'708));
  // Une répétition avec carte reste la dernière présentation connue.
  CHECK_FALSE(follower.show(first, 41'708));
  REQUIRE(follower.show(std::nullopt, 58'333));
  render::EffectMask expected;
  expected.update(*first.tiles);
  expected.relax(16'625);
  REQUIRE(follower.mask().values().size() == expected.values().size());
  CHECK(follower.mask().values()[0] == expected.values()[0]);
  // Deux images sans PTS ne sont pas la preuve d'une représentation de la même image.
  REQUIRE(follower.show(std::nullopt, kNoPts));
  const float before = follower.mask().values()[0];
  CHECK(follower.show(std::nullopt, kNoPts));
  CHECK(follower.mask().values()[0] > before);
}

TEST_CASE("Éclats des effets : la coupe sans aucune carte efface aussi le grade source", "[app]") {
  EffectBook book;
  EffectFollower follower;
  const auto old = note(0, 41'708, 0.0F, true);
  book.add(old);
  REQUIRE(follower.source(1, 41'708, book.for_source(1, 41'708)));
  REQUIRE_FALSE(follower.mask().neutral());
  CHECK_FALSE(effect_tiles_for_pair(nullptr, 1920, 1080, 41'708, false));
  auto cut = effect_tiles_for_pair(nullptr, 1920, 1080, 41'708, true);
  REQUIRE(cut);
  CHECK(cut->cut);
  CHECK(cut->effect.empty());
  book.add(EffectNote{.epoch = 1,
                      .from_us = 41'708,
                      .to_us = 83'416,
                      .tiles = std::make_shared<const render::EffectTiles>(*cut)});
  CHECK(follower.source(1, 83'416, book.for_source(1, 83'416)));
  CHECK(follower.mask().neutral());
}

TEST_CASE("Éclats des effets : une note antérieure ne prouve pas une nouvelle source",
          "[app][effects_current]") {
  EffectBook book;
  auto pulse = note(0, 41'708, 1.0F);
  pulse.left = {1};
  pulse.right = {2};
  book.add(pulse);
  REQUIRE(book.for_source(1, pulse.to_us));
  REQUIRE(book.for_source(1, pulse.to_us, SourceId{2}));
  CHECK_FALSE(book.for_source(1, pulse.to_us, SourceId{3}));  // deux sources distinctes au même PTS
  CHECK_FALSE(book.for_source(1, pulse.to_us + 41'708));
  CHECK_FALSE(book.for_source(1, kNoPts));
}

TEST_CASE("Éclats des effets : une classe d'effet assombrie n'autorise pas le guide du dessin actuel",
          "[app][effects_current]") {
  auto s = scene(4, 2, kernels::SceneClass::Effect, 1.0F);
  for (auto& tile : s.tiles) {
    tile.changed = true;
    tile.shift = -30.0F;
  }
  const auto tiles = effect_tiles_of(s, 128, 64, 41'708, false);
  CHECK(std::ranges::all_of(tiles.sure, [](float v) { return v == 0.0F; }));
}

TEST_CASE("Éclats des effets : une tenue identique contiguë seule transmet la preuve à la source suivante",
          "[app][effects_current]") {
  auto s = scene(4, 2, kernels::SceneClass::Effect, 1.0F);
  const std::vector<std::uint8_t> proof(s.tiles.size(), 1U);
  EffectBook book;
  const auto add = [&](std::int64_t a, std::int64_t b, SourceId left, SourceId right,
                       render::EffectTiles tiles) {
    book.add({.epoch = 1,
              .from_us = a,
              .to_us = b,
              .left = left,
              .right = right,
              .tiles = std::make_shared<const render::EffectTiles>(std::move(tiles))});
  };
  const auto pulse = effect_tiles_of(s, 128, 64, 41'708, false, proof);
  add(0, 41'708, {1}, {2}, pulse);
  const auto hold = effect_tiles_for_pair(nullptr, 128, 64, 41'708, false, {}, true);
  REQUIRE(hold);
  CHECK(hold->hold);
  add(41'708, 83'416, {2}, {2}, *hold);
  REQUIRE(book.at(1, 62'562));
  CHECK(book.at(1, 62'562)->tiles->hold);
  CHECK_FALSE(book.for_source(1, 62'562));
  // La carte lissée classe toujours cette phase sombre comme effet ; elle n'est pas une tenue prouvée.
  s.drawing_held = true;
  add(83'416, 125'124, {2}, {3}, effect_tiles_of(s, 128, 64, 41'708, false));
  add(125'124, 166'832, {3}, {3}, *hold);
  EffectFollower source;
  REQUIRE(source.source(1, 41'708, book.for_source(1, 41'708)));
  REQUIRE_FALSE(source.mask().neutral());
  const auto serial = source.mask().serial();
  CHECK_FALSE(source.source(1, 83'416, book.for_source(1, 83'416)));
  CHECK(source.mask().serial() == serial);
  CHECK(source.source(1, 125'124, book.for_source(1, 125'124)));
  CHECK(source.mask().neutral());
  CHECK_FALSE(source.source(1, 166'832, book.for_source(1, 166'832)));
  CHECK(source.mask().neutral());
  // Si le lecteur a sauté une paire (ou seulement reçu une carte tardive), la tenue n'enjambe pas le trou.
  source.reset();
  REQUIRE(source.source(1, 41'708, book.for_source(1, 41'708)));
  CHECK(source.source(1, 166'832, book.for_source(1, 166'832)));
  CHECK(source.mask().neutral());
  // PTS erroné, note d'une autre époque et fondu ne réactivent rien.
  REQUIRE(source.source(1, 41'708, book.for_source(1, 41'708)));
  CHECK(source.source(1, 41'709, book.for_source(1, 41'708)));
  CHECK(source.mask().neutral());
  // Le changement d'époque réinitialise aussi une grille déjà neutre ; le
  // signal de modification n'est pas une preuve que la lueur a réapparu.
  CHECK(source.source(2, 41'708, book.for_source(1, 41'708)));
  CHECK(source.mask().neutral());
  CHECK_FALSE(source.source(2, 41'708, book.for_source(1, 41'708)));
  CHECK(source.mask().neutral());
  s.fade = true;
  const auto fade = effect_tiles_for_pair(&s, 128, 64, 41'708, false, proof, true);
  REQUIRE(fade);
  CHECK_FALSE(fade->hold);
  CHECK(fade->sure.empty());
  const auto cut = effect_tiles_for_pair(&s, 128, 64, 41'708, true, proof, true);
  REQUIRE(cut);
  CHECK(cut->cut);
  CHECK_FALSE(cut->hold);
}

TEST_CASE("Éclats des effets : la synthèse non gradée emprunte seulement la fraction de sa vraie paire",
          "[app][effects_current]") {
  const auto s = scene(4, 2, kernels::SceneClass::Effect, 1.0F);
  const std::vector<std::uint8_t> proof(s.tiles.size(), 1U);
  const auto pair = [&](std::int64_t from, std::int64_t to, SourceId a, SourceId b,
                        render::EffectTiles tiles) {
    return EffectNote{.epoch = 1,
                      .from_us = from,
                      .to_us = to,
                      .left = a,
                      .right = b,
                      .tiles = std::make_shared<const render::EffectTiles>(std::move(tiles))};
  };
  EffectBook book;
  book.add(pair(0, 40'000, {1}, {2}, effect_tiles_of(s, 128, 64, 40'000, false, proof)));
  book.add(pair(40'000, 80'000, {2}, {3}, effect_tiles_of(s, 128, 64, 40'000, false)));
  REQUIRE_FALSE(book.at(1, 80'001));
  EffectFollower display;
  RingFrame middle{.pts_us = 20'000, .left = {1}, .right = {2}, .t_num = 1, .t_den = 2, .epoch = 1};
  const auto show = [&](const RingFrame& frame) {
    return display.show(book.at(frame.epoch, frame.pts_us), frame.pts_us, frame.epoch, &frame);
  };
  REQUIRE(show(middle));
  REQUIRE_FALSE(display.mask().neutral());
  const float partial = display.mask().sure()[0];
  CHECK(partial > 0.0F);
  CHECK(partial <= 0.5F);
  CHECK_FALSE(show(middle));
  const RingFrame bright{.pts_us = 40'000, .left = {2}, .right = {2}, .epoch = 1};
  REQUIRE(show(bright));
  CHECK(display.mask().sure()[0] > partial);
  const RingFrame dark_mid{.pts_us = 60'000, .left = {2}, .right = {3}, .t_num = 1, .t_den = 2, .epoch = 1};
  CHECK(show(dark_mid));
  CHECK(display.mask().neutral());
  CHECK_FALSE(book.for_source(1, middle.pts_us));
  // Smooth : à ce même PTS, le dessin tenu peut être remplacé par un warp vers une source lointaine.
  const auto hold = effect_tiles_for_pair(nullptr, 128, 64, 40'000, false, {}, true);
  REQUIRE(hold);
  book.clear();
  book.add(pair(0, 40'000, {1}, {2}, effect_tiles_of(s, 128, 64, 40'000, false, proof)));
  book.add(pair(40'000, 80'000, {2}, {2}, *hold));
  display.reset();
  REQUIRE(show(bright));
  RingFrame held = dark_mid;
  held.right = {2};
  held.t_num = 0;
  held.t_den = 1;
  CHECK_FALSE(show(held));
  REQUIRE_FALSE(display.mask().neutral());
  held.right = {9};
  CHECK(show(held));  // même PTS, mauvais B réel : aucune continuité
  CHECK(display.mask().neutral());
  // La même image effectivement représentée garde la preuve même si sa note a quitté l'anneau.
  display.reset();
  REQUIRE(show(bright));
  book.clear();
  CHECK_FALSE(show(bright));
  REQUIRE_FALSE(display.mask().neutral());
  RingFrame other = bright;
  other.right = other.left = {9};
  CHECK(show(other));
  CHECK(display.mask().neutral());
}

TEST_CASE("Éclats des effets : un nouveau ring ne reprend pas la preuve d'une chaîne précédente",
          "[app][effects_current]") {
  const auto s = scene(4, 2, kernels::SceneClass::Effect, 1.0F);
  const std::vector<std::uint8_t> proof(s.tiles.size(), 1U);
  EffectNote old = note(0, 40'000, 1.0F);
  old.left = {1};
  old.right = {2};
  old.tiles = std::make_shared<const render::EffectTiles>(effect_tiles_of(s, 128, 64, 40'000, false, proof));
  EffectNote quiet = old;
  quiet.tiles = std::make_shared<const render::EffectTiles>(effect_tiles_of(s, 128, 64, 40'000, false));
  EffectFollower follower;
  RingFrame frame{.generation = 1, .pts_us = old.to_us, .left = {2}, .right = {2}, .epoch = old.epoch};
  REQUIRE(follower.show(old, frame.pts_us, frame.epoch, &frame));
  REQUIRE_FALSE(follower.mask().neutral());
  // Une nouvelle chaîne peut recommencer avec exactement les mêmes IDs, PTS et époque.
  ++frame.generation;
  CHECK(follower.show(quiet, frame.pts_us, frame.epoch, &frame));
  CHECK(follower.mask().neutral());
}
}  // namespace kirari::app::play
