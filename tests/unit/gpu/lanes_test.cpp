// Dépendances entre voies d'un backend (gpu/lanes.h), sans GPU : quelles attentes une opération
// pose avant elle, selon ce qu'elle lit et écrit et ce que les autres voies ont fait.
#include "gpu/lanes.h"

#include <array>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu {
namespace {

using Waits = LaneHazards::Waits;

constexpr std::uintptr_t kFrame = 0x1000;  // image ingérée
constexpr std::uintptr_t kSpan = 0x2000;   // sortie de SPAN
constexpr std::uintptr_t kFlow = 0x3000;   // flot de RIFE
constexpr std::uintptr_t kNext = 0x4000;   // image suivante

LaneHazards::Op op(LaneHazards& hazards, Lane lane, std::initializer_list<std::uintptr_t> reads,
                   std::initializer_list<std::uintptr_t> writes) {
  return hazards.access(lane, std::span(reads.begin(), reads.size()),
                        std::span(writes.begin(), writes.size()));
}

TEST_CASE("Voies : la mesure d'abord, puis l'agrandissement, puis l'interpolation", "[gpu][lanes]") {
  // La plage d'Ada sous CUDA : 0 la plus basse, -5 la plus haute.
  CHECK(lane_priority(Lane::Measure, 0, -5) == -5);
  CHECK(lane_priority(Lane::Upscale, 0, -5) == -4);
  CHECK(lane_priority(Lane::Interpolate, 0, -5) == -3);
  // Une plage de deux niveaux : la mesure et l'agrandissement partagent le haut, l'interpolation en dessous.
  CHECK(lane_priority(Lane::Measure, 0, -1) == -1);
  CHECK(lane_priority(Lane::Upscale, 0, -1) == -1);
  CHECK(lane_priority(Lane::Interpolate, 0, -1) == 0);
  // La paire de GMFSS au rang de l'interpolation, dans les deux plages.
  CHECK(lane_priority(Lane::Pair, 0, -5) == -3);
  CHECK(lane_priority(Lane::Pair, 0, -1) == 0);
  // Sans plage : tout à la même priorité.
  CHECK(lane_priority(Lane::Measure, 0, 0) == 0);
  CHECK(lane_priority(Lane::Interpolate, 0, 0) == 0);
}

TEST_CASE("Voies : --interpolate-first, l'interpolation devant l'agrandissement", "[gpu][lanes]") {
  CHECK(lane_priority(Lane::Measure, 0, -5, true) == -5);
  CHECK(lane_priority(Lane::Interpolate, 0, -5, true) == -4);
  CHECK(lane_priority(Lane::Upscale, 0, -5, true) == -3);
  // La paire de GMFSS reste en bas.
  CHECK(lane_priority(Lane::Pair, 0, -5, true) == -3);
  // Deux niveaux : la mesure et l'interpolation en haut, l'agrandissement en dessous.
  CHECK(lane_priority(Lane::Measure, 0, -1, true) == -1);
  CHECK(lane_priority(Lane::Interpolate, 0, -1, true) == -1);
  CHECK(lane_priority(Lane::Upscale, 0, -1, true) == 0);
}

}  // namespace

TEST_CASE("Voies : sur une même voie, l'ordre de la file suffit", "[gpu][lanes]") {
  LaneHazards hazards;
  CHECK(op(hazards, Lane::Upscale, {}, {kFrame}).waits.empty());
  const LaneHazards::Op span = op(hazards, Lane::Upscale, {kFrame}, {kSpan});
  CHECK(span.mark == 2);
  CHECK(span.waits.empty());
  CHECK(op(hazards, Lane::Upscale, {kSpan}, {kFrame}).waits.empty());
  CHECK(hazards.last(Lane::Upscale) == 3);
  CHECK(hazards.last(Lane::Measure) == 0);
}

TEST_CASE("Voies : lire ce qu'une autre voie a écrit attend cette écriture, une seule fois", "[gpu][lanes]") {
  LaneHazards hazards;
  CHECK(op(hazards, Lane::Measure, {}, {kFrame}).mark == 1);
  const LaneHazards::Op span = op(hazards, Lane::Upscale, {kFrame}, {kSpan});
  CHECK(span.waits == Waits{{.lane = Lane::Measure, .mark = 1}});
  // Déjà attendue par la file de l'agrandissement : pas répétée.
  CHECK(op(hazards, Lane::Upscale, {kFrame}, {kSpan}).waits.empty());
  // Une autre voie, elle, l'attend à son tour.
  CHECK(op(hazards, Lane::Interpolate, {kFrame}, {kFlow}).waits == Waits{{.lane = Lane::Measure, .mark = 1}});
}

TEST_CASE("Voies : écrire ce qu'une autre voie lit encore attend sa lecture", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});                               // Measure 1
  op(hazards, Lane::Upscale, {kFrame}, {kSpan});                          // Upscale 1 lit l'image
  const LaneHazards::Op next = op(hazards, Lane::Measure, {}, {kFrame});  // réécrite (Measure 2)
  CHECK(next.waits == Waits{{.lane = Lane::Upscale, .mark = 1}});
  // Écriture après écriture d'une autre voie : attendue aussi.
  CHECK(op(hazards, Lane::Interpolate, {}, {kSpan}).waits == Waits{{.lane = Lane::Upscale, .mark = 1}});
}

TEST_CASE("Voies : une attente par autre voie, la plus récente", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});  // Measure 1
  op(hazards, Lane::Measure, {}, {kNext});   // Measure 2
  op(hazards, Lane::Upscale, {}, {kSpan});   // Upscale 1
  const LaneHazards::Op warp = op(hazards, Lane::Interpolate, {kFrame, kNext, kSpan}, {kFlow});
  CHECK(warp.waits == Waits{{.lane = Lane::Measure, .mark = 2}, {.lane = Lane::Upscale, .mark = 1}});
  // Une ressource lue et écrite sur place par une autre voie : son écriture et ses lectures.
  const LaneHazards::Op in_place = op(hazards, Lane::Upscale, {kFlow}, {kFlow});
  CHECK(in_place.waits == Waits{{.lane = Lane::Interpolate, .mark = 1}});
}

TEST_CASE("Voies : la jointure suit le dernier travail de chaque autre voie", "[gpu][lanes]") {
  LaneHazards hazards;
  CHECK(hazards.join(Lane::Upscale).waits.empty());  // rien ailleurs
  op(hazards, Lane::Measure, {}, {kFrame});
  op(hazards, Lane::Interpolate, {}, {kFlow});
  op(hazards, Lane::Interpolate, {}, {kFlow});
  const LaneHazards::Op joined = hazards.join(Lane::Upscale);
  CHECK(joined.waits == Waits{{.lane = Lane::Measure, .mark = 1}, {.lane = Lane::Interpolate, .mark = 2}});
  CHECK(hazards.join(Lane::Upscale).waits.empty());  // déjà suivi
  // Après la jointure, lire ce que les autres voies avaient écrit n'attend plus rien.
  CHECK(op(hazards, Lane::Upscale, {kFrame, kFlow}, {kSpan}).waits.empty());
}

TEST_CASE("Voies : une adresse que toutes les voies ont déjà attendue est oubliée (A21-09)", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});
  op(hazards, Lane::Interpolate, {}, {kFlow});
  CHECK(hazards.tracked() == 2);
  hazards.join(Lane::Upscale);    // l'agrandissement suit tout
  CHECK(hazards.tracked() == 2);  // la mesure n'a pas attendu l'interpolation, ni l'inverse
  hazards.join(Lane::Measure);
  hazards.join(Lane::Interpolate);
  CHECK(hazards.tracked() == 0);
  // Oubliées sans rien changer : rien à attendre, comme avant l'oubli.
  CHECK(op(hazards, Lane::Upscale, {kFrame, kFlow}, {kSpan}).waits.empty());
}

TEST_CASE("Voies : la voie de la paire, vide, n'empêche pas l'oubli ; sa première opération suit tout",
          "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});
  op(hazards, Lane::Interpolate, {}, {kFlow});
  hazards.join(Lane::Upscale);
  hazards.join(Lane::Measure);
  hazards.join(Lane::Interpolate);
  CHECK(hazards.tracked() == 0);  // sans GMFSS, rien ne change
  // Puis GMFSS : la paire attend tout ce qui a été enfilé, oublié compris.
  const auto first = op(hazards, Lane::Pair, {kFrame}, {kSpan});
  CHECK(first.waits.size() == 3);
  CHECK(op(hazards, Lane::Pair, {kFrame}, {kSpan}).waits.empty());
}

TEST_CASE("Voies : une mémoire rendue sort de la table (A21-09)", "[gpu][lanes]") {
  LaneHazards hazards;
  for (std::uintptr_t i = 0; i < 10000; ++i) {
    const std::uintptr_t frame = 0x10000 + i * 0x100;
    op(hazards, Lane::Measure, {}, {frame});
    op(hazards, Lane::Upscale, {frame}, {kSpan});
    op(hazards, Lane::Interpolate, {kSpan}, {kFlow});
    op(hazards, Lane::Measure, {kFlow}, {});
    hazards.forget(frame);  // l'image rendue au pool, derrière toutes les voies
  }
  CHECK(hazards.tracked() <= 2);
}

}  // namespace kirari::gpu
