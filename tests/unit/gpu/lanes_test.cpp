// Dependencies between a backend's lanes (gpu/lanes.h), without a GPU: which waits an operation places before
// it, depending on what it reads and writes and what the other lanes have done.
#include "gpu/lanes.h"

#include <array>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu {
namespace {

using Waits = LaneHazards::Waits;

constexpr std::uintptr_t kFrame = 0x1000;  // ingested frame
constexpr std::uintptr_t kSpan = 0x2000;   // SPAN output
constexpr std::uintptr_t kFlow = 0x3000;   // RIFE flow
constexpr std::uintptr_t kNext = 0x4000;   // image suivante

LaneHazards::Op op(LaneHazards& hazards, Lane lane, std::initializer_list<std::uintptr_t> reads,
                   std::initializer_list<std::uintptr_t> writes) {
  return hazards.access(lane, std::span(reads.begin(), reads.size()),
                        std::span(writes.begin(), writes.size()));
}

TEST_CASE("Voies : la mesure d'abord, puis l'agrandissement, puis l'interpolation", "[gpu][lanes]") {
  // Ada's range under CUDA: 0 the lowest, -5 the highest.
  CHECK(lane_priority(Lane::Measure, 0, -5) == -5);
  CHECK(lane_priority(Lane::Upscale, 0, -5) == -4);
  CHECK(lane_priority(Lane::Interpolate, 0, -5) == -3);
  // A two-level range: measurement and upscaling share the top, interpolation below.
  CHECK(lane_priority(Lane::Measure, 0, -1) == -1);
  CHECK(lane_priority(Lane::Upscale, 0, -1) == -1);
  CHECK(lane_priority(Lane::Interpolate, 0, -1) == 0);
  // The GMFSS pair at the rank of interpolation, in both ranges.
  CHECK(lane_priority(Lane::Pair, 0, -5) == -3);
  CHECK(lane_priority(Lane::Pair, 0, -1) == 0);
  // Without a range: everything at the same priority.
  CHECK(lane_priority(Lane::Measure, 0, 0) == 0);
  CHECK(lane_priority(Lane::Interpolate, 0, 0) == 0);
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
  // Already awaited by the upscaling queue: not repeated.
  CHECK(op(hazards, Lane::Upscale, {kFrame}, {kSpan}).waits.empty());
  // Another lane, however, waits for it in turn.
  CHECK(op(hazards, Lane::Interpolate, {kFrame}, {kFlow}).waits == Waits{{.lane = Lane::Measure, .mark = 1}});
}

TEST_CASE("Voies : écrire ce qu'une autre voie lit encore attend sa lecture", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});                               // Measure 1
  op(hazards, Lane::Upscale, {kFrame}, {kSpan});                          // Upscale 1 reads the frame
  const LaneHazards::Op next = op(hazards, Lane::Measure, {}, {kFrame});  // rewritten (Measure 2)
  CHECK(next.waits == Waits{{.lane = Lane::Upscale, .mark = 1}});
  // Write after a write from another lane: awaited too.
  CHECK(op(hazards, Lane::Interpolate, {}, {kSpan}).waits == Waits{{.lane = Lane::Upscale, .mark = 1}});
}

TEST_CASE("Voies : une attente par autre voie, la plus récente", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});  // Measure 1
  op(hazards, Lane::Measure, {}, {kNext});   // Measure 2
  op(hazards, Lane::Upscale, {}, {kSpan});   // Upscale 1
  const LaneHazards::Op warp = op(hazards, Lane::Interpolate, {kFrame, kNext, kSpan}, {kFlow});
  CHECK(warp.waits == Waits{{.lane = Lane::Measure, .mark = 2}, {.lane = Lane::Upscale, .mark = 1}});
  // A resource read and written in place by another lane: its write and its reads.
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
  CHECK(hazards.join(Lane::Upscale).waits.empty());  // already followed
  // After the join, reading what the other lanes had written no longer waits for anything.
  CHECK(op(hazards, Lane::Upscale, {kFrame, kFlow}, {kSpan}).waits.empty());
}

TEST_CASE("Voies : une adresse que toutes les voies ont déjà attendue est oubliée (A21-09)", "[gpu][lanes]") {
  LaneHazards hazards;
  op(hazards, Lane::Measure, {}, {kFrame});
  op(hazards, Lane::Interpolate, {}, {kFlow});
  CHECK(hazards.tracked() == 2);
  hazards.join(Lane::Upscale);    // upscaling follows everything
  CHECK(hazards.tracked() == 2);  // measurement did not wait for interpolation, nor the reverse
  hazards.join(Lane::Measure);
  hazards.join(Lane::Interpolate);
  CHECK(hazards.tracked() == 0);
  // Forgotten without changing anything: nothing to wait for, as before forgetting.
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
  CHECK(hazards.tracked() == 0);  // without GMFSS, nothing changes
  // Then GMFSS: the pair waits for everything that was queued, forgotten ones included.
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
    hazards.forget(frame);  // the frame given back to the pool, behind all lanes
  }
  CHECK(hazards.tracked() <= 2);
}

}  // namespace kirari::gpu
