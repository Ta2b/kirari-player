// L'étage gpu, ce qu'il paie et ce qu'il écrit dans deux cas du Rapide (audit 09) : RIFE mouvement sans
// « garder les poses » à un seul instant hors du milieu (B09-01), et DistilDRBA dont la sortie chargée
// d'écrire b passe en retard pendant qu'elle attend un slot (B09-03) ; et la première paire d'un plan avec
// les poses, qui attend sa propre mesure (C09-04).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/layer_plan.h"
#include "app/play/live_settings.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_flow.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
using namespace std::chrono_literals;

namespace {

// Une horloge que le test déplace pendant que le thread gpu la lit (comme late_fate_stage_test.cpp).
struct JumpClock final : MasterClock {
  mutable std::mutex mutex;
  ClockSnapshot value;
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return value;
  }
  void jump(std::int64_t media_us) {
    const std::scoped_lock lock(mutex);
    value.media_us = media_us;
    value.host_us = host_now_us();
  }
};

}  // namespace

TEST_CASE(
    "Étage gpu : RIFE mouvement sans poses, un instant hors du milieu, une seule passe par paire (B09-01)",
    "[app][stage]") {
  Rig rig;
  rig.live->set_keep_poses(false);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 2});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 5);  // quatre paires : t = 2/3, puis 1/3 et la source, deux fois
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2-3", "3", "3-4", "4-5", "5"});
  CHECK(rig.backend.count("warp_blend") == 4);
  // Avant : 8 (la passe du milieu, que rien ne lisait, puis celle de l'instant).
  CHECK(rig.backend.count("engine rife_motion") == 4);
}

// L'encodage gardé par le RIFE fusionné : l'étage annonce au moteur un autre instant des mêmes images
// (next_times_only) et la paire qui suit (next_pair_follows), jamais à travers une coupe ou une paire
// sautée.
TEST_CASE("Étage gpu : RIFE ×3, l'encodage repris aux instants suivants et à la paire qui suit",
          "[app][stage]") {
  const int lanes = GENERATE(1, 3);  // un ou deux tampons d'entrée à tour de rôle
  Rig rig;
  rig.backend.offer_lanes(lanes);
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 4);  // trois paires, deux instants chacune
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  INFO(lanes << " voie(s)");
  CHECK(rig.backend.count("engine rife") == 6);
  CHECK(rig.rife.times_only() == 3);  // le second instant de chaque paire
  CHECK(rig.rife.follows() == 2);     // le premier instant de (2,3) et de (3,4)
}

TEST_CASE("Étage gpu : cache de traits RIFE ×8 après un instant annulé et un seek sur les mêmes images",
          "[app][stage][rife-features]") {
  using Request = gpu::RifeFeatureRequest;
  Rig rig;
  rig.start(rig.setup(true, Factor{8, 1}, 2));
  rig.feed(1, 2);
  REQUIRE(rig.collect(2, false));  // la source et le premier instant occupent les deux slots
  REQUIRE(rig.stage->post(Flush{.epoch = 1}));
  rig.feed(1, 3, 1);  // la même paire, relue depuis le début
  rig.release_all();
  REQUIRE(rig.collect(19));
  rig.stage.reset();

  std::vector<Request> expected{Request::NewPair, Request::NewPair};
  expected.insert(expected.end(), 6, Request::SamePair);
  expected.push_back(Request::Following);
  expected.insert(expected.end(), 6, Request::SamePair);
  CHECK(rig.rife.feature_requests() == expected);
}
TEST_CASE("Étage gpu : le cache de traits RIFE se limite au facteur actif ×8",
          "[app][stage][rife-features]") {
  using Request = gpu::RifeFeatureRequest;
  Rig rig;
  rig.start(rig.setup(true, Factor{3, 1}));
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  CHECK(rig.rife.feature_requests() == std::vector<Request>(4, Request::Disabled));
}

TEST_CASE("Étage gpu : RIFE ×2, l'encodage de B repris pour A, oublié à la coupe", "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{3}, SourceId{4}, 0.5, 1000);  // coupe de scène : (3,4) sans passe
  rig.start(rig.setup(true));
  rig.feed(1, 6);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "4-5", "5", "5-6", "6"});
  CHECK(rig.backend.count("engine rife") == 4);
  CHECK(rig.rife.times_only() == 0);  // un instant par paire
  // (2,3) suit (1,2) et (5,6) suit (4,5) ; (4,5) ne suit rien, la passe d'avant était (2,3).
  CHECK(rig.rife.follows() == 2);
}

// Rapide à pas constant N = 2 : (2, 3) est un dessin tenu, l'instant t = 1/2 de la paire (1, 2) doit écrire
// b. Il est jugé Write, attend le seul slot, puis passe en retard pendant l'attente : Late. La source 2,
// encore à l'heure, doit alors s'écrire ; avant, elle sortait Same et 2 n'était jamais montrée.
TEST_CASE(
    "Étage gpu : DistilDRBA, b tenue passée en retard en attendant un slot, la source 2 s'écrit (B09-03)",
    "[app][stage]") {
  Rig rig;
  JumpClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 20'000, host_now_us());
  rig.live->set_steady(true, {.vrr = true, .hz = 50.0}, 25.0, {.a = 500.0, .b = 500.0});
  REQUIRE(rig.live->steady_active());
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);  // (b, après) tenu
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  s.skip_held = true;
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // la source 1 tient le seul slot
  rig.feed(3, 3);                  // la paire (1, 2) se prépare à l'heure, b attend le slot
  // Les mesures de (2, 3) relues : la paire (1, 2) est décidée. Que l'horloge saute avant ou après le premier
  // jugement de b, la source 2 doit s'écrire.
  REQUIRE(logged(rig, "scores_take"));
  clock.jump(70'000);  // l'instant 1/2 (60 000) est passé, la source 2 (80 000) ne l'est pas
  rig.release_all();
  rig.feed(4, 5);
  (void)rig.collect(4, true, 1500ms);
  rig.stage.reset();
  const std::vector<std::string> shape = shape_of(rig.sink.frames());
  REQUIRE(shape.size() >= 2);
  CHECK(shape[1] == "2");
}

TEST_CASE("Étage gpu : RIFE mouvement avec poses, la première paire d'un plan attend sa mesure (C09-04)",
          "[app][stage]") {
  // Un plan qui commence en mouvement fort : sans paire d'avant pour décider, la première paire mesure le
  // sien et a RIFE à chaque instant, au lieu du milieu extrapolé (contours doublés).
  Rig rig;
  rig.live->set_keep_poses(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  // (1,2) : le milieu, sa mesure attendue (forte), RIFE à 1/3 et 2/3. (2,3) décide sur le résultat déjà
  // relu de (1,2) : de même, sans nouvelle mesure de (1,2).
  CHECK(rig.backend.count("engine rife_motion") == 3 + 3);
  CHECK(rig.backend.count("flow_max_start") == 2);
  CHECK(rig.backend.count("flow_max_take") == 1);
  CHECK(rig.backend.count("flow_max_now") == 0);
}

TEST_CASE("Étage gpu : RIFE mouvement avec poses, le milieu d'une paire forte après un dessin tenu suit RIFE",
          "[app][stage]") {
  // Dessin en deux qui bouge vite : (1,2) forte, (2,3) tenue, (3,4) forte. Les instants 1/4 et 3/4 de (3,4)
  // sont RIFE à l'instant exact ; le milieu gardait les poses (b dès 1/2) et l'image à 3/4 reculait.
  Rig rig;
  rig.live->set_keep_poses(true);
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);  // dessin tenu
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(rig.backend.count("warp_blend_poses") + rig.backend.count("warp_blend_poses_ring") == 0);
}

// Passes à l'arrivée (upscale_early.cpp) : une paire forte enfile toutes ses passes RIFE avant d'avoir un
// slot pour sa première image ; avec --rife-at-slot, chacune attend le sien. Les images écrites et le nombre
// de passes sont les mêmes.
TEST_CASE("Étage gpu : RIFE mouvement fort, les passes de la paire enfilées avant son slot", "[app][stage]") {
  const bool at_slot = GENERATE(false, true);
  INFO((at_slot ? "--rife-at-slot" : "à l'arrivée"));
  Rig rig;
  rig.live->set_keep_poses(false);
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.rife_at_slot = at_slot;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // la source 1 tient le seul slot
  if (!at_slot) {
    // (1,2) : le milieu, sa mesure (forte), puis RIFE à 1/4 et 3/4, tout cela sans slot.
    REQUIRE(logged(rig, "engine rife_motion", 3));
    CHECK(rig.backend.count("warp_blend") == 0);
  }
  rig.feed(3, 3);
  REQUIRE(rig.collect(9));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "1-2", "1-2", "2", "2-3", "2-3", "2-3", "3"});
  // (2,3) suit une paire forte : RIFE d'emblée aux trois instants, sans milieu.
  CHECK(rig.backend.count("engine rife_motion") == 3 + 3);
  CHECK(rig.backend.count("warp_blend") == 6);
}

TEST_CASE("Étage gpu : une plaque présentée ne devient pas la source du RIFE sans carte suivante",
          "[app][stage][plate_feedback]") {
  namespace ref = kernels::ref;
  enum class GradeMode { Screen, Inactive, Active, Refused };
  const auto grade_mode =
      GENERATE(GradeMode::Screen, GradeMode::Inactive, GradeMode::Active, GradeMode::Refused);
  struct Grader final : SourceGrader {
    explicit Grader(GradeMode selected) : mode(selected) {}
    std::expected<bool, Refusal> grade(gpu::KernelOps&, const gpu::Tensor&, bool,
                                       const GradedSource& source) override {
      called.push_back(source.id.value);
      if (mode == GradeMode::Refused && source.id.value == 3)
        return std::unexpected(Refusal{.code = RefusalCode::VendorCallFailed,
                                       .detail = "grade factice refusé avant écriture sur la source 3",
                                       .recoverable = true});
      return mode == GradeMode::Active;
    }
    GradeMode mode;
    std::vector<std::uint32_t> called;
  };
  // Un vrai affinage CPU de deux images translatées, avec le biais du flot de NVOF ; ce n'est pas une
  // décision de plaque injectée dans l'étage. SceneMap et LayerStage prennent leurs décisions normales.
  constexpr double tx = 3.0;
  constexpr double ty = 0.5;
  const auto pixel = [](double x, double y) {
    const double v = 128.0 + 40.0 * std::sin(0.21 * x + 0.05 * y) + 30.0 * std::sin(0.13 * y - 0.07 * x) +
                     20.0 * std::sin(0.31 * x + 0.27 * y);
    return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
  };
  kernels::Plane<std::uint8_t> a(kWidth, kHeight), b(kWidth, kHeight);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      a.at(x, y) = pixel(x + 0.5, y + 0.5);
      b.at(x, y) = pixel(x + 0.5 - tx, y + 0.5 - ty);
    }
  }
  kernels::Plane<ref::FlowVector> flow(kernels::scene_flow_cells(kWidth), kernels::scene_flow_cells(kHeight));
  for (auto& v : flow.data)
    v = {.x = static_cast<std::int16_t>(std::lround((tx + 0.6) * 32.0)),
         .y = static_cast<std::int16_t>(std::lround(ty * 32.0))};
  const kernels::Plane<std::uint8_t> cost(flow.width, flow.height, 10);
  const auto tiles = ref::scene_tile_sums(a, b, flow, cost, 1);
  REQUIRE(tiles);
  auto camera = ref::scene_camera_of(*tiles);
  const auto request = ref::scene_camera_request(camera);
  REQUIRE(request);
  const auto refined = ref::scene_camera_refine(a, b, *request);
  REQUIRE(refined);
  ref::scene_camera_apply(camera, *refined);
  ref::SceneHistory history;
  REQUIRE(plan_layers(ref::scene_motion_of(*tiles, history, camera), kWidth, kHeight));

  struct Run {
    std::vector<RingFrame> frames;
    std::vector<test::FakeBackend::WarpRead> reads;
    std::vector<std::uint32_t> plates;
    std::vector<test::RingWritten> written;
    std::vector<std::uint32_t> graded;
  };
  const auto run = [&](bool plate) {
    Rig rig;
    rig.live->set_keep_poses(false);
    rig.backend.offer_scene(SourceId{.value = 1}, SourceId{.value = 2}, *tiles, *refined);
    rig.backend.offer_scene(SourceId{.value = 2}, SourceId{.value = 3}, *tiles, *refined);
    // La carte 3→4 n'est jamais prête. Une vraie lecture de secours, avec et sans plaque.
    UpscaleSetup s = rig.setup(true);
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.warp_after_span = true;
    s.scene_map = true;
    s.layers.plate = plate;
    const auto grader = std::make_shared<Grader>(grade_mode);
    if (grade_mode != GradeMode::Screen) s.grader = grader;
    // Les scores factices sont de mouvement : Smooth n'intervient pas, mais son avance attend les
    // quatre sources pour lancer NVOF sans dépendre de l'ordonnancement du thread de test.
    s.smooth_drawings = true;
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
    REQUIRE(rig.collect(7));
    rig.stage.reset();
    REQUIRE(rig.backend.count("scene_flow_start 3 4") == 1);
    return Run{rig.sink.frames(), rig.backend.warp_reads(), rig.backend.plate_writes(), rig.backend.written(),
               grader->called};
  };

  const Run off = run(false);
  const Run on = run(true);
  REQUIRE(off.plates.empty());
  const bool may_present = grade_mode == GradeMode::Screen || grade_mode == GradeMode::Inactive;
  const std::vector<std::uint32_t> expected_plates =
      may_present ? std::vector<std::uint32_t>{3} : std::vector<std::uint32_t>{};
  REQUIRE(on.plates == expected_plates);  // Refresh sur 1→2, Use sur 2→3, aucun Use sur 3→4.
  CHECK(shape_of(on.frames) == shape_of(off.frames));
  CHECK(pts_of(on.frames) == pts_of(off.frames));
  CHECK(on.graded == off.graded);  // même nombre et ordre des grades sources, jamais un second rendu au PTS 3
  REQUIRE(on.frames.size() == off.frames.size());
  std::vector<std::uint32_t> presented;
  for (std::size_t i = 0; i < on.frames.size(); ++i) {
    const auto& f = on.frames[i];
    CHECK(f.graded == off.frames[i].graded);
    const auto write = std::ranges::find_if(on.written, [&](const test::RingWritten& w) {
      return w.slot == f.slot && w.signal_value == f.ready_value;
    });
    REQUIRE(write != on.written.end());
    if (write->plated) {
      CHECK(f.left == f.right);
      CHECK(write->source == f.left.value);
      presented.push_back(f.left.value);
    }
  }
  CHECK(presented == expected_plates);  // la copie plaquée est réellement lue pour le slot source 3
  CHECK(std::ranges::none_of(off.written, [](const auto& w) { return w.plated; }));
  const auto fallback = [](const Run& r) {
    std::vector<test::FakeBackend::WarpRead> reads;
    for (const auto& read : r.reads) {
      if (read.left == 3 && read.right == 4) reads.push_back(read);
    }
    return reads;
  };
  const auto expected = fallback(off);
  const auto actual = fallback(on);
  REQUIRE(expected.size() == 1);
  REQUIRE(actual.size() == 1);
  REQUIRE_FALSE(expected.front().left_plated);
  REQUIRE_FALSE(expected.front().right_plated);
  CHECK_FALSE(actual.front().left_plated);
  CHECK_FALSE(actual.front().right_plated);
  CHECK(actual == expected);
}

}  // namespace kirari::app::play
