// Le grade avant le warp (source_grade.h) dans l'étage gpu, sur le banc sans GPU (upscale_rig.h) : un grade
// par SPAN, aucun pour un dessin tenu, les images marquées gradées pour l'écran (RingFrame::graded), et les
// tuiles de SPAN (upscale_tiles.h) qui partent de la sortie d'avant le grade, ou sur place sans lui.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/links.h"
#include "app/play/source_grade.h"
#include "core/clock.h"
#include "kernels/spec/span_tiles.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
namespace {

enum class Answer { Graded, Nothing, Refused };

TEST_CASE("Grade avant le warp : l'instantané retrouve le masque de l'image montrée par son pts", "[app]") {
  SourceGradeShare share;
  constexpr std::uint32_t generation = 3;
  share.begin_generation(generation);
  CHECK_FALSE(share.effects(generation, 1, 1'000, {1}));  // rien de noté
  for (std::int64_t i = 0; i < 8; ++i) {
    share.note_effects(generation, EffectSummary{.on = true,
                                                 .sure = 0.1 * static_cast<double>(i),
                                                 .pts_us = i * 41'708,
                                                 .epoch = 1,
                                                 .source = {static_cast<std::uint32_t>(i)}});
  }
  // Le grade va devant l'écran : l'image montrée retrouve le sien, pas celui de la dernière source.
  const auto exact = share.effects(generation, 1, 3 * 41'708, {3});
  REQUIRE(exact);
  CHECK(exact->pts_us == 3 * 41'708);
  CHECK(exact->sure == 0.1 * 3.0);
  // Une image inconnue, interpolée, d'une autre source ou d'une autre époque : aucune mesure attribuée.
  CHECK_FALSE(share.effects(generation, 1, 5, {3}));
  CHECK_FALSE(share.effects(generation, 1, kNoPts, {3}));
  CHECK_FALSE(share.effects(generation, 1, 3 * 41'708, {4}));
  CHECK_FALSE(share.effects(generation, 2, 3 * 41'708, {3}));
}

TEST_CASE("Grade avant le warp : une nouvelle génération rejette l'état et les notes de l'ancien ring",
          "[app][grade_provenance]") {
  SourceGradeShare share;
  SourceGradeState old;
  old.params.emplace();
  old.deband = true;
  const EffectSummary note{.on = true, .sure = 0.8, .pts_us = 40'000, .epoch = 1, .source = {2}};
  share.begin_generation(10);
  share.put(10, old);
  share.note_effects(10, note);
  REQUIRE(share.get(10).params);
  REQUIRE(share.effects(10, 1, 40'000, {2}));
  share.begin_generation(11);
  // Les deux fichiers peuvent recommencer par le même numéro d'époque, PTS et SourceId.
  CHECK_FALSE(share.get(10).params);
  CHECK_FALSE(share.get(11).params);
  CHECK_FALSE(share.effects(10, 1, 40'000, {2}));
  CHECK_FALSE(share.effects(11, 1, 40'000, {2}));
  share.put(10, old);  // une publication de l'ancien ring qui arrive trop tard
  share.note_effects(10, note);
  CHECK_FALSE(share.get(11).params);
  CHECK_FALSE(share.effects(11, 1, 40'000, {2}));
  SourceGradeState current;
  current.params.emplace();
  share.put(11, current);
  share.note_effects(11, note);
  REQUIRE(share.get(11).params);
  CHECK_FALSE(share.get(11).deband);
  REQUIRE(share.effects(11, 1, 40'000, {2}));
  share.clear_generation();
  share.put(11, current);
  share.note_effects(11, note);
  CHECK_FALSE(share.get(11).params);
  CHECK_FALSE(share.effects(11, 1, 40'000, {2}));
}

TEST_CASE("Grade avant le warp : une image PQ en vol garde son transfert sur une nouvelle cible SDR",
          "[app][grade_provenance]") {
  const pl_color_space source = pl_color_space_srgb;
  const pl_color_space sdr = pl_color_space_srgb;
  const auto ungraded = encoded_frame_color(source, sdr, false);
  CHECK(pl_color_space_equal(&ungraded, &source));
  const auto graded = encoded_frame_color(source, sdr, true);
  CHECK(graded.transfer == PL_COLOR_TRC_PQ);
  CHECK(graded.primaries == PL_COLOR_PRIM_BT_2020);
  pl_color_space hdr = pl_color_space_hdr10;
  hdr.hdr.max_luma = 600.0F;
  const auto same_target = encoded_frame_color(source, hdr, true);
  CHECK(pl_color_space_equal(&same_target, &hdr));
  const auto source_hdr = encoded_frame_color(hdr, sdr, false);
  CHECK(pl_color_space_equal(&source_hdr, &hdr));
}

class CountingGrader final : public SourceGrader {
 public:
  explicit CountingGrader(Answer answer) : answer_(answer) {}
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& rgb, bool /*debanded*/,
                                     const GradedSource& source) override {
    ++calls;
    grade_pts.push_back(source.pts_us);
    graded.push_back(rgb.handle);  // lu par le test une fois l'étage arrêté
    if (answer_ == Answer::Refused)
      return std::unexpected(
          Refusal{.code = RefusalCode::FeatureUnavailable, .detail = "essai", .recoverable = true});
    return answer_ == Answer::Graded;
  }
  std::atomic<int> calls{0};
  std::vector<std::int64_t> grade_pts;
  std::vector<std::uintptr_t> graded;  // les tenseurs gradés sur place

 private:
  Answer answer_;
};

// Le grade de la première source ne dit rien de celui de b : l'écran peut changer de sortie
// ou l'utilisateur couper/activer le grade pendant que la chaîne reste en avance.
class SwitchingGrader final : public SourceGrader {
 public:
  explicit SwitchingGrader(bool first_graded) : first_graded_(first_graded) {}
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/, bool /*debanded*/,
                                     const GradedSource& source) override {
    return source.pts_us == kPeriodUs ? first_graded_ : !first_graded_;
  }

 private:
  bool first_graded_;
};

class ReadbackDamagedGrader final : public SourceGrader {
 public:
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/, bool /*debanded*/,
                                     const GradedSource& source) override {
    if (source.id == SourceId{2})
      return refuse(RefusalCode::VendorCallFailed, "relecture du ring après écriture enfilée");
    return true;
  }
};

class KeyRefusingGrader final : public SourceGrader {
 public:
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/, bool /*debanded*/,
                                     const GradedSource& source) override {
    if (!source.synthetic_fraction) return true;
    ++keys;
    return false;  // la matière de la clé est encore SDR, les deux sources sont déjà PQ
  }
  int keys = 0;
};

struct GradeGmfssEngines {
  test::FakeEngine pair{
      "gmfss_pair",
      {"frames"},
      {"feature0_1", "motion0_1", "source0_2", "motion0_2", "source0_3", "motion0_3", "feature1_1",
       "motion1_1", "source1_2", "motion1_2", "source1_3", "motion1_3", "half0", "half1"}};
  test::FakeEngine fusion{"gmfss_fusion",
                          {"half0", "half1", "time", "warped0_1", "warped0_2", "warped0_3", "warped1_1",
                           "warped1_2", "warped1_3"},
                          {"out"}};
  GmfssSetup setup() { return {.use = GmfssUse::Middle, .pair = &pair, .fusion = &fusion, .max_keys = 1}; }
};

// RIFE mouvement ×2, warp après SPAN, six sources dont 3 tient le dessin de 2 : SPAN sur 1, 2, 4, 5 et 6.
// Sans SPAN (span faux) : les slots à la taille de travail.
std::vector<RingFrame> play(Rig& rig, std::shared_ptr<SourceGrader> grader, bool warp_after_span = true,
                            bool span = true) {
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);
  UpscaleSetup s = rig.setup(true);
  if (!span) {
    s.engine = nullptr;
    s.slots = rig.slots(4, kWidth, kHeight);
  }
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = warp_after_span;
  s.grader = std::move(grader);
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(10));  // six sources, une image entre chaque paire hors du dessin tenu
  rig.stage.reset();
  return rig.sink.frames();
}

// Une horloge sans valeur : la lecture (les tuiles ne servent qu'en lecture), rien n'est en retard.
struct IdleClock final : MasterClock {
  ClockSnapshot snapshot() const override { return {}; }
};

// L'écart de chaque bloc 16 × 16 de l'image de travail de 320 × 180 (20 × 12) : un dessin qui change dans le
// bloc du coin haut gauche, rien ailleurs ; chaque paire se calcule alors par tuiles.
std::vector<std::uint32_t> corner_blocks() {
  std::vector<std::uint32_t> blocks(20 * 12, 0);
  blocks[0] = 1000;
  return blocks;
}

// La grille du SPAN natif sur l'image de travail de 320 × 180 : tuiles de 64 × 16.
constexpr kernels::SpanTileGrid kTileGrid{.tile_w = 64,
                                          .tile_h = 16,
                                          .cols = 5,
                                          .rows = 12,
                                          .reach_cols = 1,
                                          .reach_rows = 1,
                                          .shift_step = 2,
                                          .scale = 2};

}  // namespace

TEST_CASE("Étage gpu : grade avant le warp, un grade par SPAN et toutes les images gradées", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == static_cast<int>(rig.backend.count("engine span")));
  CHECK(grader->calls == 5);  // le dessin tenu reprend le tampon gradé de 2
  for (const RingFrame& frame : frames) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : la reprise du SPAN gradé ne transmet pas de guide à une autre source",
          "[app][stage][effects_current]") {
  const std::uint32_t pulse_at = GENERATE(2U, 3U);
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  // Même une luma identique ne prouve pas RGB : une nouvelle source isoluminante peut commencer.
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 0, true);
  render::EffectTiles tiles;
  tiles.cols = tiles.rows = 1;
  tiles.effect = {1.0F};
  tiles.sure = {1.0F};
  tiles.span_us = kPeriodUs;
  rig.live->effect_book().add(EffectNote{.epoch = 0,
                                         .from_us = static_cast<std::int64_t>(pulse_at - 1) * kPeriodUs,
                                         .to_us = static_cast<std::int64_t>(pulse_at) * kPeriodUs,
                                         .left = {pulse_at - 1},
                                         .right = {pulse_at},
                                         .tiles = std::make_shared<const render::EffectTiles>(tiles)});
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(grader->calls == 6);
  CHECK(rig.backend.count("engine span") == 6);
  CHECK(std::ranges::find(grader->grade_pts, 3 * kPeriodUs) != grader->grade_pts.end());
}

TEST_CASE("Étage gpu : guidage sans interpolation anticipe seulement une source, sans changer les PTS",
          "[app][stage][effects_current]") {
  Rig rig;
  rig.backend.offer_cuda(true);
  rig.live->set_effect_highlights(true);
  UpscaleSetup s = rig.setup(false);
  s.engine = nullptr;
  s.slots = rig.slots(4, kWidth, kHeight);
  s.scene_map = true;  // le backend factice refuse NVOF, le lecteur doit continuer sans guide
  rig.start(std::move(s));
  rig.feed(1, 3);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(3));
  rig.stage.reset();
  const auto log = rig.backend.log();
  const auto next = std::ranges::find(log, "ingest 2");
  const auto first = std::ranges::find(log, "write 0");
  REQUIRE(next != log.end());
  REQUIRE(first != log.end());
  CHECK(next < first);
  CHECK(rig.backend.count("ingest 2") == 1);
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3"});
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 80'000, 120'000});
  CHECK_FALSE(rig.live->effect_book().for_source(0, 80'000, SourceId{2}));
  CHECK(rig.reported().empty());
}

TEST_CASE("Étage gpu : Smooth grade le futur dessin à son propre pts", "[app][stage][smooth]") {
  const std::uint32_t hold = GENERATE(2U, 4U);
  Rig rig;
  rig.live->set_keep_poses(false);
  for (std::uint32_t k = 1; k < hold; ++k) rig.backend.score(SourceId{k}, SourceId{k + 1}, 0.0, 10);
  for (std::uint32_t k = 3; k <= hold; ++k) rig.backend.score(SourceId{2}, SourceId{k}, 0.0, 10);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.smooth_drawings = true;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, hold + 2);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(1 + 2 * (hold - 1) + 2 + 2));
  rig.stage.reset();
  CHECK(grader->grade_pts ==
        std::vector<std::int64_t>{kPeriodUs, (hold + 1) * kPeriodUs, (hold + 2) * kPeriodUs});
}

TEST_CASE("Étage gpu : SPAN de B sans slot, le grade et les passes RIFE gardent leur place", "[app][stage]") {
  const bool ahead = GENERATE(false, true);
  INFO("SPAN de B en avance : " << ahead);
  Rig rig;
  rig.live->set_keep_poses(false);
  rig.backend.motion_max(40.0F);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.rife_at_slot = true;
  s.span_b_ahead = ahead;
  s.warp_after_span = true;
  s.grader = grader;
  rig.start(std::move(s));

  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // le seul slot est pris par A
  REQUIRE(logged(rig, "rife_input"));
  if (ahead) {
    REQUIRE(logged(rig, "engine span", 2));
  } else {
    CHECK(rig.backend.count("engine span") == 1);
  }
  CHECK(rig.backend.count("engine rife_motion") == 0);
  CHECK(grader->calls == 1);  // B sera gradée à l'endroit habituel
  REQUIRE(rig.collect(5));    // rend le slot de A, laisse sortir B et les trois instants intermédiaires
  rig.stage.reset();
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 50'000, 60'000, 70'000, 80'000});
  using Pair = std::pair<std::uint32_t, std::uint32_t>;
  CHECK(rig.backend.warp_pairs() == std::vector<Pair>{{1, 2}, {1, 2}, {1, 2}});
  CHECK(rig.backend.count("engine span") == 2);
  CHECK(rig.backend.count("engine rife_motion") == 3);
  CHECK(rig.backend.rife_ts() == std::vector<float>{0.5F, 0.25F, 0.75F});
  CHECK(grader->calls == 2);
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : un refus du SPAN de B sans slot est attribué à SPAN", "[app][stage]") {
  using namespace std::chrono_literals;
  Rig rig;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.rife_at_slot = true;
  s.span_b_ahead = true;
  s.warp_after_span = true;
  rig.start(std::move(s));
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.backend.refuse_engine("span");
  rig.feed(2, 2);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  rig.stage.reset();
  const auto reported = rig.reported();
  REQUIRE(reported.size() == 1);
  CHECK(blamed_stage_key(reported[0].key) == kSpanRefusalKey);
  CHECK(rig.sink.frames().size() == 1);  // aucun slot de plus n'a été promis
  CHECK(rig.backend.count("engine rife_motion") == 0);
}

TEST_CASE("Étage gpu : grade avant le warp, rien à grader, l'écran garde le grade", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Nothing);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == 5);
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

TEST_CASE("Étage gpu : une transition du grade ne mélange jamais deux domaines RGB",
          "[app][stage][grade_domain]") {
  const bool first_graded = GENERATE(false, true);
  INFO("première source gradée : " << first_graded);
  Rig rig;
  rig.live->set_keep_poses(false);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.grader = std::make_shared<SwitchingGrader>(first_graded);
  rig.start(std::move(s));
  rig.feed(1, 3);
  REQUIRE(rig.collect(5));
  rig.stage.reset();
  REQUIRE(rig.reported().empty());
  const auto frames = rig.sink.frames();
  REQUIRE(pts_of(frames) == std::vector<std::int64_t>{40'000, 60'000, 80'000, 100'000, 120'000});
  // Répéter a (et sa couleur réelle) le temps de cet intervalle est le repli sans nouveau tampon.
  CHECK(frames[0].graded == first_graded);
  CHECK(frames[1].left == SourceId{1});
  CHECK(frames[1].right == SourceId{1});
  CHECK(frames[1].graded == first_graded);
  CHECK(frames[1].repeated);
  CHECK(frames[2].graded != first_graded);
  CHECK(frames[3].left == SourceId{2});
  CHECK(frames[3].right == SourceId{3});
  CHECK(frames[3].graded != first_graded);
  const auto warps = rig.backend.warp_pairs();
  CHECK(std::ranges::none_of(warps, [](const auto& pair) { return pair.first == 1 && pair.second == 2; }));
}

TEST_CASE("Étage gpu : les clés GMFSS partagent le domaine couleur des deux sources affichées",
          "[app][stage][grade_domain][gmfss]") {
  const bool early = GENERATE(false, true);
  INFO("clés calculées en avance : " << early);
  Rig rig;
  GradeGmfssEngines engines;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.gmfss = engines.setup();
  s.rife_at_slot = !early;
  s.warp_after_span = true;
  s.grader = grader;
  rig.backend.motion_max(40.0F);
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(13));
  rig.stage.reset();
  REQUIRE(rig.reported().empty());
  const auto keys = rig.backend.count("engine gmfss_fusion");
  REQUIRE(keys >= 2);
  const auto frames = rig.sink.frames();
  const bool graded_sources = frames.front().graded;
  CHECK(std::ranges::all_of(frames, [=](const RingFrame& frame) { return frame.graded == graded_sources; }));
  // Une clé synthétique est gradée avec son propre instant (pas le PTS d'une source). Si toute la chaîne
  // conserve le domaine source jusqu'à l'écran, aucune clé ne doit être gradée ; sinon elles le sont toutes.
  const auto graded_keys = std::ranges::count(grader->grade_pts, kNoPts);
  CHECK(graded_keys >= 0);
  CHECK(static_cast<std::size_t>(graded_keys) == (graded_sources ? keys : 0));
}

TEST_CASE("Étage gpu : une clé GMFSS non gradée ne se mélange pas à deux sources PQ",
          "[app][stage][grade_key_domain]") {
  const bool early = GENERATE(false, true);
  Rig rig;
  GradeGmfssEngines engines;
  auto grader = std::make_shared<KeyRefusingGrader>();
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.gmfss = engines.setup();
  s.rife_at_slot = !early;
  s.warp_after_span = true;
  s.grader = grader;
  rig.backend.motion_max(40.0F);
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(13));
  rig.stage.reset();
  REQUIRE(rig.reported().empty());
  REQUIRE(grader->keys >= 2);
  const auto frames = rig.sink.frames();
  CHECK(std::ranges::all_of(frames, [](const RingFrame& frame) { return frame.graded; }));
  // Le repli garde a aux instants des clés refusées, plutôt que publier M SDR marquée PQ.
  const auto repeats = std::ranges::count_if(frames, [](const RingFrame& frame) {
    return frame.repeated && frame.left == frame.right && frame.t_num == 0;
  });
  CHECK(repeats >= grader->keys);
}

TEST_CASE("Étage gpu : refus de relecture du grade après écriture ne publie aucun tampon incertain",
          "[app][stage][grade_readback]") {
  using namespace std::chrono_literals;
  Rig rig;
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.grader = std::make_shared<ReadbackDamagedGrader>();
  rig.start(std::move(s));
  rig.feed(1, 3);
  REQUIRE(rig.collect(1));
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  rig.stage.reset();
  const auto reported = rig.reported();
  REQUIRE(reported.size() == 1);
  CHECK(reported.front().code == RefusalCode::VendorCallFailed);
  CHECK_FALSE(reported.front().recoverable);
  CHECK(rig.sink.frames().size() == 1);
  CHECK(rig.backend.warp_pairs().empty());
}

TEST_CASE("Étage gpu : sans grade source, SPAN et RIFE continuent et l'écran reçoit du RGB non gradé",
          "[app][stage]") {
  Rig rig;
  const std::vector<RingFrame> frames = play(rig, nullptr);
  REQUIRE(frames.size() == 10);
  CHECK(rig.reported().empty());
  CHECK(rig.backend.count("engine span") > 0);
  CHECK(rig.backend.count("engine rife_motion") > 0);
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
  CHECK(std::ranges::any_of(frames, [](const RingFrame& f) { return f.left != f.right; }));
}

TEST_CASE("Étage gpu : grade avant le warp refusé, l'étage cesse de grader et la lecture continue",
          "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Refused);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == 1);
  CHECK(rig.reported().empty());
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

TEST_CASE("Étage gpu : grade avant le warp sans SPAN, chaque source copiée puis gradée", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader, false, false);
  CHECK(grader->calls == 6);  // une copie par source, dessin tenu compris : RIFE lit les sources, pas elles
  for (const RingFrame& frame : frames) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : grade avant le warp sans warp après SPAN, l'écran grade", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader, false);
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

// L'essai du PC du 19 novembre : SPAN natif en 4K, warp après SPAN, grade avant le warp ; aucune image par
// tuiles, le grade réécrivant sur place la sortie d'avant. Elle est maintenant copiée avant le grade, et les
// tuiles partent de la copie : dès la troisième source (la première n'a pas d'avant, la deuxième suit un
// grade sans copie), jamais d'un tampon gradé. La plaque de décor allumée ne les coupe plus (elle réécrit la
// sortie comme le grade, docs/calques.md) ; sans carte, elle ne tourne pas.
TEST_CASE("Étage gpu : grade avant le warp, les tuiles de SPAN partent de la sortie d'avant le grade",
          "[app][stage]") {
  const bool plate = GENERATE(false, true);
  INFO("plaque " << plate);
  Rig rig;
  IdleClock clock;
  rig.span.offer_tiles(kTileGrid);
  rig.backend.offer_blocks(corner_blocks(), 20);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.grader = grader;
  s.span_reuse.tiles = true;
  s.clock = &clock;
  s.layers = {.plate = plate};
  rig.start(std::move(s), &clock);
  rig.feed(1, 6);
  REQUIRE(rig.collect(11));  // six sources et une image entre chaque paire
  rig.stage.reset();
  CHECK(grader->calls == 6);
  // Sources 3 à 6, chacune avec la mesure de sa paire.
  const std::vector<std::uintptr_t>& from = rig.span.tiles_from();
  CHECK(from.size() == 4);
  for (const std::uintptr_t handle : from) {
    CHECK(handle != 0U);
    CHECK(std::ranges::find(grader->graded, handle) == grader->graded.end());
  }
}

// SPAN seul, sans interpolation : l'écran grade, et les tuiles se font sur place, dans la sortie qui tient
// déjà celle d'avant (aucun tenseur d'avant donné au moteur).
TEST_CASE("Étage gpu : SPAN seul, les tuiles se font sur place", "[app][stage]") {
  Rig rig;
  IdleClock clock;
  rig.span.offer_tiles(kTileGrid);
  rig.backend.offer_blocks(corner_blocks(), 20);
  UpscaleSetup s = rig.setup(false);
  s.grader = std::make_shared<CountingGrader>(Answer::Graded);
  s.span_reuse.tiles = true;
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 6);
  REQUIRE(rig.collect(6));
  rig.stage.reset();
  const std::vector<std::uintptr_t>& from = rig.span.tiles_from();
  CHECK(from.size() == 5);  // sources 2 à 6
  for (const std::uintptr_t handle : from) CHECK(handle == 0U);
}

}  // namespace kirari::app::play
