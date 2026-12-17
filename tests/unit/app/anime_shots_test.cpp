// Méga plan A2 (--anime-shots) : la méthode « HDR anime » décidée par plan, glissée aux coupes
// (anime_shots.h), et l'exposition reçue par le grade (GradeParams::an_lift).
#include "chain/plan/anime_shots.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "app/play/live/chain.h"
#include "app/play/settings/settings.h"
#include "render/grade_params.h"

namespace kirari::app::play {
namespace {

using Catch::Approx;

media::Shot shot_of(float apl) {
  media::Shot s;
  s.meta.apl_mean_nits = apl;
  return s;
}

// Un plan de start_us à end_us, à la lumière apl et lit dès sa première image.
media::Shot shot_at(std::int64_t start_us, std::int64_t end_us, float apl, float lit = 0.1F,
                    bool cut = true) {
  media::Shot s;
  s.start_us = start_us;
  s.end_us = end_us;
  s.first.apl_nits = apl;
  s.first.lit = lit;
  s.last = s.first;
  s.cut_before = cut;
  return s;
}

render::GradeContext pq_context() {
  return render::GradeContext{.route = core::HdrMode::Native,
                              .source_hdr = false,
                              .output_pq = true,
                              .enabled = true,
                              .peak_nits = 1000.0};
}

}  // namespace

TEST_CASE("anime par plan : la série est la médiane des APL connues", "[app][anime]") {
  CHECK(series_apl_of({}) == 0.0);
  CHECK(series_apl_of({shot_of(10.0F), shot_of(0.0F), shot_of(80.0F), shot_of(30.0F)}) == Approx(30.0));
}

TEST_CASE("anime par plan : la série des noirs profonds change à une coupe seulement", "[app][anime]") {
  double shown = 0.0;
  CHECK_FALSE(series_at_cut(40.0, shown, false));  // la pré-analyse l'affine au milieu d'un plan : rien
  CHECK(shown == 0.0);
  CHECK(series_at_cut(40.0, shown, true));
  CHECK(shown == 40.0);
  CHECK_FALSE(series_at_cut(40.3, shown, true));  // moins de 1 % : rien à refaire
  CHECK(shown == 40.0);
  CHECK_FALSE(series_at_cut(60.0, shown, false));
  CHECK(series_at_cut(60.0, shown, true));
  CHECK(shown == 60.0);
}

TEST_CASE("anime par plan : une coupe change à l'image de coupe, sans glissé après elle", "[app][anime]") {
  AnimeGlide glide;
  CHECK_FALSE(glide.known());
  const AnimeShotLook dark{.light = {.apl_nits = 10.0, .lit = 0.0}};
  const AnimeShotLook bright{.light = {.apl_nits = 90.0, .lit = 0.4}};
  glide.aim(dark, 1'000'000, true);  // le premier plan
  CHECK(glide.at(1'000'000) == dark);
  CHECK_FALSE(glide.gliding(1'000'000));
  glide.aim(bright, 2'000'000, true);  // la coupe : aussitôt
  CHECK_FALSE(glide.gliding(2'000'000));
  CHECK(glide.at(2'000'000) == bright);
  // B42-08 : le même plan mieux connu (ou la jointure de deux analyses) glisse vers sa nouvelle valeur ; le
  // glissé n'avait jamais lieu.
  AnimeShotLook better = bright;
  better.light.apl_nits = 70.0;
  glide.aim(better, 2'100'000, false);
  CHECK(glide.gliding(2'100'000));
  CHECK(glide.at(2'100'000) == bright);
  const AnimeShotLook half = glide.at(2'100'000 + (kAnimeGlideUs / 2));
  CHECK(half.light.apl_nits < 90.0);
  CHECK(half.light.apl_nits > 70.0);
  CHECK_FALSE(glide.gliding(2'100'000 + kAnimeGlideUs));
  CHECK(glide.at(2'100'000 + kAnimeGlideUs) == better);
  // La même valeur visée de nouveau ne relance rien.
  glide.aim(better, 2'500'000, false);
  CHECK_FALSE(glide.gliding(2'500'000));
}

// C41-01 : l'exposition par plan est retirée ; les surfaces gardent le même relèvement quelle que soit la
// lumière du plan.
TEST_CASE("anime par plan : les surfaces gardent le relèvement fixe, quelle que soit la scène",
          "[app][anime]") {
  render::GradeSettings s;
  for (const double apl : {5.0, 30.0, 150.0}) {
    s.scene_light = render::SceneLight{.apl_nits = apl, .lit = 0.1};
    const auto decision = render::decide_grade(s, pq_context());
    REQUIRE(decision.has_value());
    CHECK(decision->params.an_lift == render::kAnimeLift);
  }
}

TEST_CASE("anime par plan : en HDR, la luminosité ne suit ni le plan ni la scène ; en SDR, la marge seule",
          "[app][anime]") {
  // Retour d'essai de la rc.4 : l'exposition par plan et la marge des éclats selon la scène, amplifiées par
  // la pile de LUT, faisaient sauter un même décor d'un plan à l'autre. La dalle limite les scènes claires.
  PlaySettings s;
  s.hdr_native = true;
  const render::GradeChoice still = grade_of(s, 1000);
  REQUIRE(still.pq.has_value());
  REQUIRE(still.sdr_anime.has_value());
  s.grade_values.scene_light = render::SceneLight{.apl_nits = 150.0, .lit = 0.6};  // une scène très claire
  const render::GradeChoice bright = grade_of(s, 1000);
  REQUIRE(bright.pq.has_value());
  REQUIRE(bright.sdr_anime.has_value());
  CHECK(bright.pq->an_lift == Approx(render::kAnimeLift));
  CHECK(bright.pq->fs_apl < 0.0);  // clé inconnue : la marge des éclats au pic
  CHECK(*bright.pq == *still.pq);
  // La sortie SDR garde la marge des éclats par plan ; ses surfaces ne bougent pas (C41-01).
  CHECK(bright.sdr_anime->an_lift == still.sdr_anime->an_lift);
  CHECK(bright.sdr_anime->tm_white == still.sdr_anime->tm_white);
  CHECK(bright.sdr_anime->tm_top < still.sdr_anime->tm_top);
}

// C41-10 : la sortie SDR de l'anime n'a pas la pile de LUT (étalonnée pour des codes PQ), la sortie PQ si ;
// une source HDR n'est pas gradée.
TEST_CASE("anime : la sortie SDR coupe la pile de LUT, la sortie PQ la garde", "[app][anime]") {
  PlaySettings s;
  s.hdr_native = true;
  const render::GradeChoice choice = grade_of(s, 1000);
  REQUIRE(choice.pq.has_value());
  REQUIRE(choice.sdr_anime.has_value());
  bool any_look = false;
  for (const double mix : choice.pq->look_mixes) any_look = any_look || mix > 0.0;
  CHECK(any_look);  // la pile par défaut
  for (const double mix : choice.sdr_anime->look_mixes) CHECK(mix == 0.0);
  CHECK(choice.sdr_anime->look_pq == 0.0);
  CHECK(choice.sdr_anime->sdr_tm == 1.0);
  CHECK(choice.pq->sdr_tm == 0.0);
  const render::GradeChoice hdr_source = grade_of(s, 1000, {}, {}, true);
  CHECK_FALSE(hdr_source.pq.has_value());
  CHECK_FALSE(hdr_source.sdr_anime.has_value());
}

TEST_CASE("anime : le peps en % devient contraste et saturation du grade", "[app][anime]") {
  render::GradeSettings s;
  const auto plain = render::decide_grade(s, pq_context());
  REQUIRE(plain.has_value());
  CHECK(plain->params.an_punch == Approx(0.0));
  CHECK(plain->params.an_chroma == Approx(1.0));
  s.anime_contrast = 150;
  s.anime_saturation = 120;
  const auto peps = render::decide_grade(s, pq_context());
  REQUIRE(peps.has_value());
  CHECK(peps->params.an_punch == Approx(0.5));
  CHECK(peps->params.an_chroma == Approx(1.2));
}

TEST_CASE("plans à venir : sous --anime-shots, chaque plan à sa lumière dès sa coupe, la série reprise",
          "[app][anime]") {
  const std::vector<media::Shot> shots{shot_at(0, 2'000'000, 40.0F), shot_at(2'000'000, 2'500'000, 90.0F),
                                       shot_at(2'500'000, 2'541'000, 41.0F),
                                       shot_at(2'541'000, 4'000'000, 10.0F, 0.3F)};
  const ShotAheadFrom from{.light = render::SceneLight{.apl_nits = 40.0, .lit = 0.1},
                           .series_shown = 20.0,
                           .series_known = 35.0,
                           .anime = true};
  const std::vector<ShotAhead> ahead = shots_ahead(shots, 2'000'000, from);
  REQUIRE(ahead.size() == 3);
  CHECK(ahead[0].from_us == 2'000'000);
  CHECK(ahead[0].light->apl_nits == Approx(90.0));
  CHECK(ahead[1].from_us == 2'500'000);
  CHECK(ahead[1].light->apl_nits == Approx(41.0));  // sous le seuil de 3 %, mais exacte sous --anime-shots
  CHECK(ahead[2].light->lit == Approx(0.3));
  for (const ShotAhead& next : ahead) CHECK(next.series_apl == 35.0);
}

TEST_CASE("plans à venir : sans --anime-shots, la lumière ne change qu'en bougeant vraiment",
          "[app][anime]") {
  const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F), shot_at(1'000'000, 1'500'000, 41.0F),
                                       shot_at(1'500'000, 1'800'000, 60.0F)};
  const ShotAheadFrom from{.light = render::SceneLight{.apl_nits = 40.0, .lit = 0.1}};
  const std::vector<ShotAhead> ahead = shots_ahead(shots, 1'000'000, from);
  REQUIRE(ahead.size() == 2);
  CHECK(ahead[0].light->apl_nits == Approx(40.0));  // 41 contre 40 : sous les 3 %, la lumière d'avant reste
  CHECK(ahead[1].light->apl_nits == Approx(60.0));
}

TEST_CASE("plans à venir : en sortie HDR, aucune lumière de scène, la série seule", "[app][anime]") {
  const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F), shot_at(1'000'000, 1'500'000, 90.0F)};
  const ShotAheadFrom from{.light = render::SceneLight{.apl_nits = 40.0, .lit = 0.1},
                           .series_shown = 20.0,
                           .series_known = 20.1,
                           .anime = true,
                           .hdr = true};
  const std::vector<ShotAhead> ahead = shots_ahead(shots, 1'000'000, from);
  REQUIRE(ahead.size() == 1);
  CHECK_FALSE(ahead[0].light.has_value());
  CHECK(ahead[0].series_apl == 20.0);  // moins de 1 % d'écart : la série montrée reste
}

TEST_CASE("plans à venir : la liste s'arrête à un trou, à une reprise d'analyse, après une seconde",
          "[app][anime]") {
  const ShotAheadFrom from{.anime = true};
  SECTION("un trou de plus de 0,1 s") {
    const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F), shot_at(1'000'000, 1'200'000, 50.0F),
                                         shot_at(1'400'000, 1'600'000, 60.0F)};
    CHECK(shots_ahead(shots, 1'000'000, from).size() == 1);
  }
  SECTION("un plan sans vraie coupe : sa lumière glisse, la liste s'arrête") {
    const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F), shot_at(1'000'000, 1'200'000, 50.0F),
                                         shot_at(1'200'000, 1'600'000, 60.0F, 0.1F, false),
                                         shot_at(1'600'000, 1'700'000, 70.0F)};
    CHECK(shots_ahead(shots, 1'000'000, from).size() == 1);
  }
  SECTION("au-delà d'une seconde après la fin du plan qui vient") {
    std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F)};
    for (std::int64_t start = 1'000'000; start < 3'000'000; start += 400'000)
      shots.push_back(shot_at(start, start + 400'000, 50.0F));
    CHECK(shots_ahead(shots, 1'000'000, from).size() == 3);  // 1,0 ; 1,4 ; 1,8 s
  }
  SECTION("au plus kShotsAhead plans") {
    std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F)};
    for (std::int64_t start = 1'000'000; start < 1'800'000; start += 42'000)
      shots.push_back(shot_at(start, start + 42'000, 50.0F));
    CHECK(shots_ahead(shots, 1'000'000, from).size() == kShotsAhead);
  }
  SECTION("le plan qui vient plus court que 0,1 s : le suivant est bien le suivant") {
    const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F), shot_at(1'000'000, 1'042'000, 50.0F),
                                         shot_at(1'042'000, 1'500'000, 60.0F)};
    const std::vector<ShotAhead> ahead = shots_ahead(shots, 1'042'000, from);
    REQUIRE(ahead.size() == 1);
    CHECK(ahead[0].from_us == 1'042'000);
  }
  SECTION("aucun plan connu après") {
    const std::vector<media::Shot> shots{shot_at(0, 1'000'000, 40.0F)};
    CHECK(shots_ahead(shots, 1'000'000, from).empty());
  }
}

}  // namespace kirari::app::play
