#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"
#include "support.h"

using kirari::RefusalCode;
using kirari::subs::AtlasPool;
using kirari::subs::RenderRequest;
using kirari::subs::SubtitleAtlas;
using kirari::subs::SubtitleFrame;
using kirari::subs::SubtitleRenderer;
using kirari::subs::WaitForAtlas;
using kirari::subs::test::Box;
using kirari::subs::test::draw;
using kirari::subs::test::kScriptHeight;
using kirari::subs::test::kScriptWidth;

namespace {

// Bibliothèque, moteur, piste et réserve d'un test ; les atlas relâchés
// attendent dans returned, comme dans la boîte du thread.
struct Bench {
  kirari::subs::AssLibrary library = kirari::subs::AssLibrary::create().value();
  std::vector<std::unique_ptr<SubtitleAtlas>> returned;
  AtlasPool pool{[this](std::unique_ptr<SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  SubtitleRenderer renderer = SubtitleRenderer::create(library, {}).value();
  kirari::subs::SubtitleTrack track;

  enum class Format : std::uint8_t { Ass, Srt };

  explicit Bench(std::string_view script, Format format = Format::Ass)
      : track(format == Format::Ass ? kirari::subs::SubtitleTrack::from_ass(library, script).value()
                                    : kirari::subs::SubtitleTrack::from_srt(library, script).value()) {}

  void recycle() {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
  }

  SubtitleFrame render(double seconds, int width = kScriptWidth, int height = kScriptHeight,
                       float scale = 1.0F) {
    return render_on(seconds, {.width = width, .height = height, .font_scale = scale});
  }

  SubtitleFrame render_on(double seconds, const kirari::subs::RenderTarget& target) {
    recycle();
    const RenderRequest request{
        .pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target};
    auto outcome = renderer.render(track, request, pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    return std::get<SubtitleFrame>(std::move(*outcome));
  }
};

}  // namespace

TEST_CASE("Rendu : le style Default se place en bas au centre, bordé de noir", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(0.5);
  CHECK(frame.pts_us == 500'000);
  CHECK(frame.width == kScriptWidth);
  kirari::subs::test::check_atlas(frame);

  const Box box = draw(frame).covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.y0 > kScriptHeight / 2);        // moitié basse
  CHECK(box.y1 <= kScriptHeight - 20 + 4);  // au-dessus de la marge verticale (bordure comprise)
  CHECK(std::abs((box.x0 + box.x1) / 2 - kScriptWidth / 2) < 8);  // centré
  // Bordure noire et remplissage blanc : deux couleurs parmi les rectangles.
  bool white = false;
  bool black = false;
  for (const auto& rect : frame.rects) {
    white = white || (rect.color == kirari::subs::Rgba8{255, 255, 255, 255});
    black = black || (rect.color == kirari::subs::Rgba8{0, 0, 0, 255});
  }
  CHECK(white);
  CHECK(black);
}

TEST_CASE("Rendu : le style Top se place en haut, en jaune", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(1.5);
  kirari::subs::test::check_atlas(frame);
  const auto canvas = draw(frame);
  const Box box = canvas.covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.y0 >= 20 - 2);
  CHECK(box.y1 < kScriptHeight / 2);
  REQUIRE(frame.rects.size() >= 1);
  CHECK(frame.rects.front().color == kirari::subs::Rgba8{255, 255, 0, 255});
}

TEST_CASE("Rendu : \\pos place le texte, \\1c le colore", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(2.5);
  kirari::subs::test::check_atlas(frame);
  const auto canvas = draw(frame);
  const Box box = canvas.covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.x0 >= 40);
  CHECK(box.x0 < 40 + 8);
  CHECK(box.y0 >= 60);
  CHECK(box.y0 < 60 + 16);
  CHECK(canvas.opacity_at(20, 20) == 0.0F);    // rien en haut à gauche
  CHECK(canvas.opacity_at(600, 300) == 0.0F);  // rien en bas à droite
  for (const auto& rect : frame.rects) CHECK(rect.color == kirari::subs::Rgba8{255, 0, 0, 255});
}

TEST_CASE("Rendu : \\alpha devient l'opacité des rectangles", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(3.5);
  kirari::subs::test::check_atlas(frame);
  for (const auto& rect : frame.rects) CHECK(rect.color.a == 255 - 0x80);
  const auto canvas = draw(frame);
  float peak = 0.0F;
  for (const float o : canvas.opacity) peak = std::max(peak, o);
  CHECK(peak > 0.45F);
  CHECK(peak < 0.55F);
}

TEST_CASE("Rendu : à la résolution de sortie, sans recadrage du script", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(2.5, 2 * kScriptWidth, 2 * kScriptHeight);
  CHECK(frame.width == 2 * kScriptWidth);
  const Box box = draw(frame).covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.x0 >= 80);
  CHECK(box.x0 < 80 + 16);
  CHECK(box.y0 >= 120);
}

TEST_CASE("Rendu : rien à dessiner hors des événements", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(6.0);
  CHECK(frame.atlas == nullptr);
  CHECK(frame.rects.empty());
}

TEST_CASE("Rendu : le décalage lit l'instant pts − délai (P3.72)", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  bench.recycle();
  // À 6 s, rien ; 2 s de retard lisent l'instant 4 s, qui a son événement.
  const RenderRequest late{.pts_us = 6'000'000,
                           .epoch = 0,
                           .delay_us = 2'000'000,
                           .target = {.width = kScriptWidth, .height = kScriptHeight}};
  auto outcome = bench.renderer.render(bench.track, late, bench.pool);
  REQUIRE(outcome);
  REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
  const SubtitleFrame& frame = std::get<SubtitleFrame>(*outcome);
  CHECK(frame.pts_us == 6'000'000);
  CHECK_FALSE(frame.rects.empty());
}

TEST_CASE("Rendu : un délai extrême est refusé avant le calcul de l'instant", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const RenderRequest request{.pts_us = 500'000,
                              .delay_us = std::numeric_limits<std::int64_t>::min(),
                              .target = {.width = kScriptWidth, .height = kScriptHeight}};
  const auto result = bench.renderer.render(bench.track, request, bench.pool);
  REQUIRE_FALSE(result);
  CHECK(result.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendu : un contenu inchangé réutilise l'atlas sans nouveau téléversement", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame first = bench.render(0.2);
  const SubtitleFrame second = bench.render(0.6);
  REQUIRE(first.atlas != nullptr);
  CHECK(second.atlas == first.atlas);
  CHECK(second.atlas->generation == first.atlas->generation);
  CHECK(second.rects == first.rects);
  CHECK(bench.pool.in_flight() == 1);

  const SubtitleFrame third = bench.render(1.5);  // autre événement
  REQUIRE(third.atlas != nullptr);
  CHECK(third.atlas->generation > first.atlas->generation);
}

TEST_CASE("Rendu : deux rendus successifs ne repartent pas de la même génération (B24-01)", "[render]") {
  std::uint64_t last_of_first = 0;
  {
    Bench first(kirari::subs::test::reference_script());
    const SubtitleFrame frame = first.render(0.2);
    REQUIRE(frame.atlas != nullptr);
    last_of_first = frame.atlas->generation;
  }
  // Un rendu neuf (réouverture de la chaîne, épisode suivant) : l'écran garde la dernière paire (adresse,
  // génération) téléversée ; une génération qui retomberait sur une valeur déjà vue y ferait sauter un envoi.
  Bench second(kirari::subs::test::reference_script());
  const SubtitleFrame frame = second.render(0.2);
  REQUIRE(frame.atlas != nullptr);
  CHECK(frame.atlas->generation > last_of_first);
}

TEST_CASE("Rendu : un déplacement seul garde l'atlas et change les positions", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame start = bench.render(4.2);
  const SubtitleFrame later = bench.render(4.6);
  REQUIRE(start.atlas != nullptr);
  CHECK(later.atlas == start.atlas);
  REQUIRE(later.rects.size() == start.rects.size());
  CHECK(later.rects.front().src == start.rects.front().src);
  CHECK(later.rects.front().dst_x > start.rects.front().dst_x + 100);  // 400 px en 1 s, 0,4 s plus tard
  CHECK(draw(later).covered().x0 > draw(start).covered().x0 + 100);
}

TEST_CASE("Rendu : le 9e contenu neuf attend qu'un atlas revienne", "[render]") {
  Bench bench(kirari::subs::test::numbered_script(10));
  std::vector<SubtitleFrame> held;
  for (int i = 0; i < 8; ++i) held.push_back(bench.render(i + 0.5));
  CHECK(bench.pool.in_flight() == kirari::subs::kMaxAtlasesInFlight);

  const RenderRequest ninth{.pts_us = 8'500'000, .epoch = 0, .target = {.width = 640, .height = 360}};
  auto waiting = bench.renderer.render(bench.track, ninth, bench.pool);
  REQUIRE(waiting);
  CHECK(std::holds_alternative<WaitForAtlas>(*waiting));

  held.erase(held.begin());  // render relâche la plus ancienne image
  REQUIRE(bench.returned.size() == 1);
  bench.recycle();
  auto served = bench.renderer.render(bench.track, ninth, bench.pool);
  REQUIRE(served);
  REQUIRE(std::holds_alternative<SubtitleFrame>(*served));
  kirari::subs::test::check_atlas(std::get<SubtitleFrame>(*served));
  CHECK(bench.pool.in_flight() == kirari::subs::kMaxAtlasesInFlight);
}

TEST_CASE("Rendu : l'échelle des polices agrandit le texte, en direct", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const Box normal = draw(bench.render(0.5)).covered();
  const Box bigger = draw(bench.render(0.5, kScriptWidth, kScriptHeight, 1.5F)).covered();
  REQUIRE_FALSE(normal.empty());
  REQUIRE_FALSE(bigger.empty());
  CHECK(bigger.y1 - bigger.y0 > (normal.y1 - normal.y0) * 5 / 4);
  CHECK(bigger.x1 - bigger.x0 > (normal.x1 - normal.x0) * 5 / 4);
  const Box back = draw(bench.render(0.5)).covered();  // retour à 1 : la taille d'origine
  CHECK(back.y1 - back.y0 == normal.y1 - normal.y0);
}

// La borne du correctif de libass (ports/libass) : l'image d'un glyphe au-delà de quatre fois l'aire de
// l'image, 4096 × 4096 au moins, n'est pas rendue. Un \fscx ou un dessin démesuré prenait des Go par fil de
// rendu.
TEST_CASE("Rendu : un dessin démesuré n'est pas rendu, un dessin qui déborde de l'image l'est", "[render]") {
  Bench within(kirari::subs::test::shape_script(-1000, -1000, 3000));  // 9 Mpx, sous la borne
  const Box box = draw(within.render(0.5)).covered();
  CHECK(box.x0 == 0);
  CHECK(box.y0 == 0);
  CHECK(box.x1 == kScriptWidth);
  CHECK(box.y1 == kScriptHeight);

  Bench beyond(kirari::subs::test::shape_script(-3000, -3000, 6000));  // 36 Mpx
  CHECK(beyond.render(0.5).rects.empty());
}

TEST_CASE("Rendu : refuse une cible hors plage", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const auto refused = [&](kirari::subs::RenderTarget target) {
    auto outcome =
        bench.renderer.render(bench.track, {.pts_us = 0, .epoch = 0, .target = target}, bench.pool);
    return !outcome && outcome.error().code == RefusalCode::FieldOutOfRange;
  };
  CHECK(refused({.width = 0, .height = 360}));
  CHECK(refused({.width = 640, .height = kirari::subs::kMaxTargetSide + 1}));
  CHECK(refused({.width = 640, .height = 360, .video_width = 1920, .video_height = 0}));
  CHECK(refused({.width = 640, .height = 360, .font_scale = 0.1F}));
  CHECK(refused({.width = 640, .height = 360, .font_scale = 5.0F}));
  CHECK(kirari::subs::SubtitleRenderer::create(bench.library, {.render_threads = -1}).error().code ==
        RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendu : un fichier SRT converti s'affiche à ses horodatages, en bas, coloré", "[render][srt]") {
  Bench bench(
      "1\n00:00:01,000 --> 00:00:02,000\n<font color=\"#00FF00\">Vert</font>\n\n"
      "2\n00:00:03,000 --> 00:00:04,000\n<i>Penché</i>\nsur deux lignes\n",
      Bench::Format::Srt);
  CHECK(bench.render(0.5).atlas == nullptr);
  CHECK(bench.render(2.5).atlas == nullptr);

  const SubtitleFrame green = bench.render(1.5);
  kirari::subs::test::check_atlas(green);
  bool fill = false;
  for (const auto& rect : green.rects) fill = fill || rect.color == kirari::subs::Rgba8{0, 255, 0, 255};
  CHECK(fill);
  const Box one = draw(green).covered();
  CHECK(one.y0 > kScriptHeight / 2);  // style Default : en bas

  // Deux lignes : nettement plus haut qu'une seule.
  const Box two = draw(bench.render(3.5)).covered();
  CHECK(two.y1 - two.y0 > 3 * (one.y1 - one.y0) / 2);
}

TEST_CASE("Rendu : en bandes noires, le script se cale sur l'image et ses pixels restent carrés",
          "[render]") {
  Bench bench(kirari::subs::test::square_script());
  // 16:9 sur 16:10 : une bande de 20 lignes en haut et en bas. Le carré reste carré (libass le
  // déduisait 11 % plus haut que large) et se place sur l'image, 20 lignes plus bas.
  const Box letterbox =
      draw(bench.render_on(0.5, {.width = 640, .height = 400, .video_width = 1920, .video_height = 1080}))
          .covered();
  REQUIRE_FALSE(letterbox.empty());
  CHECK(std::abs(letterbox.x0 - 100) <= 1);
  CHECK(std::abs(letterbox.y0 - 120) <= 1);
  CHECK(std::abs((letterbox.x1 - letterbox.x0) - 100) <= 2);
  CHECK(std::abs((letterbox.y1 - letterbox.y0) - 100) <= 2);

  // Fenêtre plus large que la vidéo : 80 colonnes de chaque côté.
  const Box pillarbox =
      draw(bench.render_on(0.5, {.width = 800, .height = 360, .video_width = 640, .video_height = 360}))
          .covered();
  REQUIRE_FALSE(pillarbox.empty());
  CHECK(std::abs(pillarbox.x0 - 180) <= 1);
  CHECK(std::abs(pillarbox.y0 - 100) <= 1);
  CHECK(std::abs((pillarbox.x1 - pillarbox.x0) - (pillarbox.y1 - pillarbox.y0)) <= 2);
}

TEST_CASE("Rendu : un pixel non carré étire la vidéo à l'affichage, le script la suit", "[render]") {
  Bench bench(kirari::subs::test::square_script());
  // Un DVD 4:3 anamorphe : 480 × 480 de stockage, pixel 4:3, donc 640 × 480 à l'écran. La vidéo
  // remplit la fenêtre 640 × 480 sans bande ; avec des pixels carrés elle laisserait 80 colonnes.
  const Box square =
      draw(bench.render_on(0.5, {.width = 640, .height = 480, .video_width = 480, .video_height = 480}))
          .covered();
  const Box anamorphic = draw(bench.render_on(0.5, {.width = 640,
                                                    .height = 480,
                                                    .video_width = 480,
                                                    .video_height = 480,
                                                    .sample_aspect = 4.0 / 3.0}))
                             .covered();
  REQUIRE_FALSE(square.empty());
  REQUIRE_FALSE(anamorphic.empty());
  CHECK(anamorphic.x0 < square.x0 - 50);
}

TEST_CASE("Rendu : en bandes noires, l'ASS reste sur l'image, le SRT descend dans la bande",
          "[render][srt]") {
  // 16:9 sur 4:3 : 60 lignes de bande en bas, l'image finit à la ligne 420.
  const kirari::subs::RenderTarget target{
      .width = 640, .height = 480, .video_width = 640, .video_height = 360};
  Bench ass(kirari::subs::test::reference_script());
  const Box on_image = draw(ass.render_on(0.5, target)).covered();
  REQUIRE_FALSE(on_image.empty());
  CHECK(on_image.y1 <= 420 - 20 + 4);  // marge verticale du style au-dessus du bas de l'image

  Bench srt("1\n00:00:00,000 --> 00:00:01,000\nBas\n", Bench::Format::Srt);
  const Box in_band = draw(srt.render_on(0.5, target)).covered();
  REQUIRE_FALSE(in_band.empty());
  CHECK(in_band.y1 > 420);
}

TEST_CASE("Rendu : une fenêtre réduite à 0×0 est refusée, sans calcul de placement", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const RenderRequest request{.pts_us = 2'500'000,
                              .target = {.width = 0, .height = 0, .video_width = 1920, .video_height = 1080}};
  const auto outcome = bench.renderer.render(bench.track, request, bench.pool);
  REQUIRE_FALSE(outcome);
  CHECK(outcome.error().code == kirari::RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendu : un écran sans événement n'appelle libass qu'une fois (P3.39)", "[render]") {
  Bench bench(kirari::subs::test::reference_script());  // rien après 5 s
  CHECK(bench.render(6.0).rects.empty());
  const std::uint64_t calls = bench.renderer.libass_calls();
  for (int i = 1; i <= 24; ++i) CHECK(bench.render(6.0 + i / 144.0).rects.empty());
  CHECK(bench.renderer.libass_calls() == calls);
  CHECK_FALSE(bench.render(0.5).rects.empty());  // un retour en arrière rend de nouveau
}

TEST_CASE(
    "Rendu : la montée fait passer les dialogues du bas au-dessus de la barre, pas les panneaux (A24-19)",
    "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const float lift = 0.25F;  // un quart de la hauteur : 90 px sur 360
  // Le dialogue du bas monte en entier, d'environ la part demandée de la hauteur.
  const Box low = draw(bench.render(0.5)).covered();
  const SubtitleFrame lifted =
      bench.render_on(0.5, {.width = kScriptWidth, .height = kScriptHeight, .line_lift = lift});
  CHECK(lifted.line_lift == lift);
  const Box high = draw(lifted).covered();
  REQUIRE_FALSE(low.empty());
  REQUIRE_FALSE(high.empty());
  CHECK(high.y1 <= kScriptHeight - static_cast<int>(lift * kScriptHeight) + 4);  // au-dessus de la barre
  CHECK(low.y1 - high.y1 > 60);
  CHECK(low.y1 - low.y0 == high.y1 - high.y0);  // même réplique, déplacée d'un bloc
  // Le style du haut, le panneau \pos et le \move ne bougent pas.
  for (const double at : {1.5, 2.5, 4.5}) {
    const Box plain = draw(bench.render(at)).covered();
    const Box with_lift =
        draw(bench.render_on(at, {.width = kScriptWidth, .height = kScriptHeight, .line_lift = lift}))
            .covered();
    CHECK(plain.y0 == with_lift.y0);
    CHECK(plain.y1 == with_lift.y1);
    CHECK(plain.x0 == with_lift.x0);
  }
  // Hors plage : refusé, comme l'échelle des polices.
  bench.recycle();
  const auto refused = bench.renderer.render(
      bench.track,
      RenderRequest{.pts_us = 500'000,
                    .target = {.width = kScriptWidth, .height = kScriptHeight, .line_lift = 0.75F}},
      bench.pool);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FieldOutOfRange);
}
