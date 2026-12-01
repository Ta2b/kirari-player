// File des sous-titres rendus : chaque image présentée garde les siens (clignotement du
// 19 octobre, quand les réponses en avance chassaient celle de l'image à l'écran).
#include "app/play/session/subtitle_queue.h"

#include <cstdint>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "core/frame.h"

namespace kirari::app::play {
namespace {

// Une réponse aux sous-titres propres à son pts (un atlas de génération pts) ; same : ceux de la génération
// donnée.
subs::SubtitleFrame response(std::int64_t pts_us, std::int64_t generation = -1) {
  auto atlas = std::make_shared<subs::SubtitleAtlas>();
  atlas->generation = static_cast<std::uint64_t>(generation >= 0 ? generation : pts_us);
  return subs::SubtitleFrame{.pts_us = pts_us, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}};
}

}  // namespace

TEST_CASE("Sous-titres : l'image à l'écran garde sa réponse quand le ring se remplit en avance",
          "[app][subtitles]") {
  // Ring de 4 : l'image 0 est à l'écran, les images 41, 83 et 125 ms attendent derrière ; leurs
  // réponses arrivent pendant que 0 est montrée, une vsync après l'autre.
  SubtitleQueue queue(kMaxKeptSubtitles);
  const std::int64_t shown = 0;
  queue.push(response(0), kNoPts);
  for (const std::int64_t ahead : {41'000, 83'000, 125'000}) {
    queue.push(response(ahead), shown);
    const subs::SubtitleFrame* frame = queue.for_pts(shown);
    REQUIRE(frame != nullptr);
    CHECK(frame->pts_us == shown);
  }
  // Une réponse de trop : la plus en avance part, jamais celle de l'image montrée.
  queue.push(response(166'000), shown);
  CHECK(queue.size() == kMaxKeptSubtitles);
  REQUIRE(queue.for_pts(shown) != nullptr);
  CHECK(queue.for_pts(shown)->pts_us == shown);
  // L'image 166 ms reprend la réponse précédente : une image tôt, jamais aucune.
  REQUIRE(queue.for_pts(166'000) != nullptr);
  CHECK(queue.for_pts(166'000)->pts_us == 125'000);
}

TEST_CASE("Sous-titres : une image sans réponse à elle prend la dernière d'avant", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  queue.push(response(0), kNoPts);
  queue.push(response(83'000), 0);
  // 41 ms n'a pas eu de demande (trop de demandes en vol) : elle garde la réponse de 0.
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->pts_us == 0);
  REQUIRE(queue.for_pts(83'000) != nullptr);
  CHECK(queue.for_pts(83'000)->pts_us == 83'000);
  CHECK(queue.size() == 1);  // 0 ne servira plus
}

TEST_CASE("Sous-titres : réponse en retard rangée à sa place, rien avant la première", "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  CHECK(queue.for_pts(0) == nullptr);
  queue.push(response(83'000), kNoPts);
  queue.push(response(41'000), kNoPts);
  CHECK(queue.for_pts(0) == nullptr);  // aucune réponse d'avant 0
  CHECK(queue.for_pts(kNoPts) == nullptr);
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->pts_us == 41'000);
  queue.clear();
  CHECK(queue.size() == 0);
}

TEST_CASE("Sous-titres : les réponses gardées couvrent le ring et l'image à l'écran", "[app][subtitles]") {
  // Le ring du lecteur (player.cpp) a 4 slots ; render ne tient jamais plus de
  // kMaxAtlasesInFlight − 1 atlas avec les demandes en vol.
  STATIC_CHECK(kMaxKeptSubtitles >= 4);
  STATIC_CHECK(kMaxKeptSubtitles + kMaxSubtitleRequests < subs::kMaxAtlasesInFlight);
}

TEST_CASE("Sous-titres : les réponses identiques se fondent, le ring peut être plus profond",
          "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  // Huit images du ring sous le même sous-titre, puis un changement : deux réponses gardées.
  for (int i = 0; i < 8; ++i) queue.push(response(i * 41'000, 7), 0);
  queue.push(response(8 * 41'000, 9), 0);
  CHECK(queue.size() == 2);
  for (int i = 0; i < 8; ++i) {
    REQUIRE(queue.for_pts(i * 41'000) != nullptr);
    CHECK(queue.for_pts(i * 41'000)->atlas->generation == 7);
  }
  CHECK(queue.for_pts(8 * 41'000)->atlas->generation == 9);
  // Une réponse en retard, identique à celle d'après, la remplace : elle couvre plus tôt.
  SubtitleQueue late(kMaxKeptSubtitles);
  late.push(response(83'000, 5), kNoPts);
  late.push(response(41'000, 5), kNoPts);
  CHECK(late.size() == 1);
  REQUIRE(late.for_pts(41'000) != nullptr);
  CHECK(late.for_pts(41'000)->pts_us == 41'000);
}

// B17-01 : la même image rendue avec la montée des dialogues n'est pas jetée comme un doublon.
TEST_CASE("Sous-titres : une réponse rendue avec la montée n'est pas jetée comme identique",
          "[app][subtitles]") {
  SubtitleQueue queue(kMaxKeptSubtitles);
  auto first = response(0, 1);
  first.line_lift = 0.0F;
  auto lifted =
      response(41'000, 1);  // même atlas, mêmes rectangles : un panneau \pos que libass ne monte pas
  lifted.atlas = first.atlas;
  lifted.line_lift = 0.12F;
  queue.push(std::move(first), kNoPts);
  queue.push(std::move(lifted), 0);
  REQUIRE(queue.for_pts(41'000) != nullptr);
  CHECK(queue.for_pts(41'000)->line_lift == 0.12F);
}

}  // namespace kirari::app::play
