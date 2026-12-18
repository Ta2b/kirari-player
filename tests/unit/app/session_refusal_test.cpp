// The session and the threads' refusals: fatal or not, failure or end of episode, reopening on a size change
// (split out of session_test.cpp, 800-line rule).
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "app/play/ui/visible_error.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;

  explicit Rig(SessionConfig config = {}) : session(std::move(config), stages, screen, clock) {}
};

TEST_CASE("Un refus fatal d'un thread arrête la lecture et s'affiche", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(
      StageRefusal{.stage = "gpu", .refusal = {RefusalCode::ThreadFailed, "boum"}, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.refusals().size() == 1);
  CHECK(rig.session.refusals()[0] == "gpu : ThreadFailed boum");
}

TEST_CASE("Un refus fatal est un échec, pas une fin d'épisode ; un refus non fatal ne l'est pas",
          "[app][session]") {
  Rig rig;
  rig.session.handle(StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, "paquet"}});
  CHECK_FALSE(rig.session.failure().has_value());
  CHECK_FALSE(rig.session.finished());
  rig.session.handle(
      StageRefusal{.stage = "source", .refusal = {RefusalCode::DecodeFailed, "lecture"}, .fatal = true});
  rig.session.handle(
      StageRefusal{.stage = "gpu", .refusal = {RefusalCode::ThreadFailed, "boum"}, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DecodeFailed);  // the first, the cause
  CHECK(rig.session.failure()->detail == "source : lecture");
}

TEST_CASE("Le fil des sous-titres tombé coupe les sous-titres, pas la vidéo (B31-14)", "[app][session]") {
  SessionConfig config;
  config.subtitles = true;
  Rig rig(std::move(config));
  rig.session.handle(StageRefusal{.stage = "subs", .refusal = {RefusalCode::ThreadFailed, "std::bad_alloc"}});
  CHECK_FALSE(rig.session.finished());
  CHECK_FALSE(rig.session.failure().has_value());
  const auto notice = rig.session.take_notice();
  REQUIRE(notice.has_value());
  CHECK(notice->key == kSubtitlesLostKey);
}

TEST_CASE("Un changement de taille de la source arrête la session et demande la réouverture",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  CHECK_FALSE(rig.session.resize_asked());
  rig.session.handle(StageRefusal{.stage = "gpu", .refusal = {RefusalCode::SourceResized, "1920x1080"}});
  CHECK(rig.session.resize_asked());
  CHECK(rig.session.finished());
  CHECK_FALSE(rig.session.failure().has_value());  // a reopening, not a failure
}

// The source abandons playback (NAS unplugged) with a recoverable refusal, then returns the end of the
// stream. This is not the end of the video: a failure, which does not chain to the next episode.
TEST_CASE("Une fin de flux après abandon de lecture est un échec, pas une fin d'épisode", "[app][session]") {
  Rig rig;
  Refusal lost{RefusalCode::DecodeFailed, "lecture d'un paquet, après 6 essais"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  CHECK_FALSE(rig.session.failure().has_value());  // the frames already decoded still go through
  rig.session.handle(StreamEnded{.epoch = rig.session.epoch()});
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DecodeFailed);
  CHECK(rig.session.failure()->detail == "source : lecture d'un paquet, après 6 essais");
}

TEST_CASE("Une vraie fin de flux reste une fin d'épisode", "[app][session]") {
  Rig rig;
  rig.session.handle(StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, "paquet"}});
  rig.session.handle(StreamEnded{.epoch = rig.session.epoch()});
  CHECK_FALSE(rig.session.failure().has_value());
}

// A gpu stage that fails keeps its code; DeviceLost reaches playback as is (message, restart).
TEST_CASE("Un appareil perdu reste DeviceLost pour la lecture", "[app][session]") {
  Rig rig;
  Refusal lost{RefusalCode::DeviceLost, "contexte CUDA perdu"};
  lost.key = std::string(kFatalStageKey);
  rig.session.handle(StageRefusal{.stage = "gpu", .refusal = lost, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DeviceLost);
}

// The screen that lost its device stops the session instead of freezing the image.
TEST_CASE("Un écran sans appareil arrête la session sur DeviceLost", "[app][session]") {
  Rig rig;
  rig.screen.lost = Refusal{RefusalCode::DeviceLost, "appareil Vulkan perdu"};
  auto record = rig.session.tick(0);
  REQUIRE_FALSE(record);
  CHECK(record.error().code == RefusalCode::DeviceLost);
}

}  // namespace
}  // namespace kirari::app::play
