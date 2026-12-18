// The place of subtitles (session_subtitles.cpp): the output size and the player's bar go into the requests
// to subs, and the frame on screen asks for its own again when either changes.
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "app/play/ui/controls.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;
  explicit Rig(SessionConfig config) : session(std::move(config), stages, screen, clock) {}
  void tick(const UiFrame& ui = {}) { REQUIRE(session.tick(screen.now_us, ui)); }
  // A frame on screen, its subtitles answer received: the situation of a pause.
  void show_first() {
    session.handle(ring_frame(0, 0));
    session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0});
    tick();
    REQUIRE_FALSE(stages.requests.empty());
  }
};

}  // namespace

TEST_CASE("Montée des dialogues : la part de la hauteur que prend la barre", "[app][session]") {
  CHECK(line_lift(0, 1080) == 0.0F);
  CHECK(line_lift(190, 0) == 0.0F);
  CHECK(line_lift(108, 1080) == Catch::Approx(0.1F));
  CHECK(line_lift(900, 1080) == subs::kMaxLineLift);  // never more than half
}

TEST_CASE("Sous-titres : la fenêtre change de taille, l'image à l'écran redemande les siens (A24-20)",
          "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  CHECK(rig.stages.requests.back().target.width == 1920);
  const std::size_t before = rig.stages.requests.size();
  rig.tick();  // nothing changed: no further request
  CHECK(rig.stages.requests.size() == before);

  rig.screen.output = {2560, 1440};  // full screen, without a new frame (pause)
  rig.tick();
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().target.width == 2560);
  CHECK(rig.stages.requests.back().target.height == 1440);
  rig.tick();  // a single request per change
  CHECK(rig.stages.requests.size() == before + 1);
}

TEST_CASE("Sous-titres : la barre paraît, libass monte les dialogues ; elle part, ils redescendent (A24-19)",
          "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  CHECK(rig.stages.requests.back().target.line_lift == 0.0F);
  const std::size_t before = rig.stages.requests.size();

  const auto* drawn = reinterpret_cast<const ImDrawData*>(&rig.screen);  // never read by the double
  rig.tick(UiFrame{.draw = drawn, .changed = true, .bottom = 108});
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().target.line_lift == Catch::Approx(0.1F));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0, .line_lift = 0.1F});
  rig.tick(UiFrame{.draw = drawn, .changed = false, .bottom = 108});
  CHECK(rig.stages.requests.size() == before + 1);

  rig.tick();  // the bar has gone
  REQUIRE(rig.stages.requests.size() == before + 2);
  CHECK(rig.stages.requests.back().target.line_lift == 0.0F);
}

// After a seek, no subtitles at all any more, even at the following lines. During preroll, the frame on
// screen is still the one from before the seek; the bar that appears (the arrow shows it) asked again for its
// subtitles at the past epoch. subs drops a past-epoch request without answering: each one stayed counted,
// and after kMaxSubtitleRequests no request went out any more.
TEST_CASE("Sous-titres : la barre qui bouge pendant la préroulée d'un saut ne bloque pas les demandes",
          "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  const std::size_t sought = rig.stages.requests.size();
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  rig.session.handle(ring_frame(1, 5'000'000, 1));  // the seek's first frame, without an answer yet
  REQUIRE(rig.stages.requests.back().epoch == 1);

  // The bar slides: its height changes at every round, before the first frame is shown.
  const auto* drawn = reinterpret_cast<const ImDrawData*>(&rig.screen);  // never read by the double
  for (int bottom = 20; bottom <= 120; bottom += 20)
    rig.tick(UiFrame{.draw = drawn, .changed = true, .bottom = bottom});
  for (std::size_t i = sought; i < rig.stages.requests.size(); ++i) {
    INFO("demande " << rig.stages.requests[i].pts_us);
    CHECK(rig.stages.requests[i].epoch == 1);  // a request from before the seek would stay unanswered
  }

  // Epoch 1's answers arrive; the next frames still ask for their subtitles.
  for (const subs::RenderRequest& request : std::vector(rig.stages.requests)) {
    if (request.epoch == 1) rig.session.handle(subs::SubtitleFrame{.pts_us = request.pts_us, .epoch = 1});
  }
  for (std::int64_t i = 1; i <= 6; ++i) {
    const std::size_t before = rig.stages.requests.size();
    const std::int64_t pts = 5'000'000 + (i * 41'708);
    rig.session.handle(ring_frame(static_cast<std::uint32_t>(1 + (i % 3)), pts, 1));
    INFO("image " << i);
    REQUIRE(rig.stages.requests.size() == before + 1);
    CHECK(rig.stages.requests.back().pts_us == pts);
    rig.session.handle(subs::SubtitleFrame{.pts_us = pts, .epoch = 1});
    rig.tick();
  }
}

}  // namespace kirari::app::play
