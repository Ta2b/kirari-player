// Wiring clocks: the host clock at the speed that aligns the screen, its resumption of the audio position,
// and the clock the session and the gpu thread read (audio or host).
#include "app/play/player/wiring.h"

#include <memory>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../audio/fake_sink.h"
#include "audio/audio_thread.h"
#include "audio/output.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Who leads: audio, except at resync speed, lost audio or sound ahead by more than 60 ms",
          "[app][clock]") {
  CHECK_FALSE(host_must_lead(1.0, false, 0));
  CHECK_FALSE(host_must_lead(1.0, false, 150'000));  // audio late: audio leads
  CHECK_FALSE(host_must_lead(1.0, false, -59'000));
  CHECK(host_must_lead(1.0, false,
                       -60'000));  // audio before the frame asks for more frames than the queue holds
  CHECK(host_must_lead(1.0, false, -300'000));
  CHECK(host_must_lead(1.0, false, -5'000'000));
  CHECK(host_must_lead(0.999, false, 0));
  CHECK(host_must_lead(1.0, true, 0));
}

TEST_CASE("Host clock: the speed applies at once while running, at the start otherwise", "[app][clock]") {
  HostClock clock;
  clock.set_rate(1.001, 0);  // not started yet: kept for the start
  CHECK_FALSE(clock.snapshot().valid);
  clock.start(1, 1'000'000, 0);
  CHECK(clock.snapshot().rate == 1.001);
  CHECK(clock.snapshot().media_at(1'000'000) == 2'001'000);
  clock.set_rate(1.0, 1'000'000);  // starts again from its position at this instant, without a jump
  CHECK(clock.snapshot().media_at(1'000'000) == 2'001'000);
  CHECK(clock.snapshot().media_at(2'000'000) == 3'001'000);
  clock.pause(2'000'000);
  clock.set_rate(1.001, 2'500'000);  // paused: nothing moves
  CHECK(clock.snapshot().rate == 0.0);
  CHECK(clock.snapshot().media_at(9'000'000) == 3'001'000);
  clock.start(1, 3'001'000, 3'000'000);
  CHECK(clock.snapshot().rate == 1.001);
  clock.pause(4'000'000);                      // at 4'002'000
  clock.start(1, 3'990'000, 5'000'000, true);  // same epoch: resumes where it stopped
  CHECK(clock.snapshot().media_at(5'000'000) == 4'002'000);
  clock.pause(5'000'000);
  clock.start(2, 7'000'000, 6'000'000, true);  // another epoch: starts from the given pts
  CHECK(clock.snapshot().media_at(6'000'000) == 7'000'000);
  clock.flush(2);
  CHECK_FALSE(clock.snapshot().valid);
  CHECK(clock.snapshot().epoch == 2);
}

TEST_CASE("Host clock: takes back the audio's position, running or paused", "[app][clock]") {
  HostClock clock;
  clock.set_rate(1.001, 0);
  const ClockSnapshot audio{.media_us = 500'000, .host_us = 100'000, .rate = 1.0, .epoch = 3, .valid = true};
  clock.adopt(audio, true, 200'000);
  CHECK(clock.snapshot().epoch == 3);
  CHECK(clock.snapshot().media_at(200'000) == 600'000);
  CHECK(clock.snapshot().rate == 1.001);
  clock.adopt(audio, false, 200'000);  // paused: stopped at the same position
  CHECK(clock.snapshot().rate == 0.0);
  CHECK(clock.snapshot().media_at(900'000) == 600'000);
  clock.adopt(ClockSnapshot{.epoch = 4}, true, 300'000);  // audio not started yet: unknown position
  CHECK_FALSE(clock.snapshot().valid);
  CHECK(clock.snapshot().epoch == 4);
}

TEST_CASE("Leading clock: audio, then the host when the display leads", "[app][clock]") {
  auto audio = std::make_shared<test::FakeClock>();
  auto host = std::make_shared<HostClock>();
  audio->value = {.media_us = 10, .valid = true};
  host->start(0, 20, 0);
  LeadClock lead(audio, host);
  CHECK_FALSE(lead.host_leads());
  CHECK(lead.snapshot().media_us == 10);
  lead.lead_with_host(true);
  CHECK(lead.snapshot().media_us == 20);
  lead.lead_with_host(false);
  CHECK(lead.snapshot().media_us == 10);
}

TEST_CASE("Orders to the threads: no sound to wait for while there is no audio output", "[app][clock]") {
  auto sink = std::make_unique<audio::test::FakeSink>(audio::PcmFormat{});
  sink->set_dormant(true);
  const audio::test::FakeSink* fake = sink.get();
  auto audio = audio::AudioThread::start(std::make_unique<audio::AudioOutput>(std::move(sink)), {});
  REQUIRE(audio);
  MainInbox inbox(kMainInboxBounds);
  const MainMail mail(inbox, audio->get());
  const ThreadStages stages(StageLinks{.mail = &mail, .audio = audio->get()});
  CHECK(stages.sound_exhausted());
  fake->bring_back();  // an output: its sound is worth waiting for
  CHECK(kirari::test::eventually([&] { return !stages.sound_exhausted(); }));
}

}  // namespace
}  // namespace kirari::app::play
