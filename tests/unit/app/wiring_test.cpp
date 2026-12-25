// Wiring clocks: the host clock at the speed that aligns the screen, its resumption of the audio position,
// and the clock the session and the gpu thread read (audio or host).
#include "app/play/player/wiring.h"

#include <memory>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/eventually.h"
#include "../audio/fake_sink.h"
#include "app/play/player/player_notices.h"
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

TEST_CASE("Host clock: held, it starts only when released", "[app][clock]") {
  HostClock clock;
  clock.set_rate(1.001, 0);
  clock.hold(1, 1'000'000, 0);
  CHECK(clock.snapshot().valid);
  CHECK(clock.snapshot().media_at(500'000) == 1'000'000);
  CHECK(clock.release(500'000));
  CHECK(clock.snapshot().rate == 1.001);
  CHECK(clock.snapshot().media_at(1'500'000) == 2'001'000);
  CHECK_FALSE(clock.release(1'500'000));  // running: nothing to start
  CHECK(clock.snapshot().media_at(1'500'000) == 2'001'000);
  clock.pause(1'500'000);
  clock.hold(1, 0, 2'000'000, true);  // same epoch: where it stopped
  CHECK(clock.snapshot().media_at(9'000'000) == 2'001'000);
  clock.pause(2'500'000);  // paused before the sound was there
  CHECK_FALSE(clock.release(3'000'000));
  CHECK(clock.snapshot().rate == 0.0);
  clock.hold(1, 0, 3'000'000, true);
  clock.flush(2);
  CHECK_FALSE(clock.release(3'000'000));
  CHECK_FALSE(clock.snapshot().valid);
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

TEST_CASE("Mail to main: for how long the source waits for the file", "[app][clock]") {
  MainInbox inbox(kMainInboxBounds);
  MainMail mail(inbox, nullptr);
  CHECK(mail.file_wait_us(host_now_us()) == 0);
  mail.reading_file(true);
  CHECK(mail.file_wait_us(host_now_us() + 3'000'000) >= 3'000'000);
  mail.reading_file(false);
  CHECK(mail.file_wait_us(host_now_us() + 3'000'000) == 0);
  // A read that lasts is said, a usual one is not.
  CHECK_FALSE(slow_file_notice(0));
  CHECK_FALSE(slow_file_notice(500'000));
  CHECK(slow_file_notice(3'000'000));
}

namespace {

// ThreadStages on a real audio thread and a simulated device, the host clock leading (sync to the screen).
struct LeadRig {
  explicit LeadRig(std::unique_ptr<audio::test::FakeSink> sink) {
    fake = sink.get();
    auto started = audio::AudioThread::start(std::make_unique<audio::AudioOutput>(std::move(sink)),
                                             {.player = {.pause_release_us = 50'000},
                                              .resumed = [clock = host] { clock->release(host_now_us()); }});
    REQUIRE(started);
    thread = std::move(*started);
    lead = std::make_unique<LeadClock>(thread->clock(), host);
    lead->lead_with_host(true);
    stages = std::make_unique<ThreadStages>(
        StageLinks{.audio = thread.get(), .host_clock = host, .lead = lead.get()});
  }
  std::shared_ptr<HostClock> host = std::make_shared<HostClock>();
  audio::test::FakeSink* fake = nullptr;
  std::unique_ptr<audio::AudioThread> thread;
  std::unique_ptr<LeadClock> lead;
  std::unique_ptr<ThreadStages> stages;
};

}  // namespace

TEST_CASE("Orders to the threads: leading, the host clock waits for the device a pause gave back",
          "[app][clock]") {
  auto sink = std::make_unique<audio::test::FakeSink>(audio::PcmFormat{});
  sink->follow_host_time();
  sink->set_opening_us(200'000);
  LeadRig rig(std::move(sink));
  REQUIRE(kirari::test::eventually([&] { return rig.fake->released(); }));
  REQUIRE(rig.thread->device_released());
  REQUIRE(rig.stages->play(0, 1'000'000));
  CHECK(rig.lead->snapshot().valid);
  CHECK(rig.lead->snapshot().rate == 0.0);
  SECTION("until it is open") {
    REQUIRE(kirari::test::eventually([&] { return rig.lead->snapshot().rate > 0.0; }));
    CHECK_FALSE(rig.fake->released());
    CHECK(rig.lead->snapshot().media_us == 1'000'000);  // nothing of the sound is late
    // The device is there: the next resume does not wait.
    REQUIRE(rig.stages->pause());
    REQUIRE(rig.stages->play(0, 0));
    CHECK(rig.lead->snapshot().rate == 1.0);
  }
  SECTION("or until the session no longer waits for the sound") {
    CHECK(rig.stages->audio_lost(0, 1'000'000));
    CHECK(rig.lead->snapshot().rate == 1.0);
    CHECK_FALSE(rig.stages->audio_lost(0, 1'000'000));
  }
}

TEST_CASE("Orders to the threads: leading, the host clock waits for a device that has other channels",
          "[app][clock]") {
  auto sink = std::make_unique<audio::test::FakeSink>(audio::PcmFormat{});
  sink->follow_host_time();
  sink->set_opening_us(200'000);
  sink->set_next_channels(6);  // the default output of the resume
  if (GENERATE(false, true)) sink->know_late();
  LeadRig rig(std::move(sink));
  REQUIRE(kirari::test::eventually([&] { return rig.fake->released(); }));
  REQUIRE(rig.stages->play(0, 1'000'000));
  CHECK(rig.lead->snapshot().rate == 0.0);
  REQUIRE(kirari::test::eventually([&] { return rig.lead->snapshot().rate > 0.0; }));
  // Nothing is left to open as the clock starts: it would take from the sound what the clock went on.
  CHECK(rig.fake->in_place_reopens() == 1);
  CHECK(rig.fake->taken_back() == 1);
  CHECK(rig.lead->snapshot().media_us == 1'000'000);
}

}  // namespace
}  // namespace kirari::app::play
