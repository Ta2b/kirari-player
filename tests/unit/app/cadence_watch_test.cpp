// The high frame rate (cadence_watch.h), in a single case: display losses stay out of back-pressure (except
// --display-loss-pressure), the frame seen ready a round earlier, the presentation modes, the final line that
// says what bounded the frame rate and the motion-only frame rate.
#include "app/play/session/cadence_watch.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/frame_stats.h"
#include "chain/run/live_settings.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Cadence haute : pertes de l'affichage, images prêtes, bornes", "[app][cadence]") {
  CHECK(parse_swap_mode("mailbox") == SwapMode::Mailbox);
  CHECK(parse_swap_mode("relaxed") == SwapMode::Relaxed);
  CHECK_FALSE(parse_swap_mode("vsync"));
  CHECK(name(SwapMode::Immediate) == "immediate");

  // Three skipped of which two were ready on time, three gaps in the pts: a single GPU loss.
  CHECK(pressure_losses({.missing = 3, .dropped = 3, .dropped_ready = 2}, false) == 1);
  CHECK(pressure_losses({.missing = 3, .dropped = 3, .dropped_ready = 2}, true) == 3);
  CHECK(pressure_losses({.missing = 0, .dropped = 2, .dropped_ready = 2}, false) == 0);

  ReadySeen seen;
  seen.note({1, 1, 10}, 1'000);
  seen.note({1, 1, 10}, 2'000);  // the first time only
  CHECK(seen.before({1, 1, 10}, 2'000));
  CHECK(seen.before({1, 1, 10}, 1'000));        // written at the moment it becomes due: on time
  CHECK_FALSE(seen.before({1, 1, 10}, 999));    // written after: arrived late
  CHECK_FALSE(seen.before({1, 2, 10}, 5'000));  // unknown: counted as before
  CHECK_FALSE(seen.before({2, 1, 10}, 5'000));  // ring recreated: same slot and value, another frame
  for (std::uint64_t v = 0; v < 40; ++v) seen.note({1, 3, v}, 3'000);  // the ring of the last 32
  CHECK_FALSE(seen.before({1, 1, 10}, 9'000));
  // The last 32 stay: the oldest of the 32 is still known, then forgotten at the next one.
  CHECK(seen.before({1, 3, 8}, 3'000));
  seen.note({1, 4, 0}, 3'000);
  CHECK_FALSE(seen.before({1, 3, 8}, 3'000));
  CHECK(seen.before({1, 3, 9}, 3'000));

  CadenceWatch watch({.swap_mode = SwapMode::Mailbox});
  CHECK(watch.take_losses({.missing = 4, .dropped = 4, .dropped_ready = 4}) == 0);
  CHECK(watch.take_losses({.missing = 6, .dropped = 5, .dropped_ready = 4}) == 2);  // deltas
  // Interpolation suspended: the gaps are not losses, and the reading moves on anyway.
  CHECK(watch.take_losses({.missing = 96, .dropped = 5, .dropped_ready = 4}, false) == 0);
  CHECK(watch.take_losses({.missing = 97, .dropped = 5, .dropped_ready = 4}) == 1);
  CHECK(watch.summary().find("mode Rapide inactif") != std::string::npos);
  // The suspension and its 500 ms tail, the time for the ring to return the frames from before resuming
  // (#1302).
  CadenceWatch quiet({});
  CHECK(quiet.counted(false, 1'000));
  CHECK_FALSE(quiet.counted(true, 1'000));
  CHECK_FALSE(quiet.counted(false, 400'000));
  CHECK_FALSE(quiet.counted(false, 500'999));
  CHECK(quiet.counted(false, 501'000));
  // Minimum gap 6.1 ms: one reading bounded by the screen, one by the service, two by back-pressure.
  watch.sample(true, {.fps = 163.0, .step_us = 6'100, .service_us = 3'800, .pressure = 1.0}, 6'100);
  watch.sample(true, {.fps = 120.0, .step_us = 8'000, .service_us = 7'000, .pressure = 1.0}, 6'100);
  watch.sample(true, {.fps = 107.0, .step_us = 9'300, .service_us = 4'200, .pressure = 2.0}, 6'100);
  watch.sample(true, {.fps = 110.0, .step_us = 9'000, .service_us = 4'100, .pressure = 1.9}, 6'100);
  watch.sample(false, {.fps = 50.0, .step_us = 1, .service_us = 1}, 6'100);  // inactive mode: ignored
  const std::string text = watch.summary();
  CHECK(text.find("présentation mailbox") != std::string::npos);
  CHECK(text.find("pertes de l'affichage 4 (hors de la contre-pression)") != std::string::npos);
  CHECK(text.find("pertes du GPU 3") != std::string::npos);  // the suspension does not count
  CHECK(text.find("borné par l'écran 25 %, par le temps de service 25 %, par la contre-pression 50 %") !=
        std::string::npos);

  // In motion: the gap ending on a held drawing does not count there, those of the neighbouring instants do.
  FrameStats stats;
  stats.paced(0, 0, 0, false, 6'000);
  stats.paced(6'000, 0, 0, false, 6'000);
  stats.paced(48'000, 0, 0, true, 42'000);
  stats.paced(54'000, 0, 0, false, 6'000);
  watch.motion(stats.moving_frames, stats.moving_us);
  CHECK(watch.summary().find("en mouvement (hors coupes et dessins tenus) 166.7 i/s") != std::string::npos);
}

}  // namespace

TEST_CASE("Cadence haute : la reprise après une pause ne gonfle pas la contre-pression", "[app][cadence]") {
  // Fast mode started long ago (kStartUs passed): a loss counts as usual.
  LiveSettings live;
  live.set_free(true, 6'061, 0);
  CadenceWatch watch({});
  FrameStats shown;
  std::int64_t now = 20'000'000;
  watch.follow_pause(false, live, now);
  watch.poll(live, shown, now);
  shown.missing = 3;
  now += 500'000;
  watch.poll(live, shown, now);
  CHECK(live.free_info(now).pressure > 1.3);  // ×1.12³: the ordinary loss counts

  LiveSettings resumed;
  resumed.set_free(true, 6'061, 0);
  CadenceWatch after({});
  FrameStats seen;
  now = 20'000'000;
  after.poll(resumed, seen, now);
  // Ten seconds of pause, read at every round, then the resume.
  for (int k = 0; k < 20; ++k, now += 500'000) {
    after.follow_pause(true, resumed, now);
    after.poll(resumed, seen, now);
  }
  after.follow_pause(false, resumed, now);
  const std::int64_t resume_at = now;
  // The GPU comes back from its idle clocks: twenty gaps in the pts in the first second.
  for (; now < resume_at + 1'000'000; now += 100'000) {
    after.follow_pause(false, resumed, now);
    seen.missing += 2;
    if ((now - resume_at) % 500'000 == 0) after.poll(resumed, seen, now);
  }
  after.poll(resumed, seen, now);
  CHECK(resumed.free_info(now).pressure == 1.0);
  CHECK(resumed.free_info(now).lost == 0);
  // Past stabilization, a loss counts again.
  now = resume_at + 2'000'000;
  after.poll(resumed, seen, now);
  seen.missing += 3;
  now += 500'000;
  after.poll(resumed, seen, now);
  CHECK(resumed.free_info(now).pressure > 1.3);
}

}  // namespace kirari::app::play
