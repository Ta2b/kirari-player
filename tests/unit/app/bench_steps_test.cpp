#include "app/play/bench/bench_steps.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/bench/bench_events.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/settings.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

[[maybe_unused]] fs::path scratch(const std::string& name) {
  static std::atomic<int> counter{0};
  const fs::path dir = kirari::test::scratch_root() / std::format("kirari-bench-test-{}-{}", name, counter++);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

}  // namespace

TEST_CASE("the steps read \"Step n of 3\" and the overall bar never goes back", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  CHECK(step_line(BenchStep::Levels, "test des réglages « Rapide »") ==
        "Étape 2 sur 3 : test des réglages « Rapide »");
  float last = -1.0F;
  for (const BenchStep step : {BenchStep::Prepare, BenchStep::Levels, BenchStep::Explore}) {
    for (const float within : {0.0F, 0.5F, 1.0F}) {
      const float now = overall_fraction(step, within);
      CHECK(now >= last);
      last = now;
    }
  }
  CHECK(overall_fraction(BenchStep::Prepare, 0.0F) == 0.0F);
  CHECK(overall_fraction(BenchStep::Explore, 1.0F) == 1.0F);
  CHECK(overall_fraction(BenchStep::Levels, 7.0F) == overall_fraction(BenchStep::Levels, 1.0F));  // bounded
}

TEST_CASE("the shared progress renders the step, the sentence and the note that were set", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  BenchProgress progress;
  progress.set(BenchStep::Levels, "test des réglages « Normal »", 0.5F, "patience");
  auto view = progress.get();
  CHECK(view.step == BenchStep::Levels);
  CHECK(view.what == "test des réglages « Normal »");
  CHECK(view.note == "patience");
  CHECK(view.fraction == overall_fraction(BenchStep::Levels, 0.5F));
  progress.set_note("autre");
  CHECK(progress.get().note == "autre");
}

TEST_CASE("the child's last error line loses its timestamp and its channel", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  CHECK(strip_log_prefix("[2026-10-29 12:53:57.048] [app] [error] refus : GPU saturé") ==
        "refus : GPU saturé");
  CHECK(strip_log_prefix(
            "[2026-10-29 12:00:00.000] [app] [info] essai : [2026-10-29 12:00:00.000] [gpu] [warn] x") ==
        "essai : [2026-10-29 12:00:00.000] [gpu] [warn] x");
  CHECK(strip_log_prefix("sans prefixe") == "sans prefixe");
  CHECK(strip_log_prefix(std::string(500, 'a')).size() < 210);

  ChildTail tail(3);
  CHECK(tail.problem().empty());
  tail.add("[t] [app] [info] démarrage");
  tail.add("[t] [app] [error] CUDA : mémoire insuffisante");
  tail.add("[t] [app] [info] fermeture");
  CHECK(tail.problem() == "CUDA : mémoire insuffisante");  // the error, not the last line
  tail.add("[t] [app] [info] encore");
  tail.add("[t] [app] [info] et encore");  // the error falls outside the 3 lines kept
  CHECK(tail.problem() == "et encore");    // without an error: the last line
  CHECK(tail.text().contains("encore"));
  CHECK_FALSE(tail.text().contains("CUDA"));
}

TEST_CASE("a trial that rendered nothing is always explained in one sentence", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  using core::ExitKind;
  const auto exit = [](ExitKind kind, std::int64_t code) {
    return core::ProcessExit{.kind = kind, .code = code, .elapsed = std::chrono::seconds(3)};
  };
  const std::string what = "des réglages « Rapide »";
  const std::string coded =
      explain_trial(what, exit(ExitKind::Exited, 3), "refus : GPU saturé", std::chrono::seconds(190));
  CHECK(coded.starts_with("L'essai des réglages « Rapide » n'a rien rendu : refus : GPU saturé"));
  CHECK(coded.contains("code 3"));
  const std::string crash = explain_trial(what, exit(ExitKind::Crashed, 11), "", std::chrono::seconds(190));
  CHECK(crash.contains("n'a rien rendu"));
  CHECK(crash.contains("brutalement"));
  const std::string slow =
      explain_trial("de préparation", exit(ExitKind::TimedOut, 0), "", std::chrono::seconds(1210));
  CHECK(slow.contains("1210 s"));
  CHECK(slow.contains("moteur"));  // gives the probable cause: an engine build
  CHECK(explain_trial(what, exit(ExitKind::Cancelled, 0), "x", std::chrono::seconds(1)).empty());
  CHECK(explain_trial(what, exit(ExitKind::Exited, 0), "x", std::chrono::seconds(1)).empty());
  CHECK(explain_no_reading(what, "fin").contains("sans mesures lisibles"));
}

#ifndef _WIN32

namespace {

// A fake "kirari": a script that returns the playback of the requested tier, or fails above a tier.
struct FakePlayer {
  fs::path dir = scratch("fake");
  fs::path exe = dir / "kirari";

  // fail_above: higher tiers stop with an error; fail_all: all fail; sleepy: sleeps.
  FakePlayer(int fail_above, bool fail_all = false, bool sleepy = false) {
    for (int level = 0; level < kTierCount; ++level) {
      const BenchReading reading{.gpu = "RTX 4050 Laptop",
                                 .driver = "580",
                                 .run = {.level = static_cast<Tier>(level),
                                         .presents = 1500,
                                         .dropped = 0,
                                         .missing = 0,
                                         .lag_p95_us = 1000,
                                         .period_us = 16'667},
                                 // RIFE ×2 at 48 fps on the 60 Hz screen: the calibration's verdict says it
                                 // holds.
                                 .interval_mean_us = 20'833,
                                 .new_frames = 1200};
      std::ofstream(dir / std::format("lecture-{}.toml", level)) << format_reading(reading);
    }
    std::ofstream script(exe);
    script << "#!/bin/sh\n"
              "for a in \"$@\"; do case \"$a\" in\n"
              "  --bench-out=*) out=\"${a#--bench-out=}\";;\n"
              "  --bench-level=*) level=\"${a#--bench-level=}\";;\n"
              "esac; done\n"
              "[ \"$level\" = auto ] && level=2\n";
    if (sleepy) script << "sleep 30\n";
    if (fail_all) {
      script << "echo '[2026-10-29 12:00:00.000] [app] [error] SDL_CreateWindow : aucun écran' >&2\nexit 1\n";
    } else {
      script << "if [ \"$level\" -gt " << fail_above
             << " ]; then\n  echo '[2026-10-29 12:00:00.000] [app] [error] refus : GPU saturé' >&2\n  exit "
                "3\nfi\n";
    }
    script << "cp \"" << dir.string() << "/lecture-$level.toml\" \"$out\"\nexit 0\n";
    script.close();
    fs::permissions(exe, fs::perms::owner_all);
  }
  ~FakePlayer() { fs::remove_all(dir); }
  FakePlayer(const FakePlayer&) = delete;
  FakePlayer& operator=(const FakePlayer&) = delete;
};

}  // namespace

TEST_CASE("the evaluation goes up to the last level that holds and explains the trial that fails",
          "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  const FakePlayer fake(2);
  BenchProgress shown;
  const BenchPlan plan{
      .executable = fake.exe, .video = "/v/a.mkv", .work_dir = fake.dir / "w", .shown = &shown};
  std::vector<std::string> lines;
  const auto outcome =
      run_bench(plan, std::stop_token{}, [&](const std::string& line) { lines.push_back(line); });
  REQUIRE(outcome);
  CHECK(outcome->result.level == Tier::Normal);
  REQUIRE(lines.size() >= 2);
  CHECK(lines.front() == "Étape 1 sur 3 : préparation des moteurs et première mesure");
  CHECK(lines[1] == "Étape 2 sur 3 : test des réglages « Qualité »");
  REQUIRE(outcome->notes.size() == 1);
  CHECK(outcome->notes.front().starts_with(
      "L'essai des réglages « Qualité » n'a rien rendu : refus : GPU saturé"));
  CHECK(outcome->notes.front().contains("code 3"));
  CHECK(shown.get().step == BenchStep::Levels);
}

TEST_CASE("the evaluation tries no other RIFE model where no interpolation played", "[bench_steps]") {
  const FakePlayer fake(2);
  const BenchPlan plan{.executable = fake.exe, .video = "/v/a.mkv", .work_dir = fake.dir / "w"};
  // A 30 Hz display shows no frame in between: the levels play SPAN alone, at the source's 24 fps.
  BenchReading reading{
      .gpu = "RTX 4050 Laptop",
      .driver = "580",
      .run = {.level = Tier::Normal, .presents = 240, .lag_p95_us = 1000, .period_us = 33'333},
      .interval_mean_us = 41'667,
      .work_height = 1080,
      .rife_model = "rife_v4.22_lite.onnx",
      .new_frames = 240,
      .played = PlayedStages{.span = true, .rife = false}};
  std::ofstream(fake.dir / "lecture-2.toml") << format_reading(reading);
  const auto still = run_bench(plan, std::stop_token{});
  REQUIRE(still);
  CHECK(still->result.level == Tier::Normal);
  CHECK(still->result.rife_model.empty());
  CHECK(still->result.work_height == 0);
  // The same on a 60 Hz display, interpolated: the model above is tried and holds.
  reading.run.presents = 480;
  reading.run.period_us = 16'667;
  reading.interval_mean_us = 20'833;
  reading.new_frames = 480;
  reading.played = PlayedStages{.span = true, .rife = true};
  std::ofstream(fake.dir / "lecture-2.toml") << format_reading(reading);
  const auto moving = run_bench(plan, std::stop_token{});
  REQUIRE(moving);
  CHECK(moving->result.level == Tier::Normal);
  CHECK(moving->result.rife_model == "rife_v4.25.onnx");
}

TEST_CASE("a display that shows no interpolation never raises the level above the estimate",
          "[bench_steps]") {
  // bench.toml serves every display of the card: the level above plays RIFE on a faster one.
  const FakePlayer fake(4);
  BenchReading reading{.gpu = "RTX 4050 Laptop",
                       .driver = "580",
                       .run = {.presents = 240, .lag_p95_us = 1000, .period_us = 33'333},
                       .interval_mean_us = 41'667,
                       .work_height = 1080,
                       .new_frames = 240,
                       .played = PlayedStages{.span = true, .rife = false}};
  for (int level = 0; level < kTierCount; ++level) {
    reading.run.level = static_cast<Tier>(level);
    std::ofstream(fake.dir / std::format("lecture-{}.toml", level)) << format_reading(reading);
  }
  const BenchPlan plan{.executable = fake.exe, .video = "/v/a.mkv", .work_dir = fake.dir / "w"};
  const auto outcome = run_bench(plan, std::stop_token{});
  REQUIRE(outcome);
  CHECK(outcome->estimated == Tier::Normal);
  CHECK(outcome->result.level == Tier::Normal);
  CHECK(outcome->runs.size() == 1);
  CHECK(outcome->notes.size() == 1);
  // Estimated Economy, which asks for no interpolation anywhere: the level above is played, not kept.
  const fs::path small = fake.dir / "small";
  std::ofstream(small)
      << "#!/bin/sh\n"
      << "for a in \"$@\"; do case \"$a\" in *=auto) set -- \"$@\" --bench-level=0;; esac; done\n"
      << "exec '" << fake.exe.string() << "' \"$@\"\n";
  fs::permissions(small, fs::perms::owner_all);
  BenchPlan economy = plan;
  economy.executable = small;
  const auto low = run_bench(economy, std::stop_token{});
  REQUIRE(low);
  CHECK(low->estimated == Tier::Economy);
  CHECK(low->result.level == Tier::Economy);
  CHECK(low->runs.size() == 2);
}

TEST_CASE("a first failing trial gives a refusal that quotes the last error line", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  const FakePlayer fake(0, true);
  const BenchPlan plan{.executable = fake.exe, .video = "/v/a.mkv", .work_dir = fake.dir / "w"};
  const auto outcome = run_bench(plan, std::stop_token{});
  REQUIRE_FALSE(outcome);
  CHECK(outcome.error().detail.starts_with(
      "L'essai de préparation n'a rien rendu : SDL_CreateWindow : aucun écran"));
}

TEST_CASE("a trial that crashes leaves its minidump beside the player's log", "[bench_steps]") {
  const FakePlayer fake(0, true);
  const fs::path crashing = fake.dir / "crashing";
  std::ofstream(crashing)
      << "#!/bin/sh\n"
         "for a in \"$@\"; do case \"$a\" in --data-dir=*) data=\"${a#--data-dir=}\";; esac; done\n"
         "mkdir -p \"$data/crashes\" && : > \"$data/crashes/kirari-1.dmp\"\nexit 1\n";
  fs::permissions(crashing, fs::perms::owner_all);
  const BenchPlan plan{.executable = crashing,
                       .video = "/v/a.mkv",
                       .work_dir = fake.dir / "w",
                       .data = fake.dir / "data",
                       .diagnostics = fake.dir / "log"};
  REQUIRE_FALSE(run_bench(plan, std::stop_token{}));
  CHECK(fs::exists(fake.dir / "log" / "crashes" / "trial-0-kirari-1.dmp"));
  CHECK_FALSE(fs::exists(fake.dir / "data" / "crashes"));
}

TEST_CASE("cancelling stops the evaluation quickly, without waiting for the running trial", "[bench_steps]") {
  kirari::app::play::FrenchUi french;
  const FakePlayer fake(4, false, true);
  const BenchPlan plan{.executable = fake.exe, .video = "/v/a.mkv", .work_dir = fake.dir / "w"};
  std::stop_source stop;
  std::jthread canceller([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    stop.request_stop();
  });
  const auto begun = std::chrono::steady_clock::now();
  const auto outcome = run_bench(plan, stop.get_token());
  REQUIRE_FALSE(outcome);
  CHECK(outcome.error().code == RefusalCode::Cancelled);
  CHECK(std::chrono::steady_clock::now() - begun < std::chrono::seconds(15));
}

TEST_CASE("the calibration's note on a first engine build goes with the trial that built", "[bench_steps]") {
  const FakePlayer fake(4);
  // Only the first trial builds its engine.
  const fs::path builds = fake.dir / "builds";
  std::ofstream(builds) << "#!/bin/sh\n"
                        << "if [ ! -e '" << fake.dir.string() << "/built' ]; then\n"
                        << "  : > '" << fake.dir.string() << "/built'\n"
                        << "  echo 'kirari-bench {\"event\":\"build\"}'\nfi\n"
                        << "exec '" << fake.exe.string() << "' \"$@\" --bench-level=2\n";
  fs::permissions(builds, fs::perms::owner_all);
  std::ofstream(fake.dir / "a.mkv") << "clip";
  BenchProgress shown;
  const BenchPlan plan{
      .executable = builds, .video = fake.dir / "a.mkv", .work_dir = fake.dir / "w", .shown = &shown};
  std::vector<std::string> notes;
  const auto done = calibrate_machine(
      plan, PlaySettings{}, 1080, Tier::Normal, std::stop_token{},
      SearchWatch{.starts = [&](const ChainCandidate&) { notes.push_back(shown.get().note); }});
  CHECK(fs::exists(fake.dir / "built"));
  REQUIRE(notes.size() >= 2);
  for (const std::string& note : notes) CHECK(note.empty());
}

TEST_CASE("a calibration on a 24 Hz display does not try RIFE and says the display is why", "[bench_steps]") {
  const FakePlayer fake(4);
  const fs::path player = fake.dir / "variant";
  std::ofstream(player) << "#!/bin/sh\nexec '" << fake.exe.string() << "' \"$@\" --bench-level=2\n";
  fs::permissions(player, fs::perms::owner_all);
  std::ofstream(fake.dir / "a.mkv") << "clip";
  const BenchPlan plan{
      .executable = player, .video = fake.dir / "a.mkv", .work_dir = fake.dir / "w", .display_hz = 24.0};
  const auto done = calibrate_machine(plan, PlaySettings{}, 1080, Tier::Normal, std::stop_token{});
  REQUIRE(done);
  CHECK(done->motion_unseen);
  CHECK(done->chosen.span);
  REQUIRE_FALSE(done->tried.empty());
  for (const CandidateTrial& trial : done->tried) CHECK_FALSE(trial.chain.rife);
}

TEST_CASE("a calibration whose profile cannot be written says so in its result", "[bench_steps]") {
  const FakePlayer fake(4);
  const fs::path player = fake.dir / "variant";  // a calibration's run names no level
  std::ofstream(player) << "#!/bin/sh\nexec '" << fake.exe.string() << "' \"$@\" --bench-level=2\n";
  fs::permissions(player, fs::perms::owner_all);
  std::ofstream(fake.dir / "a.mkv") << "clip";
  const fs::path data = fake.dir / "data";
  fs::create_directories(data);
  const BenchPlan plan{
      .executable = player, .video = fake.dir / "a.mkv", .work_dir = fake.dir / "w", .data = data};
  const auto measure = [&] {
    return calibrate_machine(plan, PlaySettings{}, 1080, Tier::Normal, std::stop_token{});
  };
  const auto saved = measure();
  REQUIRE(saved);
  CHECK_FALSE(saved->unsaved);
  // A folder in place of the file: refused by the system whoever runs the test.
  const fs::path file = calibration_file(data, 1080, plan.display_hz);
  fs::remove(file);
  fs::create_directories(file / "kept");
  const auto refused = measure();
  REQUIRE(refused);
  CHECK((refused->unsaved || refused->on_battery));  // on battery, nothing is written
}

#endif

TEST_CASE("Bench: the child reports its events in JSON, the parent reads them back field by field (P2.11)",
          "[app][bench]") {
  using kirari::app::play::ChildBenchEvent;
  const ChildBenchEvent refusal{
      .event = "refusal", .code = "DeviceLost", .detail = "« échec » \"cité\" \\ fin"};
  const std::string line = kirari::app::play::bench_event_line(refusal);
  CHECK(line.starts_with("kirari-bench {\"event\":\"refusal\""));
  CHECK(kirari::app::play::parse_bench_event(line) == refusal);
  CHECK(kirari::app::play::parse_bench_event("kirari-bench {\"event\":\"build\",\"futur\":\"x\"}") ==
        ChildBenchEvent{.event = "build"});
  // A log line that talks about a build or a failure is not an event.
  CHECK_FALSE(kirari::app::play::parse_bench_event("[app] [info] construction de x.engine"));
  CHECK_FALSE(kirari::app::play::parse_bench_event("kirari-bench {\"event\":\"build\""));
  CHECK_FALSE(kirari::app::play::parse_bench_event("kirari-bench {}"));
}
