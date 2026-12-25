#include "app/play/bench/machine_calibration.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <stop_token>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/ui/calibration_run.h"
#include "chain/plan/model_choice.h"

using namespace kirari::app::play;

namespace {

// Plays the search against a machine that holds what holds accepts; returns the trials made.
template <typename Holds>
std::vector<CandidateTrial> search(Holds holds, int start_height = 0) {
  std::vector<CandidateTrial> tried;
  while (const auto chain = next_candidate(tried, start_height)) {
    REQUIRE(tried.size() < 20);
    tried.push_back({.chain = *chain, .holds = holds(*chain)});
  }
  return tried;
}

}  // namespace

TEST_CASE("the steps go up to the sequence's 1080p, on any display (A49-02)", "[machine_calibration]") {
  CHECK(calibration_heights() == std::vector<int>{1080, 720, 540, 480, 360});
}

TEST_CASE("the calibration's models are those of the level, never below (A49-01, A38-02)",
          "[machine_calibration]") {
  for (const Tier tier : {Tier::Quality, Tier::Ultra}) {
    CHECK(calibration_models(tier, true).span.find("Balanced_SPANF3_b8f64") != std::string::npos);
    CHECK(calibration_models(tier, true).rife == "rife_v4.25.onnx");
  }
  for (const Tier tier : {Tier::Economy, Tier::Fast, Tier::Normal}) {
    CHECK(calibration_models(tier, true).span.empty());  // the default SPAN, Performance Sharp
    CHECK(calibration_models(tier, true).rife == "rife_v4.22_lite.onnx");
  }
}

TEST_CASE("without matrix units, the calibration upscales with ArtCNN C4F16, like Auto",
          "[machine_calibration]") {
  for (const Tier tier : {Tier::Economy, Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra}) {
    CHECK(calibration_models(tier, false).span == kLightestSpanModel);
    CHECK(calibration_models(tier, false).rife == calibration_models(tier, true).rife);
  }
  // Quality models only raise RIFE there.
  CHECK(finer_models(false) ==
        CalibrationModels{.span = std::string(kLightestSpanModel), .rife = "rife_v4.25.onnx"});
  CHECK(finer_models(false) != calibration_models(Tier::Normal, false));
  // Calibrated Auto replays the measured upscaling: ArtCNN, not SPAN.
  CalibratedChain measured{.height = 720, .span_model = std::string(kLightestSpanModel)};
  ChainSettings settings;
  settings.preset = Preset::Auto;
  const ChainSettings played =
      apply_preset(settings, Machine{.tier = Tier::Fast, .calibrated = measured, .matrices = false},
                   kirari::core::SourceInfo{.width = 1920, .height = 1080, .fps = 23.976});
  CHECK(played.upscale);
  CHECK(played.model == kLightestSpanModel);
  CHECK(played.work_height == 720);
}

TEST_CASE("the calibration tries the wanted chain, SPAN + RIFE, first and climbs while it holds",
          "[machine_calibration]") {
  using C = ChainCandidate;
  // Everything holds, from the lowest step: SPAN + RIFE 360 → 1080, never SPAN alone; the 1080p source is
  // kept.
  auto tried = search([](const ChainCandidate&) { return true; });
  REQUIRE(tried.size() == 5);
  CHECK(tried[0].chain == C{.span = true, .rife = true, .height = 360});
  CHECK(tried[4].chain == C{.span = true, .rife = true, .height = 1080});
  for (const CandidateTrial& trial : tried) CHECK(trial.chain.rife);
  CHECK(best_candidate(tried) == tried[4].chain);
  // 540p holds at most: the climb stops at the first failure (720).
  tried = search([](const ChainCandidate& c) { return c.height <= 540; });
  REQUIRE(tried.size() == 4);
  CHECK(tried[3].chain == C{.span = true, .rife = true, .height = 720});
  CHECK(best_candidate(tried) == C{.span = true, .rife = true, .height = 540});
}

TEST_CASE("the calibration starts from the estimated level's step, goes up or down (B07-14)",
          "[machine_calibration]") {
  using C = ChainCandidate;
  // The height the estimated Auto plays on this screen (level_work_height), on the calibration's steps.
  CHECK(calibration_start_height(Tier::Ultra, 1080) == 1080);
  CHECK(calibration_start_height(Tier::Quality, 1080) == 1080);
  CHECK(calibration_start_height(Tier::Normal, 1080) == 540);
  CHECK(calibration_start_height(Tier::Normal, 1440) == 720);
  CHECK(calibration_start_height(Tier::Fast, 1080) == 480);
  CHECK(calibration_start_height(Tier::Economy, 1080) == 360);
  // A 4090 that holds everything: SPAN + RIFE 1080, one trial.
  auto tried = search([](const ChainCandidate&) { return true; }, 1080);
  REQUIRE(tried.size() == 1);
  CHECK(best_candidate(tried) == C{.span = true, .rife = true, .height = 1080});
  // Estimated Quality but 720p at most: down from 1080 to 720.
  tried = search([](const ChainCandidate& c) { return c.height <= 720; }, 1080);
  REQUIRE(tried.size() == 2);
  CHECK(tried[1].chain == C{.span = true, .rife = true, .height = 720});
  CHECK(best_candidate(tried) == C{.span = true, .rife = true, .height = 720});
  // Estimated Normal (720) and the card holds 1080: up from 720 to 1080.
  tried = search([](const ChainCandidate&) { return true; }, 720);
  REQUIRE(tried.size() == 2);
  CHECK(tried[1].chain == C{.span = true, .rife = true, .height = 1080});
  // SPAN nowhere: SPAN + RIFE goes all the way down, then RIFE alone.
  tried = search([](const ChainCandidate& c) { return !c.span; }, 720);
  CHECK(tried.size() == 4 + 1);
  CHECK(tried.back().chain == C{.span = false, .rife = true, .height = 0});
  CHECK(best_candidate(tried) == C{.span = false, .rife = true, .height = 0});
}

TEST_CASE("the calibration prefers RIFE alone to SPAN alone, SPAN alone when RIFE does not hold",
          "[machine_calibration]") {
  using C = ChainCandidate;
  // RIFE holds nowhere: SPAN + RIFE fails at the lowest step, RIFE alone too, then SPAN alone climbs.
  auto tried = search([](const ChainCandidate& c) { return c.span && !c.rife && c.height <= 540; });
  CHECK(tried.size() == 1 + 1 + 4);
  CHECK(best_candidate(tried) == C{.span = true, .rife = false, .height = 540});
  // SPAN + RIFE nowhere but RIFE alone holds: smoothness comes before SPAN alone, which is not tried.
  tried = search([](const ChainCandidate& c) { return !(c.span && c.rife); });
  REQUIRE(tried.size() == 2);
  CHECK(tried.back().chain == C{.span = false, .rife = true, .height = 0});
  CHECK(best_candidate(tried) == C{.span = false, .rife = true, .height = 0});
  // Smoothness first: 480p + RIFE, without trying 1080p alone.
  tried = search([](const ChainCandidate& c) { return !c.rife || c.height <= 480; });
  CHECK(best_candidate(tried) == C{.span = true, .rife = true, .height = 480});
  for (const CandidateTrial& trial : tried) CHECK(trial.chain.rife);
  // Nothing holds: SPAN + RIFE, RIFE alone and SPAN alone at their lightest; neither one nor the other.
  tried = search([](const ChainCandidate&) { return false; });
  CHECK(tried.size() == 3);
  CHECK_FALSE(best_candidate(tried).span);
  CHECK_FALSE(best_candidate(tried).rife);
}

TEST_CASE("a chain's settings: Custom, Hermite, the level's models in FP16, auto Fast",
          "[machine_calibration]") {
  PlaySettings base;
  base.true_hdr_peak = 800;
  const PlaySettings s = candidate_settings({.span = true, .rife = true, .height = 540}, base);
  CHECK(s.preset == Preset::Custom);
  CHECK(s.upscale);
  CHECK(s.work_height == 540);
  CHECK(s.downscale == Downscale::Hermite);
  CHECK(s.rife_model == "rife_v4.22_lite.onnx");
  CHECK(s.rife_auto);
  CHECK(s.rife_factor == 2);
  CHECK(s.true_hdr_peak == 800);                       // the rest of the user's settings
  CHECK(s.model.empty());                              // default SPAN (Performance Sharp)
  CHECK(s.span_precision == PrecisionTier::Balanced);  // what stable Auto plays
  // Quality tier: b8f64 and RIFE 4.25, at the same notch as Auto.
  const PlaySettings fine = candidate_settings({.span = true, .rife = true, .height = 1080}, base,
                                               calibration_models(Tier::Quality, true));
  CHECK(fine.model == kQualitySpanModel);
  CHECK(fine.rife_model == "rife_v4.25.onnx");
  CHECK(fine.span_precision == PrecisionTier::Balanced);
  CHECK(fine.work_height == 1080);
  const PlaySettings plain = candidate_settings({.span = false, .rife = false, .height = 0}, base);
  CHECK_FALSE(plain.upscale);
  CHECK_FALSE(plain.rife_auto);
  CHECK(plain.rife_factor == 0);
}

TEST_CASE("a trial plays the chain calibrated Auto will write, not the user's settings (A07-01)",
          "[machine_calibration]") {
  PlaySettings base;
  base.span_order = SpanOrder::Before;
  base.keep_poses = false;
  base.restore_lines = false;  // without it a SPAN trial below 1080p would play the source without SPAN
  const ChainCandidate chain{.span = true, .rife = true, .height = 720};
  const CalibrationModels models = calibration_models(Tier::Quality, true);
  const PlaySettings trial = candidate_settings(chain, base, models);
  CHECK(span_runs(trial, 1080));
  PlaySettings automatic;
  automatic.preset = Preset::Auto;
  const ChainSettings played =
      apply_preset(automatic,
                   Machine{.tier = Tier::Quality,
                           .display_height = 1440,
                           .display_hz = 60.0,
                           .calibrated = CalibratedChain{.span = true,
                                                         .rife = true,
                                                         .height = chain.height,
                                                         .span_model = models.span,
                                                         .rife_model = models.rife}},
                   kirari::core::SourceInfo{.width = 1920, .height = 1080, .fps = 24.0});
  CHECK(trial.upscale == played.upscale);
  CHECK(trial.work_height == played.work_height);
  CHECK(trial.downscale == played.downscale);
  CHECK(trial.model == played.model);
  CHECK(trial.span_precision == played.span_precision);
  CHECK(trial.span_order == played.span_order);
  CHECK(trial.motion_engine == played.motion_engine);
  CHECK(trial.rife_model == played.rife_model);
  CHECK(trial.keep_poses == played.keep_poses);
  CHECK(trial.rife_factor == played.rife_factor);  // 60 Hz on 24 fps: ×2, like the trial
}

TEST_CASE("an FPS limit does not make a trial with RIFE miss its target", "[machine_calibration]") {
  PlaySettings base;
  base.auto_cap = 40;  // under the 48 fps a trial with RIFE has to reach
  const ChainCandidate chain{.span = true, .rife = true, .height = 720};
  const CalibrationModels models = calibration_models(Tier::Quality, true);
  CHECK(trial_settings(chain, base, models).auto_cap == 0);
  // The user's settings keep it, with the chain the calibration chose.
  const MachineCalibration measured{.chosen = chain, .models = models};
  CHECK(settings_after_calibration(base, measured).auto_cap == 40);
}

TEST_CASE("calibration.toml reads back the trials and the recommendation", "[machine_calibration]") {
  MachineCalibration c{.chosen = {.span = true, .rife = true, .height = 540},
                       .tried = {{.chain = {.span = true, .rife = true, .height = 720},
                                  .holds = false,
                                  .lost_percent = 12.5,
                                  .fps = 33.0,
                                  .target_fps = 48.0},
                                 {.chain = {.span = true, .rife = true, .height = 540},
                                  .holds = true,
                                  .lost_percent = 0.4,
                                  .fps = 47.9,
                                  .low_fps = 41.0,
                                  .target_fps = 48.0}},
                       .gpu = "RTX 4070 Ti",
                       .date = "2026-11-01",
                       .display_height = 1440,
                       .version = kCudaCalibrationVersion,
                       .models = calibration_models(Tier::Quality, true),
                       .engine = "cuda",
                       .driver = "581"};
  const auto read = parse_calibration(format_calibration(c));
  REQUIRE(read);
  CHECK(read->chosen == c.chosen);
  REQUIRE(read->tried.size() == 2);
  CHECK(read->tried[1].holds);
  CHECK(read->tried[0].lost_percent == 12.5);
  CHECK(read->tried[1].fps == 47.9);
  CHECK(read->tried[1].low_fps == 41.0);
  CHECK(read->tried[1].target_fps == 48.0);
  CHECK(read->gpu == "RTX 4070 Ti");
  CHECK(read->display_height == 1440);
  CHECK(read->version == kCudaCalibrationVersion);
  CHECK(read->models == c.models);
  CHECK(read->engine == "cuda");
  CHECK(read->driver == "581");
  CHECK_FALSE(read->on_battery);
  CHECK_FALSE(parse_calibration("version = 1\n"));
  // Replayed both ways: the failure, and the close-call success; not the clear success.
  CHECK(needs_second_run(c.tried[0]));
  CHECK_FALSE(needs_second_run(c.tried[1]));
  CandidateTrial close = c.tried[1];
  close.lost_percent = 1.6;
  CHECK(needs_second_run(close));
  // On mains power, at this version: Auto follows it, with its models.
  const auto dir = kirari::test::scratch_root() / "kirari-calibration-battery";
  std::filesystem::create_directories(dir);
  REQUIRE(save_calibration(calibration_file(dir), c));
  const CalibrationHost host{.gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true, .driver = "581"};
  const auto followed = calibrated_chain(dir, host);
  REQUIRE(followed);
  CHECK(followed->height == 540);
  CHECK(followed->span_model == kQualitySpanModel);
  CHECK(followed->rife_model == "rife_v4.25.onnx");
  CHECK_FALSE(calibrated_chain(dir, {.gpu = "RTX 4090", .display_height = 1440, .on_cuda = true}));
  CHECK(calibration_use(c, {.gpu = "RTX 4070 Ti", .display_height = 2160, .on_cuda = true}) ==
        CalibrationUse::OtherMachine);
  // Measured under TensorRT, played under Vulkan (TensorRT refused or uninstalled): not followed.
  CalibrationHost vulkan = host;
  vulkan.on_cuda = false;
  CHECK(calibration_use(c, vulkan) == CalibrationUse::OtherEngine);
  CHECK_FALSE(calibrated_chain(dir, vulkan));
  // Another driver, even a new branch: followed.
  CalibrationHost updated = host;
  updated.driver = std::to_string((590U << 22U) | (10U << 14U));
  CHECK(calibration_use(c, updated) == CalibrationUse::Followed);
  // Written by a newer version (an update undone): its bounds may mean something else here (D57-05).
  MachineCalibration newer = c;
  ++newer.version;
  CHECK(calibration_use(newer, host) == CalibrationUse::OldVersion);
  // Measured on battery: read back, but Auto does not follow it.
  c.on_battery = true;
  REQUIRE(save_calibration(calibration_file(dir), c));
  CHECK(load_calibration(calibration_file(dir))->on_battery);
  CHECK(calibration_use(c, host) == CalibrationUse::OnBattery);
  CHECK_FALSE(calibrated_chain(dir, host));
  std::filesystem::remove_all(dir);
}

TEST_CASE("a calibration made at another display refresh rate is no longer followed (C37-08)",
          "[machine_calibration]") {
  MachineCalibration c{.chosen = {.span = true, .rife = true, .height = 720},
                       .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
                       .gpu = "RTX 4070 Ti",
                       .display_height = 1440,
                       .version = kCudaCalibrationVersion,
                       .engine = "cuda",
                       .display_hz = 60.0};
  const auto read = parse_calibration(format_calibration(c));
  REQUIRE(read);
  CHECK(read->display_hz == 60.0);
  const CalibrationHost at60{
      .gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true, .display_hz = 59.94};
  CHECK(calibration_use(*read, at60) == CalibrationUse::Followed);
  // Written by a newer version, then the update undone: not followed either (D57-05).
  MachineCalibration newer = *read;
  newer.version = kCudaCalibrationVersion + 1;
  CHECK(calibration_use(newer, at60) == CalibrationUse::OldVersion);
  CalibrationHost at240 = at60;
  at240.display_hz = 240.0;
  CHECK(calibration_use(*read, at240) == CalibrationUse::OtherMachine);
  // A file from before the refresh rate was recorded, and an unknown refresh rate: not compared.
  c.display_hz = 0.0;
  const auto old = parse_calibration(format_calibration(c));
  REQUIRE(old);
  CHECK(old->display_hz == 0.0);
  CHECK(calibration_use(*old, at240) == CalibrationUse::Followed);
  at240.display_hz = 0.0;
  CHECK(calibration_use(*read, at240) == CalibrationUse::Followed);
}

TEST_CASE("one calibration per display height, the old single file read back (A37-10)",
          "[machine_calibration]") {
  const auto dir = kirari::test::scratch_root() / "kirari-calibration-ecrans";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  MachineCalibration desk{.chosen = {.span = true, .rife = true, .height = 720},
                          .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
                          .gpu = "RTX 4070 Ti",
                          .display_height = 1440,
                          .version = kCudaCalibrationVersion,
                          .models = calibration_models(Tier::Quality, true),
                          .engine = "cuda"};
  const CalibrationHost at_desk{.gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true};
  const CalibrationHost at_tv{.gpu = "RTX 4070 Ti", .display_height = 2160, .on_cuda = true};
  // The old calibration.toml (1440p) still serves the desktop, not the TV.
  REQUIRE(save_calibration(calibration_file(dir), desk));
  CHECK(calibrated_chain(dir, at_desk));
  CHECK_FALSE(calibrated_chain(dir, at_tv));
  // Calibrating the TV writes its own file: the desktop keeps its own.
  MachineCalibration tv = desk;
  tv.display_height = 2160;
  tv.chosen.height = 1080;
  REQUIRE(save_calibration(calibration_file(dir, 2160), tv));
  CHECK(calibration_file(dir, 2160).filename() == "calibration-2160p.toml");
  REQUIRE(calibrated_chain(dir, at_tv));
  CHECK(calibrated_chain(dir, at_tv)->height == 1080);
  REQUIRE(calibrated_chain(dir, at_desk));
  CHECK(calibrated_chain(dir, at_desk)->height == 720);
  CHECK(load_calibration_at(dir, 2160)->display_height == 2160);
  CHECK(load_calibration_at(dir, 1440)->display_height == 1440);
  std::filesystem::remove_all(dir);
}

TEST_CASE("two displays of the same height at other refresh rates each keep their calibration",
          "[machine_calibration]") {
  const auto dir = kirari::test::scratch_root() / "kirari-calibration-frequences";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  MachineCalibration tv{.chosen = {.span = true, .rife = true, .height = 720},
                        .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
                        .gpu = "RTX 4070 Ti",
                        .date = "2026-12-01",
                        .display_height = 1080,
                        .version = kCudaCalibrationVersion,
                        .models = calibration_models(Tier::Quality, true),
                        .engine = "cuda",
                        .display_hz = 60.0};
  MachineCalibration monitor = tv;
  monitor.date = "2026-12-02";
  monitor.chosen.height = 540;
  monitor.display_hz = 143.98;
  CHECK(calibration_file(dir, 1080, 59.94).filename() == "calibration-1080p-60hz.toml");
  REQUIRE(save_calibration(calibration_file(dir, 1080, tv.display_hz), tv));
  REQUIRE(save_calibration(calibration_file(dir, 1080, monitor.display_hz), monitor));
  const CalibrationHost at_tv{
      .gpu = "RTX 4070 Ti", .display_height = 1080, .on_cuda = true, .display_hz = 59.94};
  const CalibrationHost at_monitor{
      .gpu = "RTX 4070 Ti", .display_height = 1080, .on_cuda = true, .display_hz = 144.0};
  REQUIRE(calibrated_chain(dir, at_tv));
  CHECK(calibrated_chain(dir, at_tv)->height == 720);
  REQUIRE(calibrated_chain(dir, at_monitor));
  CHECK(calibrated_chain(dir, at_monitor)->height == 540);
  // The file of an older version, by height alone, still serves a refresh rate without its own.
  MachineCalibration older = tv;
  older.display_hz = 0.0;
  older.chosen.height = 480;
  REQUIRE(save_calibration(calibration_file(dir, 1080), older));
  CHECK(load_calibration_at(dir, 1080, 75.0)->chosen.height == 480);
  // E57-11: a damaged file of the screen does not hide the valid profile by height.
  std::ofstream(calibration_file(dir, 1080, 75.0)) << "version = [cut short";
  REQUIRE(load_calibration_at(dir, 1080, 75.0));
  CHECK(load_calibration_at(dir, 1080, 75.0)->chosen.height == 480);
  std::filesystem::remove(calibration_file(dir, 1080, 75.0));
  // Every file, the newest first.
  const std::vector<MachineCalibration> all = load_calibrations(dir);
  REQUIRE(all.size() == 3);
  CHECK(all.front().date == "2026-12-02");
  std::filesystem::remove_all(dir);
}

TEST_CASE("a calibration is followed where its engine plays, not where it is only preferred",
          "[machine_calibration]") {
  MachineCalibration fell_back{
      .chosen = {.span = true, .rife = true, .height = 540},
      .tried = {{.chain = {.span = true, .rife = true, .height = 540}, .holds = true}},
      .gpu = "RTX 2070 Super",
      .display_height = 1080,
      .engine = "vulkan",
      .requested_engine = "cuda"};
  const CalibrationHost on_cuda{.gpu = "RTX 2070 Super", .display_height = 1080, .on_cuda = true};
  CalibrationHost on_vulkan = on_cuda;
  on_vulkan.on_cuda = false;
  // The kernel verdict refused CUDA during the runs. Playback opens on CUDA, before its own verdict.
  CHECK(calibration_use(fell_back, on_cuda) == CalibrationUse::Followed);
  // The second episode, on the Vulkan already open; or a card that does not run CUDA, then Vulkan chosen in
  // the settings: the engine of the measure plays either way.
  CHECK(calibration_use(fell_back, on_vulkan) == CalibrationUse::Followed);
  MachineCalibration under_vulkan = fell_back;
  under_vulkan.requested_engine = "vulkan";
  CHECK(calibration_use(under_vulkan, on_vulkan) == CalibrationUse::Followed);
  CHECK(calibration_use(under_vulkan, on_cuda) == CalibrationUse::OtherEngine);
  // Measured really under CUDA, played under Vulkan: its bounds overflow Vulkan, even with CUDA preferred.
  MachineCalibration under_cuda = fell_back;
  under_cuda.engine = "cuda";
  under_cuda.version = kCudaCalibrationVersion;
  CHECK(calibration_use(under_cuda, on_vulkan) == CalibrationUse::OtherEngine);
  CHECK(calibration_use(under_cuda, on_cuda) == CalibrationUse::Followed);
  const auto read = parse_calibration(format_calibration(fell_back));
  REQUIRE(read);
  CHECK(read->requested_engine == "cuda");
  // An older file without it: the engine that played stands for it.
  MachineCalibration older = fell_back;
  older.requested_engine.clear();
  CHECK(calibration_use(older, on_cuda) == CalibrationUse::OtherEngine);
  CHECK(calibration_use(older, on_vulkan) == CalibrationUse::Followed);
}

TEST_CASE("the followed chain carries the stages it measured; the file, the stability",
          "[machine_calibration]") {
  MachineCalibration sharp_only{
      .chosen = {.span = true, .rife = false, .height = 720},
      .tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true}},
      .gpu = "RTX 3070",
      .display_height = 1080,
      .engine = "vulkan",
      .steady = false};
  const CalibrationHost host{.gpu = "RTX 3070", .display_height = 1080};
  const auto followed = followed_chain(sharp_only, host);
  REQUIRE(followed);
  CHECK(followed->tried_span);
  CHECK_FALSE(followed->tried_rife);  // RIFE ticked again: auto_config plays its bounded estimate
  const auto read = parse_calibration(format_calibration(sharp_only));
  REQUIRE(read);
  CHECK(read->steady == false);
  CHECK_FALSE(stability_differs(*read, false, false));
  CHECK(stability_differs(*read, true, false));
  sharp_only.steady = true;
  sharp_only.steady_full = true;
  const auto full = parse_calibration(format_calibration(sharp_only));
  REQUIRE(full);
  CHECK(full->steady_full);
  CHECK(stability_differs(*full, true, false));  // half size now: measured again
  CHECK_FALSE(stability_differs(*full, true, true));
  // An older file does not say.
  sharp_only.steady.reset();
  CHECK_FALSE(parse_calibration(format_calibration(sharp_only))->steady.has_value());
}

TEST_CASE("a calibration.toml from before version 2 reads but Auto no longer follows it",
          "[machine_calibration]") {
  // As written by 0.10: trials bounded to half the screen, SPAN FP8, RIFE 4.22 lite.
  constexpr std::string_view kOld = R"(version = 1
gpu = "RTX 4070 Ti"
date = "2026-11-01"
display_height = 1440
span_fp8 = true
on_battery = false

[chosen]
span = true
rife = true
height = 720

[[trials]]
span = true
rife = true
height = 720
holds = true
lost_percent = 0.4
fps = 47.9
low_fps = 41.0
target_fps = 48.0
)";
  const auto read = parse_calibration(kOld);
  REQUIRE(read);
  CHECK(read->version == 1);
  CHECK(read->chosen == ChainCandidate{.span = true, .rife = true, .height = 720});
  CHECK(read->models.span.empty());
  const auto dir = kirari::test::scratch_root() / "kirari-calibration-v1";
  std::filesystem::create_directories(dir);
  REQUIRE(save_calibration(calibration_file(dir), *read));  // keeps its version: always old
  CHECK(load_calibration(calibration_file(dir))->version == 1);
  const CalibrationHost host{.gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true};
  CHECK(calibration_use(*read, host) == CalibrationUse::OldVersion);
  CHECK_FALSE(calibrated_chain(dir, host));
  std::filesystem::remove_all(dir);
}

namespace {

// A ten-second playback on a 60 Hz screen: without loss, fps new frames per second.
BenchReading reading_at(double fps, std::int64_t uninterpolated = 0) {
  BenchReading reading{.gpu = "RTX 4070 Ti", .driver = "581", .engine = "cuda"};
  reading.run = {.presents = 600, .lag_p95_us = 4000, .period_us = 16'667};
  reading.interval_mean_us = static_cast<std::int64_t>(1e6 / fps);
  reading.interval_p99_us = reading.interval_mean_us * 2;
  reading.new_frames = static_cast<std::int64_t>(fps * 10.0);
  reading.uninterpolated = uninterpolated;
  return reading;
}

}  // namespace

TEST_CASE("a trial with RIFE only holds if RIFE really doubles the frame rate (A07-02)",
          "[machine_calibration]") {
  const ChainCandidate both{.span = true, .rife = true, .height = 540};
  const ChainCandidate alone{.span = true, .rife = false, .height = 540};
  // Fast lowered the factor for lack of time: 26 fps for 48, no frame lost. Before, "holds".
  const BenchReading cut = reading_at(26.0);
  CHECK(holds(cut.run));
  CHECK_FALSE(trial_holds(both, cut, 48.0));
  CHECK(trial_holds(both, reading_at(47.5), 48.0));
  // The sequence's cuts and held drawings do not count against RIFE: 43 fps and 4.5 instants per second left
  // without a frame on purpose make 47.5.
  CHECK_FALSE(trial_holds(both, reading_at(43.0), 48.0));
  CHECK(trial_holds(both, reading_at(43.0, 45), 48.0));
  // Without RIFE, the achieved frame rate does not enter the verdict; losses always do.
  CHECK(trial_holds(alone, reading_at(24.0), 24.0));
  BenchReading lossy = reading_at(47.9);
  lossy.run.dropped = 60;
  CHECK_FALSE(trial_holds(both, lossy, 48.0));
  // Losses are counted per target frame, not per presentation: 12 losses in ten seconds at 60 Hz make 2% of
  // presentations, but 5% of the 240 frames of a 24 fps sequence.
  BenchReading jerky = reading_at(24.0);
  jerky.run.dropped = 12;
  CHECK(holds(jerky.run));
  CHECK_FALSE(trial_holds(alone, jerky, 24.0));
  jerky.run.dropped = 1;  // one frame in 240: holds
  CHECK(trial_holds(alone, jerky, 24.0));
  jerky.run.dropped = 2;  // two in 240: more than 0.5%
  CHECK_FALSE(trial_holds(alone, jerky, 24.0));
  // A playback without a count (older player): the raw frame rate.
  BenchReading old = reading_at(47.0);
  old.new_frames = 0;
  CHECK(credited_fps(old) > 46.9);
  CHECK(credited_fps(BenchReading{}) == 0.0);
  // The target frame rate: doubled, without exceeding the screen nor going below the source; an unknown
  // screen bounds nothing.
  CHECK(trial_target_fps(alone, 16'667) == 24.0);
  CHECK(trial_target_fps(both, 16'667) == 48.0);
  CHECK(trial_target_fps(both, 0) == 48.0);
  CHECK(trial_target_fps(both, 25'000) == 40.0);
  CHECK(trial_target_fps(both, 41'667) == 24.0);
  CHECK(trial_target_fps(both, 41'708) == 24.0);  // 23.976 Hz
}

TEST_CASE("the search lowers SPAN + RIFE to the step where RIFE really runs (A07-02, A07-11)",
          "[machine_calibration]") {
  // From 720p: RIFE misses a little at 720p (44 fps for 48), far at 540p (26 fps, Fast cut it), holds at
  // 480p.
  std::map<int, int> played;  // per height, the SPAN + RIFE trials played
  const TrialPlayer play = [&](const ChainCandidate& chain, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    ++played[chain.height];
    if (chain.height >= 720) return reading_at(44.0);
    return reading_at(chain.height > 480 ? 26.0 : 47.8);
  };
  const auto trials = run_calibration_trials(play, std::stop_token{}, {}, {.height = 720});
  REQUIRE(trials);
  CHECK(trials->gpu == "RTX 4070 Ti");
  CHECK(trials->driver == "581");
  CHECK(trials->engine == "cuda");
  CHECK(best_candidate(trials->tried) == ChainCandidate{.span = true, .rife = true, .height = 480});
  // A close miss is replayed once; a clear miss is not (a second pass would not turn it around); a trial
  // that holds with margin is not.
  CHECK(played[720] == 2);
  CHECK(played[540] == 1);
  CHECK(played[480] == 1);
  CHECK(played.count(1080) == 0);  // above the first failure: not tried
  for (const CandidateTrial& trial : trials->tried)
    if (trial.chain.rife && trial.chain.height > 480) CHECK_FALSE(trial.holds);
  // The clear miss: a credited rate under 75 % of the target.
  CHECK(clearly_short(reading_at(26.0), 48.0));
  CHECK_FALSE(clearly_short(reading_at(44.0), 48.0));
  CHECK_FALSE(clearly_short(reading_at(26.0, 200), 48.0));  // its held drawings count for it
  CHECK_FALSE(clearly_short(BenchReading{}, 48.0));         // nothing measured: not a verdict
  // A cold start that stalls lengthens the mean, not the median: the run keeps its replay.
  BenchReading cold = reading_at(30.0);
  cold.interval_median_us = static_cast<std::int64_t>(1e6 / 47.0);
  CHECK_FALSE(clearly_short(cold, 48.0));
  cold.interval_median_us = static_cast<std::int64_t>(1e6 / 30.0);  // steadily slow: a clear miss
  CHECK(clearly_short(cold, 48.0));
}

TEST_CASE("the search replays every close miss, reaches SPAN alone, and reports each trial",
          "[machine_calibration]") {
  // Nothing with RIFE holds and every miss is close; SPAN alone holds at 480p only. Every close miss is
  // replayed (a cold start), each chain at most twice, and SPAN alone at 480p is found within the guard of
  // kMaxCalibrationRuns.
  std::map<ChainCandidate, int, bool (*)(const ChainCandidate&, const ChainCandidate&)> played(
      [](const ChainCandidate& a, const ChainCandidate& b) {
        return std::tie(a.span, a.rife, a.height, a.finer) < std::tie(b.span, b.rife, b.height, b.finer);
      });
  int runs = 0;
  const TrialPlayer play = [&](const ChainCandidate& chain, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    ++runs;
    ++played[chain];
    BenchReading reading = reading_at(chain.rife ? 44.0 : 24.0);
    if (chain.rife || chain.height > 480) reading.run.dropped = 30;
    return reading;
  };
  int started = 0;
  std::size_t recorded = 0;
  const SearchWatch watch{.starts = [&](const ChainCandidate&) { ++started; },
                          .recorded = [&](const CandidateTrial&) { ++recorded; }};
  const auto trials = run_calibration_trials(play, std::stop_token{}, watch, {.height = 720});
  REQUIRE(trials);
  CHECK(started == runs);
  CHECK(recorded >= trials->tried.size());
  CHECK(best_candidate(trials->tried) == ChainCandidate{.span = true, .rife = false, .height = 480});
  CHECK(runs == (4 * 2) + 2 + (2 * 2) + 1);  // SPAN + RIFE 720 to 360, RIFE alone, SPAN 720 and 540, 480
  // A refusal of the first runs with RIFE (model missing, video memory full) is not the end: SPAN alone.
  const TrialPlayer no_rife = [](const ChainCandidate& chain, int,
                                 bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (chain.rife) return std::unexpected(kirari::Refusal{kirari::RefusalCode::DecodeFailed, "no RIFE"});
    return reading_at(24.0);
  };
  const auto without_rife = run_calibration_trials(no_rife, std::stop_token{}, {}, {.height = 720});
  REQUIRE(without_rife);
  CHECK(best_candidate(without_rife->tried) == ChainCandidate{.span = true, .rife = false, .height = 1080});
  CHECK(without_rife->gpu == "RTX 4070 Ti");
  CHECK(runs < kMaxCalibrationRuns);
  for (const auto& [chain, count] : played) CHECK(count <= 2);
}

TEST_CASE("the search always goes to its end, however long its runs take", "[machine_calibration]") {
  // Each run takes forty seconds and nothing with RIFE holds; SPAN alone holds at 480p only. The search goes
  // on well past two minutes and finds it, rather than stopping on a lower step or failing.
  int runs = 0;
  const TrialPlayer slow = [&](const ChainCandidate& chain, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    ++runs;
    if (!chain.rife && chain.height <= 480) return reading_at(24.0);
    BenchReading reading = reading_at(10.0);
    reading.run.dropped = 300;
    return reading;
  };
  const auto found = run_calibration_trials(slow, std::stop_token{}, {}, {.height = 1080});
  REQUIRE(found);
  CHECK(runs * 40 > 180);
  CHECK(best_candidate(found->tried) == ChainCandidate{.span = true, .rife = false, .height = 480});
}

TEST_CASE("a first trial sent to Vulkan does not discard the CUDA trials", "[machine_calibration]") {
  // The kernel verdict is per size: SPAN + RIFE at 1080p plays on Vulkan and does not hold there; below it
  // plays on CUDA and holds. Each trial counts on the engine that played it, as playback will.
  const TrialPlayer play = [](const ChainCandidate& chain, int,
                              bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (chain.height == 1080) {
      BenchReading slow = reading_at(chain.rife ? 30.0 : 20.0);
      slow.engine = "vulkan";
      return slow;
    }
    return reading_at(chain.rife ? 47.9 : 24.0);
  };
  const auto trials = run_calibration_trials(play, std::stop_token{}, {}, {.height = 1080});
  REQUIRE(trials);
  CHECK(trials->engine == "vulkan");  // the first reading's
  CHECK(best_candidate(trials->tried) == ChainCandidate{.span = true, .rife = true, .height = 720});
  for (const CandidateTrial& trial : trials->tried)
    CHECK(trial.engine == (trial.chain.height == 1080 ? "vulkan" : "cuda"));
}

TEST_CASE("the search: stop requested, first trial empty, timeout replayed (A07-11)",
          "[machine_calibration]") {
  std::stop_source stop;
  const TrialPlayer cancelled = [&](const ChainCandidate&, int,
                                    bool) -> std::expected<BenchReading, kirari::Refusal> {
    stop.request_stop();
    return reading_at(24.0);
  };
  const auto stopped = run_calibration_trials(cancelled, stop.get_token(), {});
  REQUIRE_FALSE(stopped);
  CHECK(stopped.error().code == kirari::RefusalCode::Cancelled);

  const TrialPlayer nothing = [](const ChainCandidate&, int,
                                 bool) -> std::expected<BenchReading, kirari::Refusal> {
    return std::unexpected(kirari::Refusal{kirari::RefusalCode::DecodeFailed, "nothing"});
  };
  const auto empty = run_calibration_trials(nothing, std::stop_token{}, {});
  REQUIRE_FALSE(empty);
  CHECK(empty.error().code == kirari::RefusalCode::DecodeFailed);

  // A timeout exceeded (an engine build): the same trial, once, with the long timeout.
  int calls = 0;
  bool long_second = false;
  const TrialPlayer slow_build = [&](const ChainCandidate& chain, int,
                                     bool first) -> std::expected<BenchReading, kirari::Refusal> {
    ++calls;
    if (calls == 2) {
      kirari::Refusal refusal{kirari::RefusalCode::DecodeFailed, "timeout"};
      refusal.key = std::string(kTrialTimedOutKey);
      return std::unexpected(std::move(refusal));
    }
    if (calls == 3) long_second = first && chain.height == 480;
    return reading_at(chain.rife ? 47.9 : 24.0);
  };
  bool reported = false;
  const auto built = run_calibration_trials(slow_build, std::stop_token{},
                                            {.recorded = [&](const CandidateTrial&) { reported = true; }});
  REQUIRE(built);
  CHECK(long_second);
  CHECK(reported);
  CHECK(best_candidate(built->tried) == ChainCandidate{.span = true, .rife = true, .height = 1080});
}

TEST_CASE("the search: a run that reads nothing is replayed once, a hang stops it", "[machine_calibration]") {
  const auto refused = [](bool timed_out) {
    kirari::Refusal refusal{kirari::RefusalCode::DecodeFailed, timed_out ? "timeout" : "crash"};
    if (timed_out) refusal.key = std::string(kTrialTimedOutKey);
    return std::unexpected(std::move(refusal));
  };
  // A one-off crash of the first run (engines loading): replayed, and SPAN + RIFE is still found.
  int calls = 0;
  const TrialPlayer crash_once = [&](const ChainCandidate& chain, int,
                                     bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (++calls == 1) return refused(false);
    return reading_at(chain.rife ? 47.9 : 24.0);
  };
  const auto crashed = run_calibration_trials(crash_once, std::stop_token{}, {}, {.height = 360});
  REQUIRE(crashed);
  CHECK(best_candidate(crashed->tried) == ChainCandidate{.span = true, .rife = true, .height = 1080});
  // A child that hangs past a build's delay too, before any reading: the search stops, as on main, instead
  // of waiting as long on every further chain.
  int hung_runs = 0;
  const TrialPlayer hang = [&](const ChainCandidate&, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    ++hung_runs;
    return refused(true);
  };
  const auto hung = run_calibration_trials(hang, std::stop_token{}, {}, {.height = 1080});
  REQUIRE_FALSE(hung);
  CHECK(hung.error().key == kTrialTimedOutKey);
  CHECK(hung_runs == 2);
  // RIFE that crashes every time: each chain with it twice, then SPAN alone.
  int rife_runs = 0;
  const TrialPlayer rife_crashes = [&](const ChainCandidate& chain, int,
                                       bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (chain.rife) {
      ++rife_runs;
      return refused(false);
    }
    return reading_at(24.0);
  };
  const auto spanned = run_calibration_trials(rife_crashes, std::stop_token{}, {}, {.height = 720});
  REQUIRE(spanned);
  CHECK(best_candidate(spanned->tried) == ChainCandidate{.span = true, .rife = false, .height = 1080});
  CHECK(rife_runs % 3 == 0);  // twice, then once more after SPAN alone read
  // Two crashes in a row on the first run: set aside, played again after the first reading, and SPAN + RIFE
  // is found instead of lost for good.
  int first_calls = 0;
  const TrialPlayer crash_twice = [&](const ChainCandidate& chain, int,
                                      bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (++first_calls <= 2) return refused(false);
    return reading_at(chain.rife ? 47.9 : 24.0);
  };
  const auto recovered = run_calibration_trials(crash_twice, std::stop_token{}, {}, {.height = 1080});
  REQUIRE(recovered);
  CHECK(best_candidate(recovered->tried) == ChainCandidate{.span = true, .rife = true, .height = 1080});
  // After a reading, two chains in a row that read nothing even replayed: the search stops on what it read,
  // instead of recording "does not hold" chain after chain or throwing the readings away.
  int silent_calls = 0;
  const TrialPlayer dies = [&](const ChainCandidate&, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (++silent_calls == 1) return reading_at(20.0);  // a clear miss: no replay
    return refused(false);
  };
  // F12-02: no trial read held, so "nothing holds" would be a verdict on chains that never played (RIFE
  // alone, SPAN alone not even tried): the measure did not finish, and no profile is written.
  const auto died = run_calibration_trials(dies, std::stop_token{}, {}, {.height = 1080});
  REQUIRE_FALSE(died);
  CHECK(died.error().code == kirari::RefusalCode::DecodeFailed);
  CHECK(silent_calls == 1 + (2 * 2));
  // A trial read that holds stays a result: the search concludes on it (a card that holds 720p and fails
  // above it).
  int held_calls = 0;
  const TrialPlayer holds_then_dies = [&](const ChainCandidate& chain, int,
                                          bool) -> std::expected<BenchReading, kirari::Refusal> {
    if (++held_calls == 1) return reading_at(chain.rife ? 47.9 : 24.0);
    return refused(false);
  };
  const auto kept = run_calibration_trials(holds_then_dies, std::stop_token{}, {}, {.height = 720});
  REQUIRE(kept);
  CHECK(best_candidate(kept->tried) == ChainCandidate{.span = true, .rife = true, .height = 720});
}

// F12-09: the long delay of a first preparation is given once per chain: a child that hung through it is not
// waited for as long again before the search gives up.
TEST_CASE("the search gives the long delay once per chain", "[machine_calibration]") {
  std::vector<bool> long_delays;
  const TrialPlayer hang = [&](const ChainCandidate&, int,
                               bool first) -> std::expected<BenchReading, kirari::Refusal> {
    long_delays.push_back(first);
    kirari::Refusal refusal{kirari::RefusalCode::DecodeFailed, "timeout"};
    refusal.key = std::string(kTrialTimedOutKey);
    return std::unexpected(std::move(refusal));
  };
  REQUIRE_FALSE(run_calibration_trials(hang, std::stop_token{}, {}, {.height = 1080}));
  CHECK(long_delays == std::vector<bool>{true, false});
}

// F12-01: a bench run refuses a whole stage rather than dropping it, but plays on without TemporalFix refused
// at preparation, and with the default model when the asked one is missing: the trial then measured a lighter
// chain than the one it is recorded as.
TEST_CASE("a trial whose child played less than its chain does not hold", "[machine_calibration]") {
  const ChainCandidate both{.span = true, .rife = true, .height = 1080};
  const SearchStart asked{.steady = true,
                          .models = {.span = "span.onnx", .rife = "rife_v4.25.onnx"},
                          .finer = {.span = "finer.onnx", .rife = "rife_v4.25.onnx"}};
  BenchReading reading = reading_at(47.9);
  CHECK(unplayed_part(both, reading, asked).empty());  // an older player says nothing
  const PlayedStages whole{
      .span = true, .rife = true, .span_model = "span.onnx", .rife_model = "rife_v4.25.onnx"};
  reading.played = whole;
  CHECK(unplayed_part(both, reading, asked).empty());
  PlayedStages played = whole;
  played.span = false;
  reading.played = played;
  CHECK(unplayed_part(both, reading, asked) == "SPAN");
  played = whole;
  played.temporal_fix_refused = true;
  reading.played = played;
  CHECK(unplayed_part(both, reading, asked) == "stabilization");
  CHECK(unplayed_part(both, reading, SearchStart{}).empty());                   // not asked
  CHECK(unplayed_part({.span = false, .rife = true}, reading, asked).empty());  // nothing to stabilize
  played = whole;
  played.rife_model = "rife_v4.22_lite.onnx";
  reading.played = played;
  CHECK(unplayed_part(both, reading, asked) == "rife_v4.22_lite.onnx");
  reading.played = whole;
  CHECK(unplayed_part({.span = true, .rife = true, .height = 1080, .finer = true}, reading, asked) ==
        "span.onnx");
  // The search: at 1080p TemporalFix is refused (video memory) and the child plays on without it at full
  // speed; 720p holds with it. Before, 1080p was kept and its bounds counted a stabilization that never ran.
  const TrialPlayer play = [](const ChainCandidate& chain, int,
                              bool) -> std::expected<BenchReading, kirari::Refusal> {
    BenchReading r = reading_at(chain.rife ? 47.9 : 24.0);
    r.played =
        PlayedStages{.span = chain.span, .rife = chain.rife, .temporal_fix_refused = chain.height >= 1080};
    return r;
  };
  const auto trials = run_calibration_trials(play, std::stop_token{}, {}, {.height = 720, .steady = true});
  REQUIRE(trials);
  CHECK(best_candidate(trials->tried) == ChainCandidate{.span = true, .rife = true, .height = 720});
  // The notice says so, not that its frames came late, and the file keeps it.
  const MachineCalibration kept{.chosen = {.span = true, .rife = true, .height = 720},
                                .tried = trials->tried};
  CHECK(calibration_notice(kept).contains("could not run in full"));
  const auto read = parse_calibration(format_calibration(kept));
  REQUIRE(read);
  CHECK(calibration_notice(*read).contains("could not run in full"));
}

// F12-03: "Check the kernels" off can take slower kernels under Vulkan: a profile measured with it is not
// followed without it, nor the reverse; under CUDA it only runs once at opening.
TEST_CASE("a Vulkan profile is only followed with the kernel check it was measured with",
          "[machine_calibration]") {
  MachineCalibration c{.chosen = {.span = true, .rife = true, .height = 1080},
                       .tried = {{.chain = {.span = true, .rife = true, .height = 1080}, .holds = true}},
                       .gpu = "RX 7800 XT",
                       .display_height = 1440,
                       .version = kCalibrationVersion,
                       .engine = "vulkan"};
  CHECK(c.kernel_check);
  c.kernel_check = false;
  const auto read = parse_calibration(format_calibration(c));
  REQUIRE(read);
  CHECK_FALSE(read->kernel_check);
  // A file from before the key: measured with the default, checked.
  std::string older = format_calibration(c);
  older.erase(older.find("kernel_check"),
              older.find('\n', older.find("kernel_check")) - older.find("kernel_check") + 1);
  const auto old = parse_calibration(older);
  REQUIRE(old);
  CHECK(old->kernel_check);
  CalibrationHost host{.gpu = "RX 7800 XT", .display_height = 1440, .on_cuda = false};
  CHECK(calibration_use(*old, host) == CalibrationUse::Followed);  // unknown now: not compared
  host.kernel_check = false;
  CHECK(calibration_use(*old, host) == CalibrationUse::OtherChecks);
  CHECK(calibration_use(*read, host) == CalibrationUse::Followed);
  CHECK_FALSE(followed_chain(*old, host));
  // Under CUDA the check is the verdict at opening, not a cost per frame.
  MachineCalibration cuda = *old;
  cuda.engine = "cuda";
  cuda.version = kCudaCalibrationVersion;
  CHECK(calibration_use(
            cuda, {.gpu = "RX 7800 XT", .display_height = 1440, .on_cuda = true, .kernel_check = false}) ==
        CalibrationUse::Followed);
}

// Full precision doubles SPAN's cost under Vulkan: the bounds measured in FP16 would overflow the card, those
// measured in FP32 would hold it back.
TEST_CASE("a Vulkan profile is only followed at the precision it was measured with",
          "[machine_calibration]") {
  MachineCalibration c{.chosen = {.span = true, .rife = true, .height = 1080},
                       .tried = {{.chain = {.span = true, .rife = true, .height = 1080}, .holds = true}},
                       .gpu = "RX 7800 XT",
                       .display_height = 1440,
                       .version = kCalibrationVersion,
                       .engine = "vulkan",
                       .fast_precision = false};
  const std::string text = format_calibration(c);
  const auto read = parse_calibration(text);
  REQUIRE(read);
  CHECK_FALSE(read->fast_precision);
  // A file from before the key: measured at the default.
  const auto old = parse_calibration(
      "version = 12\ngpu = \"RX 7800 XT\"\ndisplay_height = 1440\nengine = \"vulkan\"\n"
      "chosen = { span = true, rife = true, height = 1080 }\n"
      "[[trials]]\nspan = true\nrife = true\nheight = 1080\nholds = true\n");
  REQUIRE(old);
  CHECK(old->fast_precision);
  CalibrationHost host{.gpu = "RX 7800 XT", .display_height = 1440, .on_cuda = false};
  CHECK(calibration_use(*old, host) == CalibrationUse::Followed);  // unknown now: not compared
  host.fast_precision = false;
  CHECK(calibration_use(*old, host) == CalibrationUse::OtherPrecision);
  CHECK(calibration_use(*read, host) == CalibrationUse::Followed);
  CHECK_FALSE(followed_chain(*old, host));
  MachineCalibration cuda = *old;
  cuda.engine = "cuda";
  cuda.version = kCudaCalibrationVersion;
  host.on_cuda = true;
  CHECK(calibration_use(cuda, host) == CalibrationUse::Followed);
}

// F12-05, F12-06: the end's notice names the real cause of the heavier failure on the verdict's scale, and
// does not present a stage the user did not want as given up for speed.
TEST_CASE("the end of the calibration names the real cause and only the wanted stages",
          "[machine_calibration]") {
  const ChainCandidate full{.span = true, .rife = true, .height = 1080};
  const ChainCandidate low{.span = true, .rife = true, .height = 720};
  MachineCalibration c;
  c.models = {.span = std::string(kQualitySpanModel), .rife = std::string(kQualityRifeModel)};
  c.chosen = low;
  // Refused on its delay: 0.1 % per target frame, under the 0.5 % allowed, and RIFE at its target.
  c.tried = {{.chain = full,
              .holds = false,
              .lost_percent = 0.4,
              .fps = 48.0,
              .target_fps = 48.0,
              .lost_per_image = 0.001},
             {.chain = low,
              .holds = true,
              .lost_percent = 0.0,
              .fps = 48.0,
              .target_fps = 48.0,
              .lost_per_image = 0.0}};
  std::string notice = calibration_notice(c);
  CHECK(notice.contains("too late"));
  CHECK_FALSE(notice.contains("0.4 %"));
  // Losses past the threshold: said per target frame, the verdict's scale.
  c.tried[0].lost_per_image = 0.012;
  notice = calibration_notice(c);
  CHECK(notice.contains("lost 1.2 %"));
  const auto read = parse_calibration(format_calibration(c));
  REQUIRE(read);
  CHECK(read->tried[0].lost_per_image == 0.012);
  // RIFE alone, as the user chose: SPAN was not given up for speed.
  const ChainCandidate rife{.span = false, .rife = true, .height = 0};
  c.chosen = rife;
  c.tried = {{.chain = rife, .holds = true, .lost_percent = 0.0, .fps = 48.0, .target_fps = 48.0}};
  notice = calibration_notice(c);
  CHECK_FALSE(notice.contains("SPAN off"));
  CHECK(notice.contains("full quality kept"));
}

TEST_CASE("a trial's losses are counted per target frame whatever the presentation mode",
          "[machine_calibration]") {
  // The player presents on demand: 240 presentations in ten seconds at 60 Hz for SPAN alone at 24 fps.
  // One frame lost in 240 is under the 0.5 % allowed; counted on presentations × period (4 s), it was 1 %.
  BenchReading reading{.gpu = "RTX 4070 Ti", .driver = "581", .engine = "cuda"};
  reading.run = {.presents = 240, .dropped = 1, .lag_p95_us = 4000, .period_us = 16'667};
  reading.interval_mean_us = 41'667;
  reading.new_frames = 240;
  CHECK(trial_holds({.span = true, .rife = false, .height = 720}, reading, 24.0));
  reading.run.dropped = 2;  // 0.83 %: over
  CHECK_FALSE(trial_holds({.span = true, .rife = false, .height = 720}, reading, 24.0));
}

TEST_CASE("a skipped frame, seen as dropped and as a hole, counts once", "[machine_calibration]") {
  // Nine seconds measured of a 24 fps clip: 216 frames, one in 200 allowed.
  BenchReading reading{.gpu = "RTX 4070 Ti", .driver = "581", .engine = "cuda"};
  reading.run = {.presents = 216, .dropped = 1, .missing = 1, .lag_p95_us = 4000, .period_us = 16'667};
  reading.interval_mean_us = 41'667;
  reading.new_frames = 216;
  CHECK(trial_holds({.span = true, .rife = false, .height = 1080}, reading, 24.0));
  // What the notice and the table show of a trial is that share too.
  const TrialPlayer play = [&](const ChainCandidate&, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> { return reading; };
  const auto trials = run_calibration_trials(play, std::stop_token{}, {},
                                             {.height = 1080, .wish = {.span = true, .rife = false}});
  REQUIRE(trials);
  REQUIRE(trials->tried.size() == 1);
  CHECK(trials->tried[0].lost_per_image < 0.005);
  CHECK(trials->tried[0].lost_percent < 0.5);
  // Holes the GPU left without a frame to skip still count, each one.
  reading.run.missing = 2;
  CHECK_FALSE(trial_holds({.span = true, .rife = false, .height = 1080}, reading, 24.0));
}

TEST_CASE("a laptop unplugged during the last trial is seen", "[machine_calibration]") {
  int played = 0;
  int unplugged_at = 0;
  bool seen = false;
  const TrialPlayer play = watching_battery(
      [&](const ChainCandidate&, int, bool) -> std::expected<BenchReading, kirari::Refusal> {
        ++played;
        BenchReading reading{.gpu = "RTX 4060 Laptop", .engine = "cuda"};
        reading.run = {.presents = 240, .lag_p95_us = 4000, .period_us = 16'667};
        reading.interval_mean_us = 41'667;
        reading.new_frames = 240;
        return reading;
      },
      [&] { return played >= unplugged_at; }, seen);
  const SearchStart sharp{.height = 1080, .wish = {.span = true, .rife = false}};
  unplugged_at = 100;
  REQUIRE(run_calibration_trials(play, std::stop_token{}, {}, sharp));
  CHECK_FALSE(seen);
  REQUIRE(played == 1);  // the highest step holds: this search has one trial, the last too
  unplugged_at = 2;
  REQUIRE(run_calibration_trials(play, std::stop_token{}, {}, sharp));
  CHECK(played == 2);
  CHECK(seen);
}

TEST_CASE("a calibration with nothing to measure is refused before any trial", "[machine_calibration]") {
  const BenchPlan plan{.executable = "/x/kirari", .video = "/v/a.mkv", .work_dir = "/nonexistent/kirari"};
  const auto refused = calibrate_machine(plan, PlaySettings{}, 1080, Tier::Normal, std::stop_token{}, {},
                                         CalibrationWish{.span = false, .rife = false});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FieldOutOfRange);
  // Interpolation alone, on a display that shows none of its frames.
  BenchPlan cinema = plan;
  cinema.display_hz = 23.976;
  const auto unseen = calibrate_machine(cinema, PlaySettings{}, 1080, Tier::Normal, std::stop_token{}, {},
                                        CalibrationWish{.span = false, .rife = true});
  REQUIRE_FALSE(unseen);
  CHECK(unseen.error().key == kMotionUnseenKey);
}

TEST_CASE("the display decides whether smoother motion can be measured", "[machine_calibration]") {
  CHECK_FALSE(display_shows_motion(23.976, 24.0));
  CHECK_FALSE(display_shows_motion(24.0, 24.0));
  CHECK(display_shows_motion(48.0, 24.0));
  CHECK(display_shows_motion(59.94, 24.0));
  CHECK(display_shows_motion(0.0, 24.0));  // unknown
  MachineCalibration calibration;
  calibration.chosen = {.span = true, .rife = false, .height = 1080};
  calibration.models = finer_models(true);
  calibration.tried = {{.chain = calibration.chosen, .holds = true, .fps = 24.0, .target_fps = 24.0}};
  CHECK_FALSE(tried_stages(calibration).rife);
  // Wanted, and not shown by the display: the profile stays that of the wish, and nothing was given up.
  calibration.motion_unseen = true;
  const auto read = parse_calibration(format_calibration(calibration));
  REQUIRE(read);
  CHECK(read->motion_unseen);
  CHECK(tried_stages(*read).rife);
  CHECK(calibration_notice(*read).contains("full quality kept"));
}

TEST_CASE("a version 2 calibration.toml (without a noted engine) reads but is no longer followed",
          "[machine_calibration]") {
  constexpr std::string_view kTwo = R"(version = 2
gpu = "RTX 4070 Ti"
date = "2026-11-09"
display_height = 1440
span_model = "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
rife_model = "rife_v4.25.onnx"
on_battery = false

[chosen]
span = true
rife = true
height = 1080

[[trials]]
span = true
rife = true
height = 1080
holds = true
lost_percent = 0.0
fps = 26.0
low_fps = 22.0
target_fps = 48.0
)";
  const auto read = parse_calibration(kTwo);
  REQUIRE(read);
  CHECK(read->version == 2);
  CHECK(read->engine.empty());
  CHECK(read->models.rife == "rife_v4.25.onnx");
  CHECK(calibration_use(*read, {.gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true}) ==
        CalibrationUse::OldVersion);
}

TEST_CASE("an old Vulkan or TensorRT calibration is redone for FP16 chains", "[machine_calibration]") {
  constexpr std::string_view kFour = R"(version = 4
gpu = "RX 7900 XTX"
engine = "{}"
date = "2026-11-12"
display_height = 1440
on_battery = false

[chosen]
span = true
rife = true
height = 720

[[trials]]
span = true
rife = true
height = 720
holds = true
)";
  const auto parse = [&](std::string_view engine) {
    std::string text(kFour);
    text.replace(text.find("{}"), 2, engine);
    return parse_calibration(text);
  };
  const auto vulkan = parse("vulkan");
  REQUIRE(vulkan);
  CHECK(calibration_use(*vulkan, {.gpu = "RX 7900 XTX", .display_height = 1440, .on_cuda = false}) ==
        CalibrationUse::OldVersion);
  const auto on_cuda = parse("cuda");
  REQUIRE(on_cuda);
  CHECK(calibration_use(*on_cuda, {.gpu = "RX 7900 XTX", .display_height = 1440, .on_cuda = true}) ==
        CalibrationUse::OldVersion);
}

TEST_CASE("the new RIFE lane only expires the Vulkan calibration", "[machine_calibration]") {
  MachineCalibration measure{.gpu = "RTX 4070 Ti", .display_height = 1440, .version = 6, .engine = "vulkan"};
  CalibrationHost host{.gpu = measure.gpu, .display_height = measure.display_height, .on_cuda = false};
  CHECK(calibration_use(measure, host) == CalibrationUse::OldVersion);
  measure.version = 7;  // Vulkan RIFE still per image: to redo
  CHECK(calibration_use(measure, host) == CalibrationUse::OldVersion);
  measure.version = 8;  // before the native recipes under Vulkan, and SPAN measured without matrices
  CHECK(calibration_use(measure, host) == CalibrationUse::OldVersion);
  measure.version = kCalibrationVersion;
  CHECK(calibration_use(measure, host) == CalibrationUse::Followed);
  measure.engine = "cuda";
  measure.version = 6;
  host.on_cuda = true;
  // A version 6 CUDA calibration dates from TensorRT.
  CHECK(calibration_use(measure, host) == CalibrationUse::OldVersion);
  measure.version = kCudaCalibrationVersion;
  CHECK(calibration_use(measure, host) == CalibrationUse::Followed);
  CHECK(format_calibration(measure).find(std::format("version = {}", kCudaCalibrationVersion)) !=
        std::string::npos);
}

TEST_CASE("calibration: the trials folder is clean at launch, under the data (A25-11)",
          "[app][calibration]") {
  const std::filesystem::path data = kirari::test::scratch_root() / "kirari-data";
  const std::filesystem::path first = calibration_work_dir(data);
  CHECK(first.parent_path() == data);
  CHECK(first.is_absolute());
  CHECK(calibration_work_dir({}).empty());
  // Without a folder, or with a path relative to the current folder: refused before any trial.
  for (const std::filesystem::path& bad :
       {std::filesystem::path{}, std::filesystem::path{"kirari-calibration"}}) {
    const BenchPlan plan{.executable = "/x/kirari", .video = "/v/a.mkv", .work_dir = bad};
    const auto refused = calibrate_machine(plan, PlaySettings{}, 1080, Tier::Normal, std::stop_token{}, {});
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);
    CHECK_FALSE(std::filesystem::exists("kirari-calibration"));
  }
}

TEST_CASE("the end of the calibration states the kept chain and what was lowered (C25-02)",
          "[machine_calibration]") {
  const auto trial = [](ChainCandidate chain, bool holds, double lost, double fps, double target) {
    return CandidateTrial{.chain = chain,
                          .holds = holds,
                          .lost_percent = lost,
                          .fps = fps,
                          .low_fps = fps,
                          .target_fps = target};
  };
  const ChainCandidate full{.span = true, .rife = true, .height = 1080};
  const ChainCandidate spans{.span = true, .rife = false, .height = 1080};
  const ChainCandidate low{.span = true, .rife = false, .height = 720};
  MachineCalibration c;
  c.models = {.span = std::string(kQualitySpanModel), .rife = std::string(kQualityRifeModel)};
  // The heaviest chain holds: nothing lowered, but the measurement is stated.
  c.chosen = full;
  c.tried = {trial(full, true, 0.2, 47.5, 48.0)};
  const std::string whole = calibration_notice(c);
  CHECK(whole.contains("full quality kept"));
  CHECK(whole.contains("47.5 of 48"));
  // A lowered chain says by how much, and the frame loss of the setting just above that did not hold.
  c.chosen = low;
  c.tried = {trial(full, false, 12.5, 30.0, 48.0), trial(spans, false, 8.0, 20.0, 24.0),
             trial(low, true, 0.0, 24.0, 24.0)};
  const std::string lowered = calibration_notice(c);
  CHECK(lowered.contains("working resolution 720p instead of 1080p"));
  CHECK(lowered.contains("no interpolation"));
  CHECK(lowered.contains("24.0 of 24"));
  CHECK(lowered.contains("8.0 %"));  // the lightest of the heavier trials, not the heaviest
  CHECK_FALSE(lowered.contains("12.5 %"));
  // The level's lighter models kept, the Quality ones not holding: not "full quality".
  c.models = {};
  c.chosen = full;
  c.tried = {trial(full, true, 0.2, 47.5, 48.0),
             trial({.span = true, .rife = true, .height = 1080, .finer = true}, false, 0.0, 40.0, 48.0)};
  const std::string light = calibration_notice(c);
  CHECK_FALSE(light.contains("full quality"));
  CHECK(light.contains("lighter models (SPAN Performance, RIFE 4.22 lite)"));
  CHECK(light.contains("reached 40.0 of 48"));  // the Quality trial lost nothing: short of its target
  c.models = {.span = std::string(kQualitySpanModel), .rife = std::string(kQualityRifeModel)};
  // Nothing held: the lightest is kept, and that is stated.
  c.tried = {trial(full, false, 12.5, 30.0, 48.0)};
  CHECK(calibration_notice(c).contains("no setting held the target"));
}

// E12-01: ArtCNN played in place of SPAN is a lighter upscaler, said as such, and the level's lighter models
// of a chain with one stage too.
TEST_CASE("the end of the calibration names ArtCNN on a card without matrix units", "[machine_calibration]") {
  const ChainCandidate full{.span = true, .rife = true, .height = 1080};
  MachineCalibration c;
  c.models = calibration_models(Tier::Quality, false);
  c.chosen = full;
  c.tried = {CandidateTrial{
      .chain = full, .holds = true, .lost_percent = 0.1, .fps = 48.0, .low_fps = 48.0, .target_fps = 48.0}};
  std::string notice = calibration_notice(c);
  CHECK_FALSE(notice.contains("full quality"));
  CHECK(notice.contains("ArtCNN"));
  // The finer models held too: still ArtCNN.
  c.chosen.finer = true;
  c.tried[0].chain.finer = true;
  c.models = finer_models(false);
  notice = calibration_notice(c);
  CHECK(notice.contains("ArtCNN"));
  // SPAN alone with the level's Performance model.
  const ChainCandidate spans{.span = true, .rife = false, .height = 1080};
  c.models = calibration_models(Tier::Normal, true);
  c.chosen = spans;
  c.tried = {CandidateTrial{
      .chain = spans, .holds = true, .lost_percent = 0.0, .fps = 24.0, .low_fps = 24.0, .target_fps = 24.0}};
  notice = calibration_notice(c);
  CHECK(notice.contains("lighter SPAN model (Performance)"));
  CHECK_FALSE(notice.contains("ArtCNN"));
}

// E12-10: a display height out of range is refused, not narrowed to an arbitrary int.
TEST_CASE("calibration.toml refuses a display height out of range", "[machine_calibration]") {
  MachineCalibration c{.chosen = {.span = true, .rife = true, .height = 720},
                       .tried = {{.chain = {.span = true, .rife = true, .height = 720},
                                  .holds = true,
                                  .lost_percent = 0.0,
                                  .fps = 48.0,
                                  .target_fps = 48.0}},
                       .gpu = "RTX 4070 Ti",
                       .date = "2026-11-01",
                       .display_height = 1080,
                       .engine = "vulkan"};
  REQUIRE(parse_calibration(format_calibration(c)));
  std::string text = format_calibration(c);
  const std::size_t at = text.find("display_height = 1080");
  REQUIRE(at != std::string::npos);
  text.replace(at, std::string_view("display_height = 1080").size(), "display_height = 10000000000");
  const auto read = parse_calibration(text);
  REQUIRE_FALSE(read);
  CHECK(read.error().code == kirari::RefusalCode::ProfileUnreadable);
}
