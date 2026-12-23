// The assistant's fitting and result screens drawn in a real ImGui frame: the text they show, read back
// through ImGui's own text log.
#include "app/play/ui/wizard_screens.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "../../support/scratch_dir.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/wizard.h"
#include "chain/plan/auto_config.h"
#include "core/clock.h"

namespace kirari::app::play {
namespace {

std::string& logged() {
  static std::string text;
  return text;
}

// The text a screen of the assistant draws.
template <typename Draw>
std::string text_of(const Draw& draw) {
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.DisplaySize = ImVec2(900.0F, 900.0F);
  io.DeltaTime = 1.0F / 60.0F;
  unsigned char* pixels = nullptr;
  int width = 0;
  int height = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
  logged().clear();
  ImGui::GetPlatformIO().Platform_SetClipboardTextFn = [](ImGuiContext*, const char* text) {
    logged() = text;
  };
  ImGui::NewFrame();
  ImGui::SetNextWindowSize(ImVec2(860.0F, 860.0F));
  ImGui::Begin("assistant");
  ImGui::LogToClipboard();
  draw();
  ImGui::LogFinish();
  ImGui::End();
  ImGui::Render();
  ImGui::DestroyContext();
  return logged();
}

// An RX 7900 XTX measured without stabilization, the default under Vulkan.
const MachineCalibration kMeasured{
    .chosen = {.span = true, .rife = true, .height = 720},
    .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
    .gpu = "RX 7900 XTX",
    .display_height = 1440,
    .version = kCalibrationVersion,
    .engine = "vulkan",
    .steady = false};
const CalibrationHost kHost{.gpu = "RX 7900 XTX", .display_height = 1440};

// The assistant on the fitting screen, with these choices and the profile already on this display.
FirstRunView at_bench(const std::optional<MachineCalibration>& measured, const PlaySettings& wanted) {
  FirstRunView view;
  view.battery_read_us = host_now_us();  // the test machine's battery is not asked
  view.tier_line = "Estimated level: Normal";
  view.wizard = begin_wizard({}, 0);
  resume_choices(view.wizard, wanted);
  view.wizard.at = static_cast<std::size_t>(WizardStep::Bench) - 1;
  view.profile_followed = profile_followed(measured, kHost, wanted);
  view.profile_kept = profile_kept(measured, kHost, wanted);
  return view;
}

std::string bench_text(FirstRunView view) {
  return text_of([&view] { draw_bench(view, view.wizard); });
}
// The result reached by the way that measures nothing.
std::string result_text(FirstRunView view) {
  take_estimate(view.wizard);
  return text_of([&view] { draw_result(view, view.wizard); });
}

}  // namespace

TEST_CASE("the assistant announces the profile Auto follows, measured with another stabilization",
          "[app][wizard]") {
  PlaySettings wanted;
  wanted.temporal_fix = TemporalFix::Normal;  // "Steadier picture" ticked since the measure
  // Playback follows this profile: covers leaves the stabilization out on purpose.
  const auto followed = followed_chain(kMeasured, kHost);
  REQUIRE(followed);
  REQUIRE(covers(*followed, wanted));
  const FirstRunView view = at_bench(kMeasured, wanted);
  const std::string bench = bench_text(view);
  CHECK(bench.contains("Keep the calibrated profile"));
  CHECK(bench.contains("different stabilization setting"));
  CHECK_FALSE(bench.contains("Use the estimated settings"));
  // Measuring again stays the recommended way.
  CHECK(bench.contains("Recommended. Kirari plays a short test clip"));
  CHECK_FALSE(bench.contains("Recommended. No measure"));
  const std::string result = result_text(view);
  CHECK(result.contains("Auto, calibrated"));
  CHECK(result.contains("different stabilization setting"));
  CHECK_FALSE(result.contains("Not calibrated"));
  CHECK_FALSE(result.contains("Estimated level"));
}

TEST_CASE("the assistant recommends keeping a profile measured for these choices", "[app][wizard]") {
  const PlaySettings wanted;
  REQUIRE(wanted.temporal_fix == TemporalFix::Off);
  const FirstRunView view = at_bench(kMeasured, wanted);
  const std::string bench = bench_text(view);
  CHECK(bench.contains("Keep the calibrated profile"));
  CHECK(bench.contains("Recommended. No measure"));
  CHECK_FALSE(bench.contains("different stabilization setting"));
  const std::string result = result_text(view);
  CHECK(result.contains("Auto, calibrated"));
  CHECK_FALSE(result.contains("different stabilization setting"));
}

TEST_CASE("the assistant announces the estimate when no profile is followed", "[app][wizard]") {
  // Never measured, or measured for fewer stages than ticked: Auto plays the estimate (covers).
  MachineCalibration sharp_only = kMeasured;
  sharp_only.chosen.rife = false;
  sharp_only.tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true}};
  const PlaySettings wanted;
  for (const std::optional<MachineCalibration>& measured :
       {std::optional<MachineCalibration>(), std::optional(sharp_only)}) {
    const FirstRunView view = at_bench(measured, wanted);
    CHECK(bench_text(view).contains("Use the estimated settings"));
    CHECK(result_text(view).contains("Not calibrated"));
  }
}

TEST_CASE("the assistant's last screen says where to run it again, in the menu", "[app][wizard]") {
  const std::string result = result_text(at_bench(std::nullopt, PlaySettings{}));
  CHECK(result.contains("Run the wizard again, in General > Application"));
  CHECK_FALSE(result.contains("kirari --"));  // no command line: most people open Kirari with a double click
}

TEST_CASE("the calibration screen promises the profile back only when it is saved", "[app][calibration]") {
  const auto shown = [](bool failed, bool not_saved) {
    CalibrationView view{.stage = CalibrationStage::Done, .failed = failed, .not_saved = not_saved};
    return text_of([&view] { draw_calibration(view, 1.0F); });
  };
  CHECK(shown(false, false).contains("brings this profile back"));
  CHECK_FALSE(shown(false, true).contains("brings this profile back"));
  CHECK_FALSE(shown(true, false).contains("brings this profile back"));
}

TEST_CASE("a finished measure leaves the two other ways on the fitting screen", "[app][wizard]") {
  FirstRunView view = at_bench(std::nullopt, PlaySettings{});
  const std::string bench = text_of([&view] { draw_measured(view, view.wizard); });
  CHECK(bench.contains("Measure again"));
  CHECK(bench.contains("Use the estimated settings"));
  CHECK(bench.contains("I'll set it myself"));
  CHECK_FALSE(bench.contains("Calibrate this PC"));  // "Measure again" already is
  // Run again on a display already measured: Auto keeps the profile of before, not the estimate.
  FirstRunView followed = at_bench(kMeasured, PlaySettings{});
  const std::string kept = text_of([&followed] { draw_measured(followed, followed.wizard); });
  CHECK(kept.contains("Keep the previous profile"));
  CHECK_FALSE(kept.contains("Use the estimated settings"));
}

#ifndef _WIN32
// A trial player that holds the card until it is stopped.
TEST_CASE("the fitting screen left during a measure waits for its end on the way back", "[app][wizard]") {
  const kirari::test::ScratchDir scratch("left-bench");
  const std::filesystem::path& dir = scratch.path();
  const std::filesystem::path player = dir / "player.sh";
  std::ofstream(player) << "#!/bin/sh\nexec sleep 60\n";
  std::filesystem::permissions(player, std::filesystem::perms::owner_all);
  std::ofstream(dir / "clip.mkv") << "clip";
  FirstRunView view = at_bench(std::nullopt, {});
  view.bench = std::make_shared<CalibrationRun>(BenchPlan{.executable = player,
                                                          .video = dir / "clip.mkv",
                                                          .work_dir = dir / "work",
                                                          .data = dir,
                                                          .write_profile = false,
                                                          .display_height = 1080,
                                                          .display_hz = 60.0},
                                                1080, Tier::Normal);
  view.bench->start({}, {});
  REQUIRE_FALSE(view.bench->finished());

  leave_bench(view);
  back_on_bench(view, true);
  // Until its trial player has ended, nothing starts another one beside it.
  if (view.bench && !view.bench->finished()) CHECK(view.bench_stopping);
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (view.bench && !view.bench->finished() && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  REQUIRE(view.bench);  // kept to be waited for
  REQUIRE(view.bench->finished());
  back_on_bench(view, false);
  CHECK_FALSE(view.bench);
  CHECK(bench_text(view).contains("Calibrate this PC"));
}
#endif

}  // namespace kirari::app::play
