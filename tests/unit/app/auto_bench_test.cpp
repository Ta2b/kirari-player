#include "app/play/bench/auto_bench.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/player/options.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

// lost: the missed frames, half of them skipped at presentation (a skipped frame leaves a hole too).
BenchRun run(Tier level, std::int64_t lost = 0, std::int64_t presents = 2000, std::int64_t lag_us = 3000) {
  return BenchRun{.level = level,
                  .presents = presents,
                  .dropped = lost / 2,
                  .missing = lost,
                  .lag_p95_us = lag_us,
                  .period_us = 6060};
}

}  // namespace

TEST_CASE("a trial holds when few frames are lost and the delay is short", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  CHECK(holds(run(Tier::Quality)));
  CHECK(holds(run(Tier::Quality, 40)));        // 2 %
  CHECK_FALSE(holds(run(Tier::Quality, 41)));  // just above
  CHECK_FALSE(holds(run(Tier::Quality, 0, 2000, 6060 * 2 + 1)));
  CHECK(holds(run(Tier::Quality, 0, 2000, 6060 * 2)));
}

TEST_CASE("a trial that is too short does not hold", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  CHECK_FALSE(holds(run(Tier::Fast, 0, 50)));
}

TEST_CASE("the search goes up while it holds, then stops", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  std::vector<BenchRun> runs;
  CHECK(next_level(runs, Tier::Normal) == Tier::Normal);
  runs.push_back(run(Tier::Normal));
  CHECK(next_level(runs, Tier::Normal) == Tier::Quality);
  runs.push_back(run(Tier::Quality));
  CHECK(next_level(runs, Tier::Normal) == Tier::Ultra);
  runs.push_back(run(Tier::Ultra, 500));
  CHECK_FALSE(next_level(runs, Tier::Normal));  // Ultra does not hold, Fast holds: done
  CHECK(best_level(runs) == Tier::Quality);
}

TEST_CASE("the search goes down when the estimated level does not hold", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  std::vector<BenchRun> runs{run(Tier::Quality, 500)};
  CHECK(next_level(runs, Tier::Quality) == Tier::Normal);
  runs.push_back(run(Tier::Normal, 500));
  CHECK(next_level(runs, Tier::Quality) == Tier::Fast);
  runs.push_back(run(Tier::Fast));
  CHECK_FALSE(next_level(runs, Tier::Quality));
  CHECK(best_level(runs) == Tier::Fast);
}

TEST_CASE("nothing holds: Economy, and the search stops at the bottom", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const std::vector<BenchRun> runs{run(Tier::Fast, 500)};
  CHECK(next_level(runs, Tier::Fast) == Tier::Economy);
  std::vector<BenchRun> all = runs;
  all.push_back(run(Tier::Economy, 500));
  CHECK_FALSE(next_level(all, Tier::Fast));
  CHECK(best_level(all) == Tier::Economy);
}

TEST_CASE("the search stops at the top", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  CHECK_FALSE(next_level({run(Tier::Ultra)}, Tier::Ultra));
  CHECK(best_level({run(Tier::Ultra)}) == Tier::Ultra);
}

TEST_CASE("bench.toml: round trip, refusals, missing file", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const BenchResult result{.gpu = "NVIDIA GeForce RTX 4070 Ti", .level = Tier::Ultra, .date = "2026-10-28"};
  const auto read = parse_bench(format_bench(result));
  REQUIRE(read);
  CHECK(read->gpu == result.gpu);
  CHECK(read->level == Tier::Ultra);
  CHECK(read->date == "2026-10-28");
  CHECK_FALSE(parse_bench("version = 3\nlevel = 9\ngpu = \"x\""));
  // A bench.toml from an older version (other chains) no longer decides.
  CHECK_FALSE(parse_bench("version = 1\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("level = 3\ngpu = \"x\""));
  CHECK(parse_bench("version = 10\nlevel = 3\ngpu = \"x\""));
  // Weights kept in registers under Vulkan: a version 9 measurement underestimates the card.
  CHECK_FALSE(parse_bench("version = 9\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 9\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  // A skipped frame counted twice: a version 8 Vulkan and a version 6 CUDA measurement judged too harshly.
  CHECK_FALSE(parse_bench("version = 8\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 8\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  CHECK_FALSE(parse_bench("version = 6\nlevel = 3\ngpu = \"x\"\nengine = \"cuda\""));
  // The native recipes under Vulkan, ArtCNN without matrices: a version 7 Vulkan measurement no longer
  // decides.
  CHECK_FALSE(parse_bench("version = 7\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 7\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  // Vulkan RIFE switched to motion: a version 6 Vulkan measurement no longer decides.
  CHECK_FALSE(parse_bench("version = 6\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 6\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  CHECK_FALSE(parse_bench("version = 5\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 5\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  // A version 5 CUDA measurement dates from TensorRT.
  CHECK_FALSE(parse_bench("version = 5\nlevel = 3\ngpu = \"x\"\nengine = \"cuda\""));
  CHECK(parse_bench("version = 7\nlevel = 3\ngpu = \"x\"\nengine = \"cuda\""));
  // Measured under TensorRT, from before the native CUDA module: to redo.
  CHECK_FALSE(parse_bench("version = 5\nlevel = 3\ngpu = \"x\"\nengine = \"tensorrt\""));
  auto trt = result;
  trt.engine = "cuda";
  CHECK(format_bench(trt).find("version = 7") != std::string::npos);
  auto vulkan = result;
  vulkan.engine = "vulkan";
  CHECK(format_bench(vulkan).find("version = 10") != std::string::npos);
  // The stable FP16 chains are no longer those of the old benches, on any engine.
  CHECK_FALSE(parse_bench("version = 4\nlevel = 3\ngpu = \"x\""));
  CHECK_FALSE(parse_bench("version = 3\nlevel = 3\ngpu = \"x\"\nengine = \"vulkan\""));
  CHECK_FALSE(parse_bench("version = 3\nlevel = 3\ngpu = \"x\"\nengine = \"tensorrt\""));
  CHECK_FALSE(parse_bench("level = 1"));
  CHECK_FALSE(parse_bench("gpu = ["));
  CHECK_FALSE(load_bench(kirari::test::scratch_root() / "kirari-no-such-bench.toml"));

  const auto file = kirari::test::scratch_root() / "kirari-bench-test.toml";
  REQUIRE(save_bench(file, result));
  const auto loaded = load_bench(file);
  REQUIRE(loaded);
  CHECK(loaded->level == Tier::Ultra);
  std::filesystem::remove(file);
}

TEST_CASE("the measurement replaces the estimate for the same card only", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = GpuVendor::Nvidia, .tensor_cores = true};
  CHECK(effective_tier(gpu, std::nullopt, true) == Tier::Quality);  // the estimate
  CHECK(effective_tier(gpu, BenchResult{.gpu = gpu.name, .level = Tier::Ultra}, false) == Tier::Ultra);
  // Another card (hardware change): the measurement no longer holds.
  CHECK(effective_tier(gpu, BenchResult{.gpu = "NVIDIA GeForce GTX 1060", .level = Tier::Economy}, true) ==
        Tier::Quality);
}

TEST_CASE("an NVIDIA card estimated for CUDA plays one tier lower under Vulkan", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = GpuVendor::Nvidia, .tensor_cores = true};
  CHECK(effective_tier(gpu, std::nullopt, true) == Tier::Quality);
  CHECK(effective_tier(gpu, std::nullopt, false) == Tier::Normal);
  const GpuFacts gtx{.name = "NVIDIA GeForce GTX 1060 6GB", .vendor = GpuVendor::Nvidia};
  CHECK(effective_tier(gtx, std::nullopt, false) == Tier::Economy);  // nothing below
  // AMD's rows are not CUDA ones: unchanged until their Vulkan throughput is measured.
  const GpuFacts amd{.name = "AMD Radeon RX 7900 XTX", .vendor = GpuVendor::Amd, .wmma = true};
  CHECK(effective_tier(amd, std::nullopt, false) == Tier::Quality);
}

TEST_CASE("the measurement holds across driver updates, like the calibration", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti",
                     .driver = "2400",
                     .vendor = GpuVendor::Nvidia,
                     .tensor_cores = true};
  CHECK(effective_tier(gpu, BenchResult{.gpu = gpu.name, .driver = "2400", .level = Tier::Ultra}, false) ==
        Tier::Ultra);
  // An unreadable driver, a minor update (580.82 then 580.95) or a new branch (590.10): still this card's
  // measurement.
  CHECK(effective_tier(gpu, BenchResult{.gpu = gpu.name, .driver = "v2300", .level = Tier::Ultra}, false) ==
        Tier::Ultra);
  GpuFacts updated = gpu;
  updated.driver = std::to_string((580U << 22U) | (95U << 14U));
  const std::string before = std::to_string((580U << 22U) | (82U << 14U));
  CHECK(effective_tier(updated, BenchResult{.gpu = gpu.name, .driver = before, .level = Tier::Ultra},
                       false) == Tier::Ultra);
  updated.driver = std::to_string((590U << 22U) | (10U << 14U));
  CHECK(effective_tier(updated, BenchResult{.gpu = gpu.name, .driver = before, .level = Tier::Ultra},
                       false) == Tier::Ultra);
  CHECK(driver_major(updated.driver) == 590U);
  CHECK_FALSE(driver_major("v2300"));
  const auto read = parse_bench(format_bench(BenchResult{.gpu = "g", .driver = "2400", .level = Tier::Fast}));
  REQUIRE(read);
  CHECK(read->driver == "2400");
}

TEST_CASE("reading a trial: round trip and refusals", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const BenchReading reading{
      .gpu = "g", .driver = "7", .run = run(Tier::Quality, 10), .span_variant = "FP16 natif"};
  const auto read = parse_reading(format_reading(reading));
  REQUIRE(read);
  CHECK(read->gpu == "g");
  CHECK(read->driver == "7");
  CHECK(read->run.level == Tier::Quality);
  CHECK(read->run.presents == 2000);
  CHECK(read->run.dropped == 5);
  CHECK(read->run.missing == 10);
  CHECK(read->run.lag_p95_us == 3000);
  CHECK(read->run.period_us == 6060);
  CHECK(read->span_variant == "FP16 natif");
  CHECK_FALSE(parse_reading("level = 12"));
  CHECK_FALSE(parse_reading("gpu = ["));
}

TEST_CASE("reading a trial: the GPU profile makes the round trip in TOML", "[auto_bench][profile]") {
  BenchReading reading{.gpu = "g", .driver = "7", .run = run(Tier::Quality, 10)};
  reading.gpu_stages = {
      kirari::gpu::GpuStageSummary{
          .name = "role upscale", .count = 1200, .total_ms = 5400.5, .median_ms = 4.5, .p95_ms = 5.25},
      kirari::gpu::GpuStageSummary{
          .name = "role TemporalFix", .count = 1199, .total_ms = 7000.0, .median_ms = 5.75, .p95_ms = 6.5}};
  const auto read = parse_reading(format_reading(reading));
  REQUIRE(read);
  CHECK(read->gpu_stages == reading.gpu_stages);
  CHECK(parse_reading(format_reading(BenchReading{.run = run(Tier::Quality, 10)}))->gpu_stages.empty());
}

TEST_CASE("the command line of a trial: sound off, throwaway folder, level", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const BenchPlan plan{.executable = "/x/kirari", .video = "/v/a.mkv", .work_dir = "/tmp/w", .seconds = 9};
  const auto args = bench_child_args(plan, Tier::Fast, "/tmp/w/d", "/tmp/w/o.toml");
  const auto has = [&](std::string_view arg) { return std::ranges::find(args, arg) != args.end(); };
  CHECK(args.front() == "play");
  CHECK(has("--mute"));
  CHECK(has("--seconds=9"));
  CHECK(has("--no-resume"));
  CHECK((has("--hidden") || has("--window=320x180")));  // hidden, or small and visible under GNOME / Wayland
  CHECK_FALSE(has("--fullscreen"));
  const BenchPlan visible{.executable = "/x/kirari", .video = "/v/a.mkv", .silent = false};
  const auto shown = bench_child_args(visible, Tier::Fast, "/d", "/o");
  CHECK(std::ranges::find(shown, "--fullscreen") != shown.end());
  CHECK(std::ranges::find(shown, "--hidden") == shown.end());
  CHECK(has("--bench-level=1"));
  CHECK(has("--data-dir=/tmp/w/d"));
  CHECK(has("--bench-out=/tmp/w/o.toml"));
  const auto automatic = bench_child_args(plan, std::nullopt, "/d", "/o");
  CHECK(std::ranges::find(automatic, "--bench-level=auto") != automatic.end());
  // What the child receives can be read.
  std::vector<std::string_view> views(args.begin() + 1, args.end());
  const auto parsed = parse_play_options(views);
  REQUIRE(parsed);
  CHECK(parsed->mute);
  CHECK(parsed->bench_level == 1);
  CHECK(parsed->data_dir == std::filesystem::path("/tmp/w/d"));
  CHECK(parsed->bench_out == std::filesystem::path("/tmp/w/o.toml"));
}

TEST_CASE("a hidden trial plays in the calibrated screen's HDR", "[auto_bench]") {
  BenchPlan plan{.executable = "/x/kirari", .video = "/v/a.mkv", .display_peak = 800.0};
  const auto on_hdr = bench_child_args(plan, Tier::Fast, "/d", "/o");
  CHECK(std::ranges::contains(on_hdr, "--display-peak=800"));
  CHECK_FALSE(std::ranges::contains(on_hdr, "--sdr"));
  plan.display_hdr = false;
  const auto on_sdr = bench_child_args(plan, Tier::Fast, "/d", "/o");
  CHECK(std::ranges::contains(on_sdr, "--sdr"));
  CHECK(
      std::ranges::none_of(on_sdr, [](const std::string& arg) { return arg.starts_with("--display-peak"); }));
  // Its peak unknown, the hidden window's screen decides.
  plan = {.executable = "/x/kirari", .video = "/v/a.mkv"};
  const auto unknown = bench_child_args(plan, Tier::Fast, "/d", "/o");
  CHECK_FALSE(std::ranges::contains(unknown, "--sdr"));
  CHECK(std::ranges::none_of(unknown, [](const std::string& arg) { return arg.starts_with("--display-"); }));
}

TEST_CASE("kirari bench: options and refusals", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const std::vector<std::string_view> good{"a.mkv", "--seconds=20", "--report=r.txt", "--windowed"};
  const auto options = parse_bench_options(good);
  REQUIRE(options);
  CHECK(options->seconds == 20);
  CHECK(options->report == std::filesystem::path("r.txt"));
  CHECK_FALSE(options->fullscreen);
  CHECK(parse_bench_options(std::vector<std::string_view>{}));  // without a file: the player's test sequence
  CHECK_FALSE(parse_bench_options(std::vector<std::string_view>{"a.mkv", "--seconds=2"}));
  CHECK_FALSE(parse_bench_options(std::vector<std::string_view>{"a.mkv", "--nope"}));
  CHECK_FALSE(parse_bench_options(std::vector<std::string_view>{"a.mkv", "b.mkv"}));
  const std::vector<std::string_view> bad_level{"--bench-level=9", "a.mkv"};
  CHECK_FALSE(parse_play_options(bad_level));
}

TEST_CASE("the report names each trial and the kept level", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  BenchOutcome outcome;
  outcome.estimated = Tier::Quality;
  outcome.runs = {run(Tier::Quality), run(Tier::Ultra, 600)};
  outcome.result = BenchResult{.gpu = "g", .driver = "", .level = Tier::Quality};
  const std::string report = format_bench_report(outcome);
  CHECK(report.contains("tient"));
  CHECK(report.contains("ne tient pas"));
  CHECK(report.contains("Niveau gardé : Qualité"));
}

TEST_CASE("kirari compare: options, command line of a variant, report", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const std::vector<std::string_view> args{"a.mkv",    "--a=--rife=3  --work-height=540", "--b",
                                           "--rife=4", "--b-settings=poses.toml",         "--seconds=8"};
  const auto options = parse_compare_options(args);
  REQUIRE(options);
  CHECK(options->a == std::vector<std::string>{"--rife=3", "--work-height=540"});
  CHECK(options->b == std::vector<std::string>{"--rife=4"});
  CHECK(options->b_settings == std::filesystem::path("poses.toml"));
  CHECK(options->seconds == 8);
  CHECK_FALSE(parse_compare_options(std::vector<std::string_view>{}));

  // A path with a space, whichever quotes the shell left; an apostrophe inside a path is a letter.
  const std::vector<std::string_view> quoted{"clip.mkv", "--a=--model='/my models/x.onnx'  --rife=3",
                                             R"(--b="--model=C:\my models\y.onnx" --model=/l'anime/z.onnx)"};
  const auto spaced = parse_compare_options(quoted);
  REQUIRE(spaced);
  CHECK(spaced->a == std::vector<std::string>{"--model=/my models/x.onnx", "--rife=3"});
  CHECK(spaced->b == std::vector<std::string>{R"(--model=C:\my models\y.onnx)", "--model=/l'anime/z.onnx"});
  CHECK_FALSE(parse_compare_options(std::vector<std::string_view>{"clip.mkv", "--a=--model='/my models"}));

  const BenchPlan plan{.executable = "/x/kirari", .video = "/v/a.mkv", .seconds = 8};
  const auto child = variant_child_args(plan, Variant{.name = "A", .args = options->a}, "/d", "/o");
  CHECK(std::ranges::find(child, "--rife=3") != child.end());
  CHECK(std::ranges::find(child, "--mute") != child.end());
  CHECK(std::ranges::find(child, "--bench-level=1") == child.end());

  CompareOutcome outcome{.a = Variant{.name = "A"}, .b = Variant{.name = "B"}};
  outcome.reading_a = BenchReading{.gpu = "g", .run = run(Tier::Normal), .interval_p95_us = 20000};
  outcome.reading_b = BenchReading{.gpu = "g", .run = run(Tier::Normal, 600), .interval_p95_us = 30000};
  CHECK(format_compare_report(outcome).contains("Seule « A » tient"));
  outcome.reading_b.run = run(Tier::Normal);
  CHECK(format_compare_report(outcome).contains("« A » est plus légère de 10,0 ms"));
}

TEST_CASE("exploration raises the working height step by step, never above the source",
          "[auto_bench][exploration]") {
  kirari::app::play::FrenchUi french;
  CHECK(next_work_height(540, 1080) == 720);
  CHECK(next_work_height(720, 1080) == 900);
  CHECK(next_work_height(900, 1080) == 1080);
  CHECK_FALSE(next_work_height(1080, 1080).has_value());
  CHECK_FALSE(next_work_height(720, 720).has_value());  // a 720p source does not go up
  CHECK(next_work_height(540, 0) == 720);               // unknown source: the steps
  CHECK(next_work_height(100, 1080) == 480);
}

TEST_CASE("exploration offers RIFE 4.25 above the light model, nothing else", "[auto_bench][exploration]") {
  kirari::app::play::FrenchUi french;
  CHECK(next_rife_model("rife_v4.22_lite.onnx") == "rife_v4.25.onnx");
  CHECK_FALSE(next_rife_model("rife_v4.25.onnx").has_value());
  CHECK_FALSE(next_rife_model("").has_value());
}

TEST_CASE("bench.toml keeps the exploration and reads old files", "[auto_bench][exploration]") {
  kirari::app::play::FrenchUi french;
  BenchResult result{.gpu = "NVIDIA GeForce RTX 4070 Ti",
                     .driver = "615.78",
                     .level = Tier::Quality,
                     .date = "2026-10-29",
                     .work_height = 900,
                     .rife_model = "rife_v4.25.onnx"};
  const auto back = parse_bench(format_bench(result));
  REQUIRE(back);
  CHECK(back->work_height == 900);
  CHECK(back->rife_model == "rife_v4.25.onnx");
  // A bench.toml without exploration: nothing explored.
  const auto bare =
      parse_bench("version = 10\ngpu = \"x\"\ndriver = \"y\"\nlevel = 2\ndate = \"2026-10-28\"\n");
  REQUIRE(bare);
  CHECK(bare->work_height == 0);
  CHECK(bare->rife_model.empty());
  // One from an earlier version (other chains) reads without crashing, but no longer decides.
  CHECK_FALSE(parse_bench("version = 1\ngpu = \"x\"\ndriver = \"y\"\nlevel = 2\n").has_value());
  CHECK_FALSE(parse_bench("version = 10\ngpu = \"x\"\nlevel = 2\nwork_height = 99999\n").has_value());
}

TEST_CASE("reading a trial keeps the played height and model", "[auto_bench][exploration]") {
  kirari::app::play::FrenchUi french;
  BenchReading reading{.gpu = "g",
                       .driver = "d",
                       .run = run(Tier::Normal),
                       .work_height = 720,
                       .rife_model = "rife_v4.22_lite.onnx"};
  const auto back = parse_reading(format_reading(reading));
  REQUIRE(back);
  CHECK(back->work_height == 720);
  CHECK(back->rife_model == "rife_v4.22_lite.onnx");
}

TEST_CASE("the bench judges a level as the calibration judges its trials (C07-06)", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  // Ten seconds on a 60 Hz screen, RIFE ×2 at 48 fps: holds.
  BenchReading reading{
      .gpu = "x",
      .run = {.level = Tier::Normal, .presents = 600, .lag_p95_us = 3000, .period_us = 16'667},
      .interval_mean_us = 20'833,
      .new_frames = 480};
  CHECK(holds(judged_run(reading)));
  // Auto cut RIFE without losing a frame: 24 fps instead of 48, the tier does not hold.
  BenchReading cut = reading;
  cut.interval_mean_us = 41'667;
  cut.new_frames = 240;
  CHECK(holds(cut.run));  // the old rule said it held
  CHECK_FALSE(holds(judged_run(cut)));
  // 2% losses per presentation (one stutter every 2 s): held under the old rule, not under the target-frames
  // rule.
  BenchReading lossy = reading;
  lossy.run.dropped = 12;
  CHECK(holds(lossy.run));
  CHECK_FALSE(holds(judged_run(lossy)));
  // Economy does not play RIFE: 24 fps is enough there.
  BenchReading economy = cut;
  economy.run.level = Tier::Economy;
  CHECK(holds(judged_run(economy)));
}

TEST_CASE("a run is judged on the stages it played", "[auto_bench]") {
  // A 30 Hz display shows no frame in between: SPAN alone, at the source's 24 fps, without a loss.
  BenchReading reading{
      .gpu = "x",
      .run = {.level = Tier::Normal, .presents = 240, .lag_p95_us = 3000, .period_us = 33'333},
      .interval_mean_us = 41'667,
      .work_height = 720,
      .rife_model = "rife_v4.22_lite.onnx",  // the model of the settings, even at --rife=0
      .new_frames = 240};
  reading.played = PlayedStages{.span = true, .rife = false};
  CHECK(holds(judged_run(reading)));
  const CompareOutcome outcome{
      .a = {.name = "one"}, .b = {.name = "two"}, .reading_a = reading, .reading_b = reading};
  CHECK_FALSE(format_compare_report(outcome).contains(i18n::tr("does not hold")));
  // Interpolation that ran at the source's rate does not hold.
  reading.played->rife = true;
  CHECK_FALSE(holds(judged_run(reading)));
}

TEST_CASE("bench.toml notes the engine and only applies to it (C07-06)", "[auto_bench]") {
  kirari::app::play::FrenchUi french;
  const GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070 Ti", .vendor = GpuVendor::Nvidia, .tensor_cores = true};
  const BenchResult on_cuda{.gpu = gpu.name, .level = Tier::Ultra, .engine = "cuda"};
  const auto back = parse_bench(format_bench(on_cuda));
  REQUIRE(back);
  CHECK(back->engine == "cuda");
  CHECK(effective_tier(gpu, *back, true) == Tier::Ultra);
  // CUDA refused, Vulkan plays: the estimate for Vulkan takes over again.
  CHECK(effective_tier(gpu, *back, false) == Tier::Normal);
  CHECK_FALSE(measured_here(*back, gpu, false));
  const BenchResult vulkan{.gpu = gpu.name, .level = Tier::Normal, .engine = "vulkan"};
  CHECK(effective_tier(gpu, vulkan, false) == Tier::Normal);
  CHECK(effective_tier(gpu, vulkan, true) == Tier::Quality);
  // A version 2 measurement (loose verdict, engine not recorded) no longer decides.
  CHECK_FALSE(parse_bench("version = 2\nlevel = 3\ngpu = \"x\""));
}

// F12-13: a negative count read from a damaged file made a lossy run hold.
TEST_CASE("reading a trial: counts are never negative", "[auto_bench]") {
  const auto read =
      parse_reading("level = 2\npresents = 600\ndropped = -50\nmissing = -10\nlag_p95_us = -1\n");
  REQUIRE(read);
  CHECK(read->run.dropped == 0);
  CHECK(read->run.missing == 0);
  CHECK(read->run.lag_p95_us == 0);
  CHECK(read->run.presents == 600);
}

// F12-01: what the run really played makes the round trip; an older reading says nothing.
TEST_CASE("reading a trial: the played stages make the round trip", "[auto_bench]") {
  BenchReading reading{.gpu = "g", .run = run(Tier::Quality)};
  CHECK_FALSE(parse_reading(format_reading(reading))->played);
  reading.played = PlayedStages{
      .span = false, .rife = true, .temporal_fix_refused = true, .rife_model = "rife_v4.22_lite.onnx"};
  const auto read = parse_reading(format_reading(reading));
  REQUIRE(read);
  REQUIRE(read->played);
  CHECK(*read->played == *reading.played);
}

// F12-08: the worse of two passes is a pass the verdict judged, not a mix of fields from both.
TEST_CASE("kirari compare keeps the worse of two passes whole", "[auto_bench]") {
  const auto pass = [](double fps, std::int64_t dropped) {
    BenchReading r{.gpu = "g", .work_height = 720, .rife_model = "rife_v4.25.onnx", .engine = "vulkan"};
    r.run = {.presents = 600, .dropped = dropped, .lag_p95_us = 4000, .period_us = 16'667};
    r.interval_mean_us = static_cast<std::int64_t>(1e6 / fps);
    r.interval_median_us = r.interval_mean_us;
    r.new_frames = static_cast<std::int64_t>(fps * 10.0);
    return r;
  };
  // The second pass is too slow for RIFE; the first holds. Before, the first pass's frame rate was kept.
  const BenchReading fast = pass(47.9, 0);
  const BenchReading slow = pass(30.0, 0);
  const BenchReading kept = worse_pass(fast, slow);
  CHECK(kept.interval_mean_us == slow.interval_mean_us);
  CHECK(kept.new_frames == slow.new_frames);
  CHECK(worse_pass(slow, fast).new_frames == slow.new_frames);
  // Both hold: the one that loses more, with its own presentations.
  BenchReading lossy = pass(47.9, 1);
  lossy.run.presents = 700;
  const BenchReading worst = worse_pass(fast, lossy);
  CHECK(worst.run.dropped == 1);
  CHECK(worst.run.presents == 700);
}

// F60-03: a trial that crashes keeps its trace when its throwaway folder goes.
TEST_CASE("a trial that crashes keeps its log's end and its minidumps", "[auto_bench]") {
  const auto root = kirari::test::scratch_root() / "kirari-trial-traces";
  std::filesystem::remove_all(root);
  const auto child = root / "trial-3" / "settings";
  const auto crashes = root / "data" / "crashes";
  std::filesystem::create_directories(child / "crashes");
  {
    std::ofstream log(child / "kirari.log");
    for (int i = 0; i < 100; ++i) log << "line " << i << '\n';
    log << "[critical] crash in SPAN\n";
    std::ofstream dump(child / "crashes" / "kirari-1.dmp");
    dump << "dump";
  }
  const std::string tail = keep_trial_traces(child, crashes, 3);
  CHECK(tail.contains("[critical] crash in SPAN"));
  CHECK_FALSE(tail.contains("line 0\n"));
  CHECK(std::filesystem::is_regular_file(crashes / "trial-3-kirari-1.dmp"));
  CHECK_FALSE(std::filesystem::exists(child / "crashes" / "kirari-1.dmp"));
  // Without a data folder (kirari bench), nothing moves; without a log, nothing to say.
  CHECK(keep_trial_traces(root / "none", {}, 4).empty());
  std::filesystem::remove_all(root);
}
