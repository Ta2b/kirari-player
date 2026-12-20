// The calibration screen's loop (calibration_screen.h): the question, the measure on its thread
// (calibration_run.h), the result, and the settings they leave.
#include "app/play/ui/calibration_screen.h"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/player.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/host_facts.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

// --- Plan ---

BenchPlan calibration_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                           const std::filesystem::path& data_dir,
                           const std::optional<core::Settings>& engines) {
  std::optional<core::Settings> asked = engines;
  if (!asked) {
    if (auto stored = load_engine_settings(paths::engine_settings(data_dir))) asked = std::move(*stored);
  }
  return BenchPlan{.executable = paths.executable,
                   .video = data_dir / std::string(kBenchClipName),
                   .work_dir = calibration_work_dir(data_dir),
                   .data = data_dir,
                   .display_width = display_width(screen.window()),
                   .display_height = display_height(screen.window()),
                   .display_hdr = screen.hdr_output(),
                   .display_hz = display_refresh_hz(screen.window()),
                   .matrices = matrix_units(gpu_facts(screen)),
                   .requested_engine = asked && cuda_asked(*asked, paths) ? "cuda" : "vulkan",
                   .engines = engines};
}

namespace {

// --- Choices ---

// The settings the trials play: the question's choices over play.toml. Stability turned on there is the
// default strength.
PlaySettings measured_settings(PlaySettings base, const CalibrationView& view) {
  base.auto_sharper = view.sharper;
  base.auto_smoother = view.smoother;
  if (!view.steadier)
    base.temporal_fix = TemporalFix::Off;
  else if (base.temporal_fix == TemporalFix::Off)
    base.temporal_fix = TemporalFix::Normal;
  return base;
}

// --- Result ---

// The end of the screen from the run's result: what was kept, stage by stage, or why nothing was saved.
void show_result(const CalibrationRun& run, CalibrationView& view, bool hdr) {
  const auto result = run.result();
  view.stage = CalibrationStage::Done;
  view.verdicts.clear();
  view.note.clear();
  view.offer_without_steady = false;
  if (!*result) {
    log_channel("app")->warn("calibration: {}; settings unchanged", result->error().detail);
    view.failed = true;
    view.headline = i18n::tr("The calibration did not finish");
    view.note = result->error().key == kCalibrationOverTimeKey
                    ? i18n::tr(
                          "Nothing held within three minutes: the card may still be preparing its "
                          "engines. The settings stay as they were; you can calibrate again later.")
                    : i18n::tr_format("The settings stay as they were. {}", visible_error(result->error()));
    return;
  }
  const MachineCalibration& done = **result;
  view.failed = false;
  view.headline = i18n::tr("Calibration profile saved for this display");
  view.verdicts = stage_verdicts(done, run.wish(), run.steady(), hdr);
  if (!done.chosen.span && !done.chosen.rife)
    view.note = i18n::tr(
        "Nothing held on this PC: Kirari plays the videos as they are, without upscaling or "
        "interpolation.");
  if (done.on_battery)
    view.note = i18n::tr(
        "The PC ran on battery during the measure, which slows the card down: Auto keeps its "
        "estimate and offers to measure again on mains power.");
  view.offer_without_steady = run.steady() && stage_dropped(done.chosen, run.wish());
  log_channel("app")->info("calibration: {}", calibration_notice(done));
}

}  // namespace

// --- Screen loop ---

std::optional<PlaySettings> calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                                const std::filesystem::path& data_dir, PlaySettings base,
                                                CalibrationEntry entry, std::string why) {
  const auto log = log_channel("app");
  CalibrationView view{
      .stage = entry == CalibrationEntry::Startup ? CalibrationStage::Ask : CalibrationStage::Running,
      .why = std::move(why),
      .sharper = base.auto_sharper,
      .smoother = base.auto_smoother,
      .steadier = base.temporal_fix != TemporalFix::Off,
      .at_startup = entry == CalibrationEntry::Startup,
      .custom = base.preset != Preset::Auto};
  const bool hdr = base.grade && screen.hdr_output();
  CalibrationRun run(calibration_plan(screen, paths, data_dir), display_height(screen.window()),
                     estimate_tier(gpu_facts(screen)).tier);
  PlaySettings measured = base;
  std::optional<AwakeWhile> awake;  // the PC does not fall asleep while it measures
  const auto start = [&](const PlaySettings& settings) {
    measured = settings;
    log_channel("app")->info("calibration started: sharper {}, smoother {}, stability {}",
                             settings.auto_sharper, settings.auto_smoother,
                             settings.temporal_fix != TemporalFix::Off);
    view.stage = CalibrationStage::Running;
    view.progress = {};
    run.start(measured, {.span = measured.auto_sharper, .rife = measured.auto_smoother});
    awake.emplace();
  };
  if (view.stage == CalibrationStage::Running) start(base);
  // What "Later" and a stop leave: play.toml as it was, with "Don't offer again" if ticked.
  const auto unchanged = [&] {
    PlaySettings out = base;
    if (view.never_again) out.offer_calibration = false;
    return out;
  };
  bool show_failed = false;  // a display error is logged once
  std::vector<Input> ignored;
  DeferredDrops drops;  // the video of a second launch waits for the end of the calibration
  ui.set_keyboard_nav(true);
  const auto leave = [&](std::optional<PlaySettings> settings) {
    ui.set_keyboard_nav(false);
    return settings;
  };
  while (true) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (drops.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
        run.cancel();
        return leave(std::nullopt);
      }
      (void)ui.handle(event, host_now_us(), ignored);
    }
    ignored.clear();
    if (view.later) {
      log->info("calibration: later");
      return leave(unchanged());
    }
    if (view.start) {
      view.start = false;
      start(measured_settings(base, view));
    }
    if (view.stop) {
      run.cancel();
      log->info("calibration stopped: settings unchanged");
      return leave(unchanged());
    }
    if (view.without_steady) {
      view.without_steady = false;
      log->info("calibration: measured again without stability");
      PlaySettings plain = measured;
      plain.temporal_fix = TemporalFix::Off;
      start(plain);
    }
    if (view.keep_mine) {
      log->info("calibration: the user keeps their own settings");
      return leave(unchanged());
    }
    if (view.close) {
      const auto result = run.result();
      if (!result || !*result) return leave(unchanged());
      // Auto rebuilds the chain from the calibration file at each opening; the measured chain is written too,
      // for whoever switches to Custom.
      PlaySettings calibrated = settings_after_calibration(measured, **result);
      calibrated.offer_calibration = base.offer_calibration;
      return leave(std::move(calibrated));
    }
    if (view.stage == CalibrationStage::Running) {
      view.progress = run.progress();
      if (run.finished()) {
        show_result(run, view, hdr);
        awake.reset();
      }
    }
    if (auto shown = screen.show(ShowRequest{.ui = ui.calibration(host_now_us(), view)}); !shown) {
      // GPU lost (TDR, sleep): the trials in progress are stopped and playback, which sees the same loss,
      // restarts the player. Any other error is logged once instead of ten times per second.
      if (shown.error().code == RefusalCode::DeviceLost) {
        run.cancel();
        log->warn("calibration: GPU lost ({}); settings unchanged", shown.error().detail);
        return leave(unchanged());
      }
      if (!show_failed) log->warn("calibration: {}", shown.error().detail);
      show_failed = true;
    } else {
      show_failed = false;
    }
    (void)SDL_WaitEventTimeout(nullptr, 100);
  }
}

// --- Startup question ---

bool offer_calibration_at_startup(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                  const std::filesystem::path& settings_path, PlaySettings& chosen,
                                  const CalibrationHost& host, StartupFacts facts) {
  const std::filesystem::path data_dir = settings_path.parent_path();
  std::optional<MachineCalibration> measured;
  if (auto loaded = load_calibration_at(data_dir, host.display_height, host.display_hz))
    measured = std::move(*loaded);
  const WantedMeasure wanted{.wish = {.span = chosen.auto_sharper, .rife = chosen.auto_smoother},
                             .steady = chosen.temporal_fix != TemporalFix::Off,
                             .steady_full = chosen.temporal_fix_full};
  const ProfileState state = profile_state(measured, host, wanted);
  facts.auto_preset = chosen.preset == Preset::Auto;
  facts.offer = chosen.offer_calibration;
  if (!offer_at_startup(state, facts, wanted.wish)) return true;
  constexpr std::array<std::string_view, 8> kWhy{"up to date",     "no calibration for this display",
                                                 "older version",  "another card",
                                                 "other engine",   "measured on battery",
                                                 "driver changed", "other choices"};
  log_channel("app")->info("calibration offered at startup ({})", kWhy[static_cast<std::size_t>(state)]);
  auto after = calibrate_on_screen(screen, ui, paths, data_dir, chosen, CalibrationEntry::Startup,
                                   profile_reason(state, measured, host, wanted));
  if (!after) return false;
  if (*after != chosen) {
    chosen = std::move(*after);
    if (auto written = save_settings(settings_path, chosen); !written)
      log_channel("app")->warn("{}", written.error().detail);
  }
  return true;
}

}  // namespace kirari::app::play
