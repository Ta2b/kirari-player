// The calibration screen's loop (calibration_screen.h): the measure on its thread (calibration_run.h), the
// result, and the settings they leave.
#include "app/play/ui/calibration_screen.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/player.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/host_facts.h"
#include "app/play/session/input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/hdr_output.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

// --- Plan ---

BenchPlan calibration_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                           const std::filesystem::path& data_dir, bool display_hdr,
                           const std::optional<core::Settings>& engines) {
  std::optional<core::Settings> asked = engines;
  if (!asked) {
    if (auto stored = load_engine_settings(paths::engine_settings(data_dir))) asked = std::move(*stored);
  }
  return BenchPlan{.executable = paths.executable,
                   .video = paths::bench_clip(paths),
                   .work_dir = calibration_work_dir(data_dir),
                   .data = data_dir,
                   .display_width = display_width(screen.window()),
                   .display_height = display_height(screen.window()),
                   .display_hdr = display_hdr,
                   .display_peak = content_peak_nits(screen.window()).value_or(0.0),
                   .display_hz = display_refresh_hz(screen.window()),
                   .matrices = matrix_units(gpu_facts(screen)),
                   .requested_engine = asked && cuda_asked(*asked, paths) ? "cuda" : "vulkan",
                   .engines = engines};
}

namespace {

// The level the search starts from: the estimate for the engine the runs will play under (wizard_tier), as
// playback and the menu take it.
Tier calibration_tier(const GpuFacts& gpu, const PlayerPaths& paths, const std::filesystem::path& data_dir) {
  core::Settings engines;
  if (auto stored = load_engine_settings(paths::engine_settings(data_dir))) engines = std::move(*stored);
  return wizard_tier(gpu, EnginesHere{.on_cuda = cuda_backend_present(paths)}, engines);
}

// --- Result ---

// The end of the screen from the run's result: what was kept, stage by stage, or why nothing was saved.
void show_result(const CalibrationRun& run, CalibrationView& view, bool hdr, const GpuFacts& gpu) {
  const auto result = run.result();
  if (!result) return;
  view.stage = CalibrationStage::Done;
  view.verdicts.clear();
  view.note.clear();
  view.offer_without_steady = false;
  view.copied = false;  // a new report: "Copied" spoke of the previous one
  if (!*result) {
    log_channel("app")->warn("calibration: {}; settings unchanged", result->error().detail);
    view.failed = true;
    view.headline = i18n::tr("The calibration did not finish");
    const std::string why = failure_words(result->error());
    view.note =
        i18n::tr_format("Why: {}. The settings stay as they were; you can calibrate again later.", why);
    view.report = calibration_report(run.attempt(gpu), why);
    return;
  }
  const MachineCalibration& done = **result;
  view.report = calibration_report(done);
  view.failed = false;
  view.not_saved = done.on_battery || done.unsaved;
  view.headline = result_headline(done);
  view.verdicts = stage_verdicts(done, run.wish(), run.steady(), hdr);
  // The same sentence as the assistant's result: not saved, nothing held, or what was lowered for speed.
  view.note = result_note(done);
  view.offer_without_steady = run.steady() && stage_dropped(done, run.wish());
  log_channel("app")->info("calibration: {}", calibration_notice(done));
}

// --- The screen ---

// The calibration on one window: the run of the settings in use, its result, and what the screen leaves.
class CalibrationScreen {
 public:
  CalibrationScreen(PlaceboScreen& screen, const PlayerPaths& paths, const std::filesystem::path& data_dir,
                    PlaySettings base, bool forced_sdr)
      : base_(std::move(base)),
        measured_(base_),
        display_hdr_(hdr_wanted(base_.hdr_mode, forced_sdr, content_peak_nits(screen.window()))),
        gpu_(gpu_facts(screen)),
        run_(calibration_plan(screen, paths, data_dir, display_hdr_), display_height(screen.window()),
             calibration_tier(gpu_, paths, data_dir)) {
    view_ = {.custom = base_.preset != Preset::Auto};
    start(base_);
  }

  CalibrationView& view() { return view_; }

  // The answers of this frame; a value when the screen ends.
  std::optional<CalibrationOutcome> answer() {
    const auto log = log_channel("app");
    if (std::exchange(view_.stop, false) && !view_.stopping && view_.stage == CalibrationStage::Running) {
      run_.cancel();
      view_.stopping = true;
    }
    if (view_.stopping) {
      switch (stop_end(run_.result())) {
        case StopEnd::Waiting:
          view_.progress = run_.progress();
          return std::nullopt;
        case StopEnd::KeepProfile:
          // Stopped as it ended: the profile is written, the screen says what it kept.
          log->info("calibration: stopped after its end, the profile is kept");
          view_.stopping = false;
          finish();
          return std::nullopt;
        case StopEnd::Unchanged:
          log->info("calibration stopped: settings unchanged");
          return CalibrationOutcome{.settings = unchanged()};
      }
    }
    if (std::exchange(view_.without_steady, false)) {
      log->info("calibration: measured again without stabilization");
      PlaySettings plain = measured_;
      plain.temporal_fix = TemporalFix::Off;
      start(plain);
    }
    if (std::exchange(view_.keep_mine, false)) {
      log->info("calibration: the user keeps their own settings");
      return CalibrationOutcome{.settings = unchanged()};
    }
    if (std::exchange(view_.close, false)) {
      // "Continue" without a profile saved: nothing to apply, the user's own settings stay.
      if (view_.custom && !apply_offered(view_)) return CalibrationOutcome{.settings = unchanged()};
      return CalibrationOutcome{.settings = calibrated()};
    }
    return std::nullopt;
  }

  // The window closes: the measure stops; a profile measured to its end is kept, the user's own settings
  // too. The thread is not joined here: the run lets it go when destroyed, and the exit joins it.
  CalibrationOutcome closed() {
    run_.cancel();
    return {.settings = view_.custom ? unchanged() : calibrated(), .closed = true};
  }

  // The GPU is lost: the trials in progress stop, nothing is changed.
  CalibrationOutcome lost() {
    run_.cancel();
    return {.settings = unchanged()};
  }

  void follow() {
    read_battery();
    if (view_.stage != CalibrationStage::Running || view_.stopping) return;
    view_.progress = run_.progress();
    if (run_.finished()) finish();
  }

 private:
  void start(const PlaySettings& settings) {
    measured_ = settings;
    log_channel("app")->info("calibration started: sharper {}, smoother {}, stabilization {}",
                             settings.auto_sharper, settings.auto_smoother,
                             settings.temporal_fix != TemporalFix::Off);
    view_.stage = CalibrationStage::Running;
    view_.progress = {};
    run_.start(measured_, {.span = measured_.auto_sharper, .rife = measured_.auto_smoother});
  }

  void finish() { show_result(run_, view_, base_.grade && display_hdr_, gpu_); }

  // Read again every few seconds on the result: plugged in, "Measure without stabilization" wakes up.
  void read_battery() {
    constexpr std::int64_t kBatteryReadUs = 5'000'000;
    const std::int64_t now = host_now_us();
    if (battery_read_us_ != 0 && now - battery_read_us_ < kBatteryReadUs) return;
    view_.on_battery = on_battery();
    battery_read_us_ = now;
  }

  // What a stop, a failure and "Keep my settings" leave: play.toml as it was.
  PlaySettings unchanged() const { return base_; }

  // After a measure: the calibrated Auto, which rebuilds the chain from the profile at each opening; the
  // measured chain is written too, for whoever switches to Custom.
  PlaySettings calibrated() const {
    const auto result = run_.result();
    if (!result || !*result) return unchanged();
    return settings_after_calibration(measured_, **result);
  }

  PlaySettings base_;
  PlaySettings measured_;
  bool display_hdr_ = false;  // the output of the trials, as the playback will ask for it
  GpuFacts gpu_;              // named in the report of a failed run
  CalibrationView view_;
  std::int64_t battery_read_us_ = 0;
  CalibrationRun run_;  // keeps the PC awake while it measures
};

}  // namespace

// --- Screen loop ---

CalibrationOutcome calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings base,
                                       bool forced_sdr) {
  const auto log = log_channel("app");
  CalibrationScreen calibration(screen, paths, data_dir, std::move(base), forced_sdr);
  bool show_failed = false;  // a display error is logged once
  const core::KeyMap& keys = configured_keys();
  std::vector<Input> actions;
  DeferredDrops drops;  // the video of a second launch waits for the end of the calibration
  ui.set_keyboard_nav(true, true);
  const auto leave = [&](CalibrationOutcome outcome) {
    ui.set_keyboard_nav(false);
    return outcome;
  };
  std::int64_t last_shown_us = 0;
  while (true) {
    SDL_Event event;
    bool input = false;
    while (SDL_PollEvent(&event)) {
      if (drops.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
        return leave(calibration.closed());
      input = input || event.type != SDL_EVENT_MOUSE_MOTION;
      if (ui.handle(event, host_now_us(), actions)) continue;
      if (auto key = input_of(event, keys)) actions.push_back(*key);
    }
    // The quit key and full screen answer as on the assistant and the preparation; the other keys (seeks,
    // volume) have nothing to act on here.
    bool quit = false;
    for (const Input& action : actions) {
      if (const auto* command = std::get_if<Command>(&action)) {
        quit = quit || std::holds_alternative<cmd::Quit>(*command);
      } else if (std::holds_alternative<ToggleFullscreen>(action)) {
        screen.set_fullscreen(!screen.fullscreen());
      } else if (std::holds_alternative<LeaveFullscreen>(action)) {
        screen.set_fullscreen(false);
      }
    }
    actions.clear();
    if (quit) return leave(calibration.closed());
    if (auto outcome = calibration.answer()) return leave(std::move(*outcome));
    calibration.follow();
    if (calibration.view().stage == CalibrationStage::Running &&
        !measuring_frame_due(host_now_us(), last_shown_us, input)) {
      (void)SDL_WaitEventTimeout(nullptr, 100);
      continue;
    }
    last_shown_us = host_now_us();
    if (auto shown = screen.show(ShowRequest{.ui = ui.calibration(host_now_us(), calibration.view())});
        !shown) {
      // GPU lost (TDR, sleep): the trials in progress are stopped and playback, which sees the same loss,
      // restarts the player. Any other error is logged once instead of ten times per second.
      if (shown.error().code == RefusalCode::DeviceLost) {
        log->warn("calibration: GPU lost ({}); settings unchanged", shown.error().detail);
        return leave(calibration.lost());
      }
      if (!show_failed) log->warn("calibration: {}", shown.error().detail);
      show_failed = true;
    } else {
      show_failed = false;
    }
    (void)SDL_WaitEventTimeout(nullptr, 100);
  }
}

}  // namespace kirari::app::play
