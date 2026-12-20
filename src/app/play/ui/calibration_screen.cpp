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
#include "core/wall_clock.h"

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

// Why a calibration did not finish, in the user's words: a trial player that stopped or took too long says
// so rather than the generic sentence of its refusal code.
std::string failure_words(const Refusal& refusal) {
  if (refusal.key == kTrialSilentKey)
    return i18n::tr("a test player stopped without measuring (details in the log)");
  if (refusal.key == kTrialTimedOutKey)
    return i18n::tr("a test player took too long to start: the card may still be preparing its engines");
  return visible_error(refusal);
}

// The end of the screen from the run's result: what was kept, stage by stage, or why nothing was saved.
void show_result(const CalibrationRun& run, CalibrationView& view, bool hdr) {
  const auto result = run.result();
  if (!result) return;
  view.stage = CalibrationStage::Done;
  view.verdicts.clear();
  view.note.clear();
  view.offer_without_steady = false;
  if (!*result) {
    log_channel("app")->warn("calibration: {}; settings unchanged", result->error().detail);
    view.failed = true;
    view.headline = i18n::tr("The calibration did not finish");
    view.note = i18n::tr_format("Why: {}. The settings stay as they were; you can calibrate again later.",
                                failure_words(result->error()));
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

// --- The screen ---

// The calibration on one window: the question's answers, the run, its result, and what the screen leaves.
class CalibrationScreen {
 public:
  CalibrationScreen(PlaceboScreen& screen, const PlayerPaths& paths, const std::filesystem::path& data_dir,
                    PlaySettings base, CalibrationEntry entry, std::string why)
      : base_(std::move(base)),
        measured_(base_),
        hdr_(base_.grade && screen.hdr_output()),
        run_(calibration_plan(screen, paths, data_dir), display_height(screen.window()),
             estimate_tier(gpu_facts(screen)).tier) {
    const bool asked = entry != CalibrationEntry::Settings;
    view_ = {.stage = asked ? CalibrationStage::Ask : CalibrationStage::Running,
             .why = std::move(why),
             .sharper = base_.auto_sharper,
             .smoother = base_.auto_smoother,
             .steadier = base_.temporal_fix != TemporalFix::Off,
             .at_startup = asked,
             .video_waiting = entry == CalibrationEntry::StartupVideo,
             .custom = base_.preset != Preset::Auto};
    if (view_.stage == CalibrationStage::Running) start(base_);
  }

  CalibrationView& view() { return view_; }

  // The answers of this frame; a value when the screen ends.
  std::optional<CalibrationOutcome> answer() {
    const auto log = log_channel("app");
    if (std::exchange(view_.later, false)) {
      log->info("calibration: later");
      return CalibrationOutcome{.settings = unchanged()};
    }
    if (std::exchange(view_.start, false)) start(measured_settings(base_, view_));
    if (std::exchange(view_.stop, false)) {
      run_.cancel();
      run_.wait();
      // Stopped as it ended: the profile is written, the screen says what it kept.
      if (const auto result = run_.result(); result && *result) {
        log->info("calibration: stopped after its end, the profile is kept");
        finish();
        return std::nullopt;
      }
      log->info("calibration stopped: settings unchanged");
      return CalibrationOutcome{.settings = unchanged()};
    }
    if (std::exchange(view_.without_steady, false)) {
      log->info("calibration: measured again without stability");
      PlaySettings plain = measured_;
      plain.temporal_fix = TemporalFix::Off;
      start(plain);
    }
    if (std::exchange(view_.keep_mine, false)) {
      log->info("calibration: the user keeps their own settings");
      return CalibrationOutcome{.settings = unchanged()};
    }
    if (std::exchange(view_.close, false)) return CalibrationOutcome{.settings = calibrated()};
    return std::nullopt;
  }

  // The window closes: the measure stops; what was answered is kept (a profile measured to the end, "Don't
  // offer again"), the user's own settings too.
  CalibrationOutcome closed() {
    run_.cancel();
    run_.wait();
    return {.settings = view_.custom ? unchanged() : calibrated(), .closed = true};
  }

  // The GPU is lost: the trials in progress stop, nothing is changed.
  CalibrationOutcome lost() {
    run_.cancel();
    return {.settings = unchanged()};
  }

  void follow() {
    if (view_.stage != CalibrationStage::Running) return;
    view_.progress = run_.progress();
    if (run_.finished()) finish();
  }

 private:
  void start(const PlaySettings& settings) {
    measured_ = settings;
    log_channel("app")->info("calibration started: sharper {}, smoother {}, stability {}",
                             settings.auto_sharper, settings.auto_smoother,
                             settings.temporal_fix != TemporalFix::Off);
    view_.stage = CalibrationStage::Running;
    view_.progress = {};
    run_.start(measured_, {.span = measured_.auto_sharper, .rife = measured_.auto_smoother});
    awake_.emplace();
  }

  void finish() {
    show_result(run_, view_, hdr_);
    awake_.reset();
  }

  // What "Later", a stop, a failure and "Keep my settings" leave: play.toml as it was, with "Don't offer
  // again" if ticked.
  PlaySettings unchanged() const {
    PlaySettings out = base_;
    if (view_.never_again) out.offer_calibration = false;
    return out;
  }

  // After a measure: the calibrated Auto, which rebuilds the chain from the profile at each opening; the
  // measured chain is written too, for whoever switches to Custom.
  PlaySettings calibrated() const {
    const auto result = run_.result();
    if (!result || !*result) return unchanged();
    PlaySettings out = settings_after_calibration(measured_, **result);
    out.offer_calibration = unchanged().offer_calibration;
    return out;
  }

  PlaySettings base_;
  PlaySettings measured_;
  bool hdr_ = false;
  CalibrationView view_;
  CalibrationRun run_;
  std::optional<AwakeWhile> awake_;  // the PC does not fall asleep while it measures
};

}  // namespace

// --- Screen loop ---

CalibrationOutcome calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings base,
                                       CalibrationEntry entry, std::string why) {
  const auto log = log_channel("app");
  CalibrationScreen calibration(screen, paths, data_dir, std::move(base), entry, std::move(why));
  bool show_failed = false;  // a display error is logged once
  std::vector<Input> ignored;
  DeferredDrops drops;  // the video of a second launch waits for the end of the calibration
  ui.set_keyboard_nav(true);
  const auto leave = [&](CalibrationOutcome outcome) {
    ui.set_keyboard_nav(false);
    return outcome;
  };
  while (true) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (drops.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
        return leave(calibration.closed());
      (void)ui.handle(event, host_now_us(), ignored);
    }
    ignored.clear();
    if (auto outcome = calibration.answer()) return leave(std::move(*outcome));
    calibration.follow();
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

// --- Startup question ---

bool offer_calibration_at_startup(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                  const std::filesystem::path& settings_path, PlaySettings& chosen,
                                  const CalibrationHost& host, StartupFacts facts) {
  const std::filesystem::path data_dir = settings_path.parent_path();
  std::optional<MachineCalibration> measured;
  if (auto loaded = load_calibration_at(data_dir, host.display_height, host.display_hz))
    measured = std::move(*loaded);
  const WantedMeasure wanted = wanted_of(chosen);
  const ProfileState state = profile_state(measured, host, wanted);
  facts.auto_preset = chosen.preset == Preset::Auto;
  facts.offer = chosen.offer_calibration;
  const std::filesystem::path asked_file = paths::startup_offers(data_dir);
  const std::int64_t now = core::unix_now_s();
  facts.asked_recently = asked_recently(load_question_time(asked_file), now);
  if (!offer_at_startup(state, facts, wanted.wish)) {
    if (facts.asked_recently && state != ProfileState::Fresh)
      log_channel("app")->info("calibration not offered: already asked less than a day ago");
    return true;
  }
  // Written first: a window closed on the question counts as seen.
  if (auto written = save_question_time(asked_file, now); !written)
    log_channel("app")->warn("{}", written.error().detail);
  constexpr std::array<std::string_view, 8> kWhy{"up to date",     "no calibration for this display",
                                                 "older version",  "another card",
                                                 "other engine",   "measured on battery",
                                                 "driver changed", "other choices"};
  log_channel("app")->info("calibration offered at startup ({})", kWhy[static_cast<std::size_t>(state)]);
  const CalibrationOutcome after =
      calibrate_on_screen(screen, ui, paths, data_dir, chosen,
                          facts.video_waiting ? CalibrationEntry::StartupVideo : CalibrationEntry::Startup,
                          profile_reason(state, measured, host, wanted));
  if (after.settings != chosen) {
    chosen = after.settings;
    if (auto written = save_settings(settings_path, chosen); !written)
      log_channel("app")->warn("{}", written.error().detail);
  }
  return !after.closed;
}

}  // namespace kirari::app::play
