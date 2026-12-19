// The assistant in the player's window (engine_screen.h): screen loop, calibration, saving the choices,
// system integration, opening the backend and switching engine during playback.
#include "app/play/ui/engine_screen.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>

#include "app/play/bench/auto_calibration.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/host_facts.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/wizard.h"
#include "app/play/ui/wizard_bench.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "core/clock.h"
#include "core/keys.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
// --- Screen loop ---

namespace {

// The assistant follows the mouse: ~60 frames per second as long as an event has just arrived. Without an
// event for a second, four frames per second are enough for the text and do not keep the card awake.
constexpr std::int32_t kWelcomeFrameMs = 16;
constexpr std::int32_t kWelcomeIdleFrameMs = 250;
constexpr std::int64_t kWelcomeIdleAfterUs = 1'000'000;

constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

// Keyboard navigation of the interface, for the duration of the screen.
class KeyboardNav {
 public:
  explicit KeyboardNav(PlayerUi& ui) : ui_(ui) { ui_.set_keyboard_nav(true); }
  ~KeyboardNav() { ui_.set_keyboard_nav(false); }
  KeyboardNav(const KeyboardNav&) = delete;
  KeyboardNav& operator=(const KeyboardNav&) = delete;

 private:
  PlayerUi& ui_;
};

// The screen until "Start" or "Cancel"; nothing if the user quits. The trial keys (--keys) that fall during
// the screen are pressed there, counted from its opening.
std::expected<std::optional<FirstRunView>, Refusal> welcome(
    PlaceboScreen& screen, PlayerUi& ui, FirstRunView view, const PlayOptions& options, std::size_t& next_key,
    SnapshotPlan& snapshot, int& furthest, const std::function<void(FirstRunView&)>& on_step) {
  const core::KeyMap& keys = configured_keys();
  const std::int64_t started = host_now_us();
  std::vector<Input> actions;
  std::size_t at = view.wizard.at;
  std::int64_t last_event_us = started;
  const KeyboardNav nav(ui);
  DeferredDrops drops;  // the video of a second launch waits for the end of the assistant
  while (!view.done && !view.cancelled) {
    // Each "Next", "Skip" or "Back" saves the choices made so far.
    if (view.wizard.at != at) {
      at = view.wizard.at;
      if (on_step) on_step(view);
    }
    for (; next_key < options.keys.size() && host_now_us() - started >= options.keys[next_key].first;
         ++next_key)
      press(options.keys[next_key].second, screen.window());
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      last_event_us = host_now_us();
      if (drops.keep(event)) continue;
      if (ui.handle(event, last_event_us, actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    for (const Input& input : actions) {
      if (const auto* command = std::get_if<Command>(&input)) {
        if (std::holds_alternative<cmd::Quit>(*command)) {
          furthest = view.wizard.seen;
          return std::nullopt;
        }
      } else if (std::holds_alternative<ToggleFullscreen>(input)) {
        screen.set_fullscreen(!screen.fullscreen());
      } else if (std::holds_alternative<LeaveFullscreen>(input)) {
        screen.set_fullscreen(false);
      }
    }
    actions.clear();
    snapshot.maybe(screen, started);
    if (auto shown = screen.show(ShowRequest{.ui = ui.welcome(host_now_us(), view)}); !shown)
      return std::unexpected(std::move(shown.error()));
    // One frame every 16 ms (250 ms at rest), earlier if an event arrives.
    const bool scripted = next_key < options.keys.size() || snapshot.path.has_value();
    (void)SDL_WaitEventTimeout(nullptr, welcome_wait_ms(host_now_us() - last_event_us, scripted));
  }
  return view;
}

}  // namespace

std::int32_t welcome_wait_ms(std::int64_t since_event_us, bool scripted) {
  return scripted || since_event_us < kWelcomeIdleAfterUs ? kWelcomeFrameMs : kWelcomeIdleFrameMs;
}

namespace {

// "Laptop GPU" since the RTX 30, "with Max-Q Design" on RTX 20 laptops.
bool laptop_gpu(std::string_view name) {
  return name.find("Laptop") != std::string_view::npos || name.find("Max-Q") != std::string_view::npos;
}

}  // namespace

// --- Calibration ---

namespace {

// The calibration trials on this window's screen, in the data folder. engines: the engines the runs play
// (the assistant's choice, not yet in settings.toml); nothing: those of settings.toml.
BenchPlan screen_bench_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                            const std::filesystem::path& data_dir,
                            const std::optional<core::Settings>& engines = std::nullopt) {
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

}  // namespace

// The calibration of the assistant's machine (machine_calibration.h) on its thread: the user only sees a
// loading bar. Nothing if the window closes; a cancelled or failed calibration returns base as it is: the
// Auto estimated at the first launch, the Custom chain of whoever runs the bench again.
std::optional<PlaySettings> calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                                const std::filesystem::path& data_dir, PlaySettings base,
                                                bool automatic) {
  const auto log = log_channel("app");
  struct Shared {
    std::mutex mutex;
    float fraction = 0.0F;
    std::int64_t changed_us = 0;  // when fraction has moved
    BenchProgress progress;       // the note of an engine build (bench_steps.h)
    std::optional<std::expected<MachineCalibration, Refusal>> result;
    bool flicker_dropped = false;  // retained without stability (calibrate_wished)
  };
  auto shared = std::make_shared<Shared>();
  BenchPlan plan = screen_bench_plan(screen, paths, data_dir);
  plan.shown = &shared->progress;  // lives as long as shared, which the thread keeps
  shared->changed_us = host_now_us();
  const int height = plan.display_height;
  const Tier tier = estimate_tier(gpu_facts(screen)).tier;
  const CalibrationWish wish{.span = base.auto_sharper, .rife = base.auto_smoother};
  auto worker = start_thread(
      "calibration", ThreadReport([shared](const Refusal& refusal) {
        const std::scoped_lock lock(shared->mutex);
        if (!shared->result) shared->result = std::unexpected(refusal);
      }),
      [shared, plan, base, height, tier, wish](const std::stop_token& stop, const ThreadReport&) {
        auto done = calibrate_wished(
            plan, base, height, tier, stop,
            [shared](float fraction) {
              const std::scoped_lock lock(shared->mutex);
              shared->fraction = fraction;
              shared->changed_us = host_now_us();
            },
            wish);
        const std::scoped_lock lock(shared->mutex);
        shared->flicker_dropped = done.flicker_dropped;
        shared->result = std::move(done.result);
      });
  if (!worker) {
    log->warn("machine calibration: {}", worker.error().detail);
    return base;
  }
  const AwakeWhile awake;  // up to twenty minutes without touching anything
  bool watch_now = false;
  bool show_failed = false;  // the display failure is already logged
  std::vector<Input> ignored;
  DeferredDrops drops;  // the video of a second launch waits for the end of the calibration
  while (true) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (drops.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
        worker->request_stop();
        return std::nullopt;
      }
      (void)ui.handle(event, host_now_us(), ignored);  // the "Cancel and watch" button
    }
    ignored.clear();
    // The abandoned calibration keeps the previous settings (those of the assistant at the first launch).
    if (watch_now) {
      worker->request_stop();
      log->info("machine calibration cancelled: settings unchanged");
      return base;
    }
    PrepareView view;
    {
      const std::scoped_lock lock(shared->mutex);
      if (shared->result) break;
      // The bar also moves forward during a long trial (a build), without reaching the next step.
      const double waited = static_cast<double>(host_now_us() - shared->changed_us) / 1e6;
      const std::string building = shared->progress.get().note;
      view = PrepareView{
          .label = building.empty()
                       ? i18n::ui_tr("Calibrating this machine")
                       : i18n::ui_tr("Calibrating this machine") + i18n::Translated::data(" · " + building),
          .fraction = creeping_fraction(shared->fraction, waited),
          .steps = automatic
                       ? std::string(i18n::tr("For a few minutes: Auto then plays the finest settings this "
                                              "PC holds smoothly."))
                       : std::string(),
          .watch_now = &watch_now};
    }
    if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(host_now_us(), view)}); !shown) {
      // GPU lost (TDR, sleep): no use calibrating any longer, the trials in progress are stopped and
      // playback, which sees the same loss, restarts the player. Any other error is only logged once instead
      // of ten times per second.
      if (shown.error().code == RefusalCode::DeviceLost) {
        worker->request_stop();
        log->warn("machine calibration: GPU lost ({}); settings unchanged", shown.error().detail);
        return base;
      }
      if (!show_failed) log->warn("machine calibration: {}", shown.error().detail);
      show_failed = true;
    } else {
      show_failed = false;
    }
    (void)SDL_WaitEventTimeout(nullptr, 100);
  }
  const std::scoped_lock lock(shared->mutex);
  if (!*shared->result) {
    log->warn("machine calibration: {}; settings unchanged", shared->result->error().detail);
    ui.controls().defer(i18n::ui_tr("Machine calibration failed: settings unchanged (see log)"));
    return base;
  }
  // Calibrated Auto: the player reads the measured bounds again (calibration.toml) and rebuilds the chain for
  // each video; the measured chain, its models included, stays written for whoever switches back to Custom.
  PlaySettings calibrated =
      candidate_settings((*shared->result)->chosen, std::move(base), (*shared->result)->models);
  calibrated.preset = Preset::Auto;
  if (shared->flicker_dropped) calibrated.temporal_fix = TemporalFix::Off;  // measured without it
  // The result is reported (chain kept, cadence, what was lowered) instead of staying in the log.
  const std::string notice = calibration_notice(**shared->result);
  log->info("machine calibration: {}", notice);
  ui.controls().defer(i18n::Translated::data(notice));
  return calibrated;
}

std::optional<bool> calibrate_when_due(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                       const std::filesystem::path& data_dir, PlaySettings& chosen,
                                       const CalibrationHost& host, core::Settings& engines,
                                       const std::filesystem::path& engines_path) {
  const auto log = log_channel("app");
  const auto measured = [&]() -> std::optional<MachineCalibration> {
    auto loaded = load_calibration_at(data_dir, host.display_height, host.display_hz);
    if (!loaded) return std::nullopt;
    return std::move(*loaded);
  };
  const std::optional<MachineCalibration> before = measured();
  const std::int64_t today = today_days();
  // The user's tastes (play.toml), on every display and card.
  const CalibrationWish wish{.span = chosen.auto_sharper, .rife = chosen.auto_smoother};
  const std::string display = display_key(host.display_height, host.display_hz);
  const CalibrationDue due = calibration_due(before, host,
                                             {.auto_preset = chosen.preset == Preset::Auto,
                                              .on_battery = on_battery(),
                                              .wish = wish,
                                              .today = today,
                                              .postponed_on = engines.calibration_postponed,
                                              .display = display,
                                              .postponed_display = engines.calibration_postponed_display});
  if (due == CalibrationDue::None) return false;
  constexpr std::array<std::string_view, 4> kWhy{
      "", "no calibration yet", "calibration not followed, or other tastes", "graphics driver changed"};
  log->info("Auto: calibrating this machine before the video ({})", kWhy[static_cast<std::size_t>(due)]);
  const auto save = [&] {
    if (auto written = core::save_settings(engines_path, engines); !written)
      log->warn("{}", written.error().detail);
  };
  // Put off before measuring, taken back once it succeeds: a cancel, a failure, a lost GPU (a TDR the trials
  // may have caused), a closed window, or a player that dies during it, all wait a week instead of measuring
  // again at every launch. So does a measure done but still not followed (a card the runs saw otherwise).
  engines.calibration_postponed = today;
  engines.calibration_postponed_display = display;
  save();
  const auto calibrated = calibrate_on_screen(screen, ui, paths, data_dir, chosen, true);
  // The chain itself is not written into play.toml: Auto rebuilds it from the new calibration file at each
  // opening (machine_now). Stability, when the measure kept the other stages only without it, is.
  if (calibrated && calibrated->temporal_fix != chosen.temporal_fix) {
    chosen.temporal_fix = calibrated->temporal_fix;
    const std::filesystem::path play_path = paths::play_settings(data_dir);
    PlaySettings stored = chosen;
    if (auto read = load_settings(play_path)) stored = std::move(*read);
    stored.temporal_fix = calibrated->temporal_fix;
    if (auto written = save_settings(play_path, stored); !written) log->warn("{}", written.error().detail);
  }
  if (calibration_due(measured(), host, {.auto_preset = true, .wish = wish, .today = today}) ==
      CalibrationDue::None) {
    engines.calibration_postponed = 0;
    engines.calibration_postponed_display.clear();
    save();
  } else {
    log->info("Auto: calibration put off for {} days", kCalibrationPostponeDays);
  }
  if (!calibrated) return std::nullopt;
  return true;
}

// --- Assistant choices, saving and integration ---

namespace {

// What the assistant says about this host: the screen, and whether it is a laptop.
std::string display_text(int height, double hertz) {
  if (height <= 0) return {};
  // An unread frequency (0) is not stated: "0 Hz" would read as a screen turned off.
  return hertz > 0.0 ? i18n::tr_format("Display {}p · {:.0f} Hz", height, hertz)
                     : i18n::tr_format("Display {}p", height);
}

void host_notes(FirstRunView& view, const GpuFacts& gpu, SDL_Window* window) {
  view.laptop = laptop_gpu(gpu.name);
  const int height = display_height(window);
  if (height > 0) view.display_line = display_text(height, display_refresh_hz(window));
}

// The assistant starts from the settings in place as soon as play.toml exists: resumed along the way, run
// again with --first-run or from the settings. Each "Next" rewrites play.toml with the screens not yet seen:
// starting from the defaults, they would erase "Never" or the audio language of a machine already set up.
void start_from_saved(Wizard& wizard, const std::filesystem::path& play_path) {
  std::error_code missing;
  if (!std::filesystem::exists(play_path, missing)) return;
  if (auto play = load_settings(play_path)) resume_choices(wizard, *play);
}

// The settings from before the assistant, kept when it starts at the first screen (not when it resumes along
// the way: the copy of its real start stays); General > Application > Advanced takes them back.
void keep_before_wizard(const std::filesystem::path& play_path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(play_path, error)) return;
  const std::filesystem::path copy = paths::play_before_wizard(play_path.parent_path());
  std::filesystem::copy_file(play_path, copy, std::filesystem::copy_options::overwrite_existing, error);
  if (error) log_channel("app")->warn("wizard: previous settings not kept ({})", error.message());
}

// "Open with" and the default player, on a thread, the window pumped: under Linux update-desktop-database and
// xdg-mime take up to tens of seconds on a slow disk, and KDE would offer to kill the frozen window.
void integrate(const PlayerPaths& paths, const Wizard& wizard, core::Settings& engines) {
  const auto log = log_channel("app");
  const PlayerPlace place = place_of(paths);
  // Once, without confirmation (it adds an entry, it takes nobody's place).
  std::optional<std::string> just_registered;
  if (!engines.open_with_registered) {
    if (auto registered = run_pumped<std::string>("open-with", [place] { return register_player(place); })) {
      engines.open_with_registered = true;
      log->info("Open with: {}", *registered);
      just_registered = std::move(*registered);
    } else {
      log->warn("Open with: {}", registered.error().detail);
    }
  }
  // Default player requested at the Finishing touches screen.
  if (!make_default_requested(wizard)) return;
  // Registered just now: the default player does not register it again.
  const auto make_default = [place, just_registered] {
    return just_registered ? default_once_registered(*just_registered) : choose_as_default(place);
  };
  if (auto made = run_pumped<std::string>("default-player", make_default))
    log->info("default player: {}", *made);
  else
    log->warn("default player: {}", made.error().detail);
}

// The language changes live on the Welcome screen: the texts already made are remade in the new one. The data
// (card, engines, level, screen) are copied here, the view going elsewhere.
std::function<void(FirstRunView&)> retranslation(GpuFacts gpu, EnginesHere here, core::Settings saved,
                                                 Tier tier, int height, double hertz) {
  return [gpu = std::move(gpu), here, saved = std::move(saved), tier, height, hertz](FirstRunView& shown) {
    const FirstRunView fresh = first_run_view(gpu, here, saved);
    shown.gpu = fresh.gpu;
    for (EngineRow& row : shown.engines) {
      const auto same =
          std::ranges::find(fresh.engines, row.offer.id, [](const EngineRow& r) { return r.offer.id; });
      if (same != fresh.engines.end()) row.status = same->status;
    }
    shown.tier_line = i18n::tr_format("Estimated level: {}", tier_label(tier));
    shown.tier_detail = std::string(tier_summary(tier));
    shown.display_line = display_text(height, hertz);
  };
}

// What the assistant has chosen so far, written at each "Next", "Skip" or "Back".
void save_wizard_progress(const std::filesystem::path& engines_path, const std::filesystem::path& play_path,
                          const FirstRunView& shown, core::Settings& engines) {
  const auto log = log_channel("app");
  const Wizard& wizard = shown.wizard;
  PlaySettings saved;
  if (auto play = load_settings(play_path)) saved = std::move(*play);
  if (auto written = save_settings(play_path, wizard_play_settings(wizard, std::move(saved))); !written)
    log->warn("{}", written.error().detail);
  engines.first_run_step = std::max(engines.first_run_step, wizard.seen);
  if (auto written = core::save_settings(engines_path, engines); !written)
    log->warn("{}", written.error().detail);
}

// The bench screen: started on arriving there, bounded by the preferences, on the settings chosen so far
// (stability and the grade play during the trials); stopped when leaving it before its end.
void follow_bench(const EngineScreen& s, FirstRunView& shown, const std::filesystem::path& play_path,
                  Tier tier, const core::Settings& engines) {
  const Wizard& wizard = shown.wizard;
  if (current(wizard) != WizardStep::Bench) {
    if (shown.bench) shown.bench->cancel();
    return;
  }
  if (!bench_wanted(wizard)) {
    shown.bench.reset();
    return;
  }
  // On battery the card is throttled and the measure would not be followed: Auto measures on its own once
  // the PC is plugged in (auto_calibration.h), instead of minutes spent here for nothing.
  shown.bench_on_battery = on_battery();
  if (shown.bench_on_battery) {
    log_channel("app")->info("wizard, bench: on battery, Auto measures once on mains power");
    shown.bench.reset();
    return;
  }
  PlaySettings base;
  if (auto play = load_settings(play_path)) base = std::move(*play);
  base = wizard_play_settings(wizard, std::move(base));
  const std::filesystem::path data_dir = play_path.parent_path();
  // The engines ticked on the Engines screen, saved at the end: an RTX measures under the CUDA it will play,
  // not under the Vulkan of settings.toml before the assistant, which the first video would measure again.
  BenchPlan plan = screen_bench_plan(s.screen, s.paths, data_dir, settings_after(shown, engines));
  const int height = plan.display_height;
  shown.bench = std::make_shared<WizardBench>(std::move(plan), height, tier);
  shown.bench->start(base, calibration_wish(wizard));
}

// The assistant's finished calibration; nothing if it did not measure, was cancelled or failed.
std::optional<MachineCalibration> wizard_calibration(const FirstRunView& view) {
  if (!view.bench || skipped(view.wizard, WizardStep::Bench)) return std::nullopt;
  auto result = view.bench->result();
  if (!result) return std::nullopt;
  if (!*result) {
    log_channel("app")->warn("wizard, bench: {}; the estimate stays", result->error().detail);
    return std::nullopt;
  }
  return std::move(**result);
}

// The end of the assistant: settings (the calibrated Auto, or estimated for the card) and registration.
void finish_wizard(const EngineScreen& s, const FirstRunView& view, core::Settings& engines,
                   const std::filesystem::path& play_path) {
  const auto log = log_channel("app");
  const Wizard& wizard = view.wizard;
  engines = wizard_settings(std::move(engines));
  PlaySettings chosen_play;
  if (auto play = load_settings(play_path)) chosen_play = std::move(*play);
  const std::optional<MachineCalibration> calibration = wizard_calibration(view);
  chosen_play = settings_after_bench(wizard_play_settings(wizard, std::move(chosen_play)), calibration,
                                     calibration && view.bench->flicker_dropped());
  if (calibration) log->info("machine calibration: {}", calibration_notice(*calibration));
  // The bench cancelled or failed: Auto keeps the estimate and does not measure on its own before a week
  // (auto_calibration.h).
  if (bench_wanted(wizard) && !calibration && !view.bench_on_battery) {
    engines.calibration_postponed = today_days();
    engines.calibration_postponed_display =
        display_key(display_height(s.screen.window()), display_refresh_hz(s.screen.window()));
  }
  if (calibration) {
    engines.calibration_postponed = 0;
    engines.calibration_postponed_display.clear();
  }
  integrate(s.paths, wizard, engines);
  for (const std::string& line : wizard_summary(wizard)) log->info("wizard: {}", line);
  if (auto written = save_settings(play_path, chosen_play); !written) log->warn("{}", written.error().detail);
  if (auto written = core::save_settings(s.engines_path, engines); !written)
    log->warn("{}", written.error().detail);
}

}  // namespace

// --- The assistant ---

std::expected<bool, Refusal> run_engine_screen(const EngineScreen& s, core::Settings& engines,
                                               bool during_playback, std::size_t& next_key,
                                               SnapshotPlan& snapshot) {
  const auto log = log_channel("app");
  const GpuFacts gpu = gpu_facts(s.screen);
  log->info("wizard: {}", gpu_line(gpu));
  // The language from before the assistant: chosen at the Welcome screen, applied live, it comes back if
  // cancelled.
  const i18n::Language language_before = i18n::language();
  const EnginesHere here = engines_here(s.paths);
  FirstRunView view = first_run_view(gpu, here, engines);
  const std::filesystem::path play_path = paths::play_settings(s.engines_path.parent_path());
  view.during_playback = during_playback;
  const TierEstimate estimate = estimate_tier(gpu);
  const bool from_start = s.options.first_run || s.restart_wizard;
  view.facts.hdr_display = s.screen.hdr_output();  // "HDR colours" is only offered to a screen in HDR
  view.wizard = begin_wizard(view.facts, from_start ? 0 : engines.first_run_step);
  view.tier_line = i18n::tr_format("Estimated level: {}", tier_label(estimate.tier));
  view.tier_detail = std::string(tier_summary(estimate.tier));
  host_notes(view, gpu, s.screen.window());
  view.retranslate = retranslation(gpu, here, engines, estimate.tier, display_height(s.screen.window()),
                                   display_refresh_hz(s.screen.window()));
  start_from_saved(view.wizard, play_path);
  if (view.wizard.at == 0) keep_before_wizard(play_path);
  const auto on_step = [&](FirstRunView& shown) {
    if (!during_playback) save_wizard_progress(s.engines_path, play_path, shown, engines);
    follow_bench(s, shown, play_path, estimate.tier, engines);
  };
  int furthest = engines.first_run_step;
  auto chosen_view =
      welcome(s.screen, s.ui, std::move(view), s.options, next_key, snapshot, furthest, on_step);
  if (!chosen_view) return std::unexpected(std::move(chosen_view.error()));
  if (!*chosen_view) {
    // Closed along the way: the assistant will resume after the last screen seen.
    if (!during_playback && furthest > engines.first_run_step) {
      engines.first_run_step = furthest;
      if (auto written = core::save_settings(s.engines_path, engines); !written)
        log->warn("{}", written.error().detail);
    }
    return false;
  }
  if ((*chosen_view)->cancelled) {
    i18n::set_language(language_before);
    return true;
  }
  engines = settings_after(**chosen_view, engines);
  finish_wizard(s, **chosen_view, engines, play_path);
  log->info("engines chosen: {}", chosen_line(engines));
  return true;
}

// --- Backend library ---

std::vector<std::filesystem::path> backend_candidates(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> out;
  for (const std::filesystem::path& backend : paths.backends) {
    if (engine_of_library(backend)) out.push_back(backend);
  }
  return out;
}

std::vector<core::EngineId> installed_switchable(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> present = backend_candidates(paths);
  std::error_code error;
  std::erase_if(present,
                [&](const std::filesystem::path& path) { return !std::filesystem::exists(path, error); });
  return switchable_engines(present);
}

std::expected<std::shared_ptr<BackendLibrary>, Refusal> open_backend(const PlayerPaths& paths,
                                                                     const core::Settings& engines,
                                                                     const gpu::BackendInit& probe) {
  const std::vector<std::filesystem::path> candidates = preferred_first(backend_candidates(paths), engines);
  // Loading a backend and creating the trial instance can take several seconds: on a thread, the window
  // pumped. Copies: the close button leaves this thread to its fate, the caller gets control back
  // (pumped_task.h).
  auto library = run_pumped<std::shared_ptr<BackendLibrary>>(
      "backend", [within = backends_within(candidates, engines), probe] {
        return BackendLibrary::choose(within, probe);
      });
  // A preferred engine that refuses the device gives up its place quietly: its reason goes to the log.
  if (library) note_engine_facts(core::to_utf8((*library)->path().filename()), (*library)->passed_over());
  if (library && !(*library)->passed_over().empty())
    log_channel("app")->warn("engines: refusals before {}:{}", core::to_utf8((*library)->path().filename()),
                             (*library)->passed_over());
  return library;
}

// --- Engine switch during playback ---

std::expected<bool, Refusal> handle_engine_change(Player& p, const EngineChange& request) {
  const auto log = log_channel("app");
  const EngineScreen screen{.screen = p.screen,
                            .ui = p.ui,
                            .options = p.options,
                            .paths = p.paths,
                            .engines_path = paths::engine_settings(p.settings_path.parent_path()),
                            .restart_wizard = true};
  const auto* use = std::get_if<UseEngine>(&request);
  if (use != nullptr) {
    p.engines = using_engine(std::move(p.engines), use->id);
    if (auto written = core::save_settings(screen.engines_path, p.engines); !written)
      log->warn("{}", written.error().detail);
  } else {
    auto shown = run_engine_screen(screen, p.engines, true, p.next_key, p.snapshot);
    if (!shown) return std::unexpected(std::move(shown.error()));
    if (!*shown) return false;
  }
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading the engine"));
  const gpu::BackendInit probe{
      .render = &p.screen.device(), .cache_dir = p.paths.engines, .log = backend_log()};
  auto library = open_backend(p.paths, p.engines, probe);
  if (!library) {
    if (library.error().code == RefusalCode::DeviceLost || library.error().code == RefusalCode::Cancelled)
      return std::unexpected(std::move(library.error()));
    log->warn("engines: {}; {} stays in service", library.error().detail,
              core::to_utf8(p.library->path().filename()));
    p.notice = i18n::ui_tr("Engine unchanged: no other one opens (see log)");
    return true;
  }
  p.library = std::move(*library);
  log->info("engines: {}", core::to_utf8(p.library->path().filename()));
  const std::optional<core::EngineId> now = engine_of_library(p.library->path());
  const std::string name =
      now ? std::string(engine_label(*now)) : core::to_utf8(p.library->path().filename());
  if (use != nullptr && now != use->id) {
    // CUDA refused on a card that is not NVIDIA while an RTX is in the machine (laptop with two cards): the
    // cause is stated, with where to change it.
    const auto cards = p.screen.device_names();
    const bool rtx_elsewhere =
        use->id == core::EngineId::Cuda && gpu_facts(p.screen).vendor != GpuVendor::Nvidia &&
        std::ranges::any_of(cards, [](const std::string& card) { return card.contains("RTX"); });
    p.notice = rtx_elsewhere ? i18n::ui_tr_format(
                                   "{} does not open on this GPU: choose the NVIDIA card in "
                                   "Settings > Video > General ({} stays active)",
                                   engine_label(use->id), name)
                             : i18n::ui_tr_format("{} does not open on this GPU: {} stays active",
                                                  engine_label(use->id), name);
  } else {
    p.notice = i18n::ui_tr_format("Engine: {}", name);
  }
  return true;
}

std::string fallback_note(const core::Settings& engines, const std::filesystem::path& library,
                          const GpuFacts& gpu, std::optional<RefusalCode> refused) {
  const std::optional<core::EngineId> preferred = engines.preferred[usage(core::Usage::Upscale)];
  const std::optional<core::EngineId> in_use = engine_of_library(library);
  if (!preferred || !in_use || preferred == in_use) return {};
  if (*preferred == core::EngineId::Cuda) {
    if (const std::string problem = cuda_driver_problem(gpu); !problem.empty())
      return i18n::tr_format("{}: {} replaces it.", problem, engine_label(*in_use));
  }
  // The driver refused by the engine's runtime (cudaErrorInsufficientDriver): the action that helps.
  if (refused == RefusalCode::SdkRejected)
    return i18n::tr_format("{} needs a newer graphics driver: update it. {} replaces it until then.",
                           engine_label(*preferred), engine_label(*in_use));
  return i18n::tr_format("{} is chosen but does not open on this GPU (see log): {} replaces it.",
                         engine_label(*preferred), engine_label(*in_use));
}

}  // namespace kirari::app::play
