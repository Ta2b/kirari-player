// The assistant in the player's window (engine_screen.h): screen loop, saving the choices, system
// integration, opening the backend and switching engine during playback.
#include "app/play/ui/engine_screen.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/crash_dump.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/screen/host_facts.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_screen.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/show_errors.h"
#include "app/play/ui/visible_error.h"
#include "app/play/ui/wizard.h"
#include "app/play/ui/wizard_screens.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "core/clock.h"
#include "core/file_sync.h"
#include "core/keys.h"
#include "core/log.h"
#include "core/text_file.h"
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
  explicit KeyboardNav(PlayerUi& ui) : ui_(ui) { ui_.set_keyboard_nav(true, true); }
  ~KeyboardNav() { ui_.set_keyboard_nav(false); }
  KeyboardNav(const KeyboardNav&) = delete;
  KeyboardNav& operator=(const KeyboardNav&) = delete;

 private:
  PlayerUi& ui_;
};

// One round of the window's events. During a measure, a mouse move neither wakes the screen nor counts as
// activity. true: an event other than a mouse move (measuring_frame_due).
bool poll_welcome(PlayerUi& ui, DeferredDrops& drops, const core::KeyMap& keys, bool measuring,
                  std::int64_t& last_event_us, std::vector<Input>& actions) {
  SDL_Event event;
  bool pressed = false;
  while (SDL_PollEvent(&event)) {
    const bool motion = event.type == SDL_EVENT_MOUSE_MOTION;
    pressed = pressed || !motion;
    if (!measuring || !motion) last_event_us = host_now_us();
    if (drops.keep(event)) continue;
    if (ui.handle(event, host_now_us(), actions)) continue;
    if (auto key = input_of(event, keys)) actions.push_back(*key);
  }
  return pressed;
}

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
  std::int64_t last_shown_us = 0;
  const KeyboardNav nav(ui);
  ShowErrors errors("wizard");
  DeferredDrops drops;  // the video of a second launch waits for the end of the assistant
  while (!view.done && !view.cancelled) {
    // Each "Next", "Skip" or "Back" saves the choices made so far; "Start the calibration" starts it.
    if (view.wizard.at != at || view.bench_asked) {
      at = view.wizard.at;
      if (on_step) on_step(view);
    }
    for (; next_key < options.keys.size() && host_now_us() - started >= options.keys[next_key].first;
         ++next_key)
      press(options.keys[next_key].second, screen.window());
    // A measure running: frames are counted in its trials (measuring_frame_due).
    const bool measuring = view.bench && view.bench->started() && !view.bench->finished();
    const bool pressed = poll_welcome(ui, drops, keys, measuring, last_event_us, actions);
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
    const bool scripted = next_key < options.keys.size() || snapshot.path.has_value();
    if (!measuring || scripted || measuring_frame_due(host_now_us(), last_shown_us, pressed)) {
      last_shown_us = host_now_us();
      auto shown = screen.show(ShowRequest{.ui = ui.welcome(host_now_us(), view)});
      if (errors.ends(shown)) return std::unexpected(std::move(shown.error()));
    }
    // One frame every 16 ms (250 ms at rest), earlier if an event arrives.
    (void)SDL_WaitEventTimeout(nullptr, welcome_wait_ms(host_now_us() - last_event_us, scripted));
  }
  return view;
}

}  // namespace

std::int32_t welcome_wait_ms(std::int64_t since_event_us, bool scripted) {
  return scripted || since_event_us < kWelcomeIdleAfterUs ? kWelcomeFrameMs : kWelcomeIdleFrameMs;
}

// --- Assistant choices, saving and integration ---

namespace {

// What the assistant says about this host: the screen.
std::string display_text(int height, double hertz) {
  if (height <= 0) return {};
  // An unread frequency (0) is not stated: "0 Hz" would read as a screen turned off.
  return hertz > 0.0 ? i18n::tr_format("Display {}p · {:.0f} Hz", height, hertz)
                     : i18n::tr_format("Display {}p", height);
}

void host_notes(FirstRunView& view, SDL_Window* window) {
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

// The settings from before the assistant, kept when it started at the first screen (not when it resumes along
// the way: the copy of its real start stays), at its first write: an assistant opened then cancelled or
// closed before any choice leaves the copy of the last real one. General > Application > Advanced takes them
// back.
void keep_before_wizard(const std::filesystem::path& play_path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(play_path, error)) return;
  const std::filesystem::path copy = paths::play_before_wizard(play_path.parent_path());
  // Atomically: a power cut during the copy does not leave a cut copy that "Restore" would read as defaults.
  const auto text = core::read_text_file(play_path);
  const auto kept = text ? core::write_text_atomically(copy, *text) : std::expected<void, Refusal>();
  if (!text || !kept)
    log_channel("app")->warn("wizard: previous settings not kept ({})",  // i18n-ok: log
                             text ? kept.error().detail : text.error().detail);
}

// "Open with" and the default player, on a thread, the window pumped: under Linux update-desktop-database and
// xdg-mime take up to tens of seconds on a slow disk, and KDE would offer to kill the frozen window.
void integrate(const PlayerPaths& paths, const Wizard& wizard, core::Settings& engines, Controls& controls) {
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
    return just_registered ? default_once_registered(place, *just_registered) : choose_as_default(place);
  };
  const auto made = run_pumped<std::string>("default-player", make_default);
  if (made)
    log->info("default player: {}", *made);
  else
    log->warn("default player: {}", made.error().detail);
  // Said on the video, until seen: Windows' settings are in front of it, with what remains to do there.
  controls.defer(
      made ? i18n::Translated::data(*made)
           : i18n::ui_tr_format("Kirari is not the default video player: {}", visible_error(made.error())),
      true);
}

// The level estimated for this card, and what Auto plays there with the choices made so far (play.toml's for
// the screens not seen).
void level_notes(FirstRunView& shown, Tier tier, int height, const std::filesystem::path& play_path) {
  PlaySettings play;
  if (auto saved = load_settings(play_path)) play = std::move(*saved);
  play = wizard_play_settings(shown.wizard, std::move(play));
  shown.tier_line = i18n::tr_format("Estimated level: {}", tier_label(tier));
  shown.tier_detail = tier_summary(tier, height, play, shown.facts.hdr_display);
}

// The language changes live on the Welcome screen: the texts already made are remade in the new one. The data
// (card, engines, screen) are copied here, the view going elsewhere; the level follows the engines ticked.
std::function<void(FirstRunView&)> retranslation(GpuFacts gpu, EnginesHere here, core::Settings saved,
                                                 int height, double hertz, std::filesystem::path play_path) {
  return [gpu = std::move(gpu), here, saved = std::move(saved), height, hertz,
          play_path = std::move(play_path)](FirstRunView& shown) {
    const FirstRunView fresh = first_run_view(gpu, here, saved);
    shown.gpu = fresh.gpu;
    for (EngineRow& row : shown.engines) {
      const auto same =
          std::ranges::find(fresh.engines, row.offer.id, [](const EngineRow& r) { return r.offer.id; });
      if (same != fresh.engines.end()) row.status = same->status;
    }
    level_notes(shown, wizard_tier(gpu, here, settings_after(shown, saved)), height, play_path);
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
  if (auto written = save_settings(play_path, wizard_progress_settings(wizard, std::move(saved))); !written)
    log->warn("{}", written.error().detail);
  engines.first_run_step = std::max(engines.first_run_step, wizard.seen);
  if (auto written = save_engine_settings(engines_path, engines); !written)
    log->warn("{}", written.error().detail);
}

// The calibration screen: nothing measured on arriving there, only after "Start the calibration", bounded by
// the tastes, on the settings chosen so far (stability and the grade play during the trials); stopped when
// leaving it before its end.
void follow_bench(const EngineScreen& s, FirstRunView& shown, const std::filesystem::path& play_path,
                  Tier tier, const core::Settings& engines) {
  const Wizard& wizard = shown.wizard;
  const bool asked = std::exchange(shown.bench_asked, false);
  if (current(wizard) != WizardStep::Bench) {
    leave_bench(shown);
    return;
  }
  // On battery the card is throttled and the measure would not be followed: the button waits for mains power
  // (read again on the screen every few seconds).
  shown.bench_on_battery = on_battery();
  shown.battery_read_us = host_now_us();
  const std::filesystem::path data_dir = play_path.parent_path();
  // The settings the trials play: play.toml with the assistant's choices (stability and the grade included).
  PlaySettings base;
  if (auto play = load_settings(play_path)) base = std::move(*play);
  base = wizard_play_settings(wizard, std::move(base));
  // A measure finished with other tastes, or that played other settings, is not this measure.
  const auto stale = [&] {
    return shown.bench->wish() != calibration_wish(wizard) || !shown.bench->measured_as(base);
  };
  // What Auto plays without a new measure, with the engines ticked: said beside the ways, on arrival as after
  // a stop or a failure ("Measure without stabilization" changes the choices).
  CalibrationHost host = calibration_host(shown.card, s.screen.window(), nullptr, std::nullopt,
                                          settings_after(shown, engines), s.paths);
  host.kernel_check = base.kernel_check;
  host.fast_precision = base.fast_precision;
  auto read = load_calibration_at(data_dir, host.display_height, host.display_hz);
  const auto measured = read ? std::optional(std::move(*read)) : std::nullopt;
  shown.profile_followed = profile_followed(measured, host, base);
  shown.profile_kept = profile_kept(measured, host, base);
  if (!asked) {
    back_on_bench(shown, shown.bench && stale());
    return;
  }
  if (!bench_wanted(wizard) || shown.bench_on_battery) {
    // Asked but not started (on battery, nothing ticked): the old result does not stand for these choices.
    if (shown.bench && stale()) shown.bench.reset();
    return;
  }
  // The engines the assistant chose, saved at the end: an RTX measures under the CUDA it will play, not under
  // the Vulkan of settings.toml before the assistant.
  BenchPlan plan =
      calibration_plan(s.screen, s.paths, data_dir, shown.facts.hdr_display, settings_after(shown, engines));
  // Written by finish_wizard if the measure is kept: "Cancel" or the estimate leave the profile as it was.
  plan.write_profile = false;
  const int height = plan.display_height;
  log_channel("app")->info("wizard: calibration started by the user");
  shown.bench = std::make_shared<CalibrationRun>(std::move(plan), height, tier);
  shown.bench->start(base, calibration_wish(wizard));
  shown.report_copied = false;
}

// The assistant's finished calibration; nothing if it did not measure, was stopped or failed.
std::optional<MachineCalibration> wizard_calibration(const FirstRunView& view) {
  if (!view.bench || skipped(view.wizard, WizardStep::Bench)) return std::nullopt;
  auto result = view.bench->result();
  if (!result) return std::nullopt;
  if (!*result) {
    log_channel("app")->warn("wizard, calibration: {}; the estimate stays", result->error().detail);
    return std::nullopt;
  }
  return std::move(**result);
}

// The end of the assistant: settings (the calibrated Auto, the estimated Auto, or Custom settings by hand)
// and registration. Without a calibration, nothing asks for one: Calibrate now stays in Video > General.
void finish_wizard(const EngineScreen& s, const FirstRunView& view, core::Settings& engines,
                   const std::filesystem::path& play_path) {
  const auto log = log_channel("app");
  const Wizard& wizard = view.wizard;
  engines = wizard_settings(std::move(engines));
  PlaySettings chosen_play;
  if (auto play = load_settings(play_path)) chosen_play = std::move(*play);
  std::optional<MachineCalibration> calibration = wizard_calibration(view);
  chosen_play = settings_after_calibration(wizard_play_settings(wizard, std::move(chosen_play)), calibration);
  if (calibration && calibration->on_battery) {
    // Auto would not follow it, and it would replace this display's profile measured on mains power.
    log->info("machine calibration on battery: this display's profile is left as it was");
  } else if (calibration) {
    log->info("machine calibration: {}", calibration_notice(*calibration));
    // The profile the calibrated Auto follows, written now that the measure is kept (follow_bench).
    if (auto saved = save_calibration(
            calibration_file(play_path.parent_path(), calibration->display_height, calibration->display_hz),
            *calibration);
        !saved) {
      log->warn("calibration.toml: {}", saved.error().detail);
      // Said on the next screen: the assistant closes here.
      calibration->unsaved = true;
      s.ui.controls().defer(i18n::Translated::data(result_note(*calibration)));
    }
  }
  if (!calibration && wizard.by_hand) {
    // The engine the by-hand chain will play under: its level, not the table's CUDA rank, frozen in Custom.
    const GpuFacts gpu = gpu_facts(s.screen);
    const EnginesHere here = engines_here(s.paths);
    chosen_play =
        settings_by_hand(std::move(chosen_play),
                         machine_of(s.screen.window(), wizard_tier(gpu, here, engines), nullptr, std::nullopt,
                                    matrix_units(gpu), plays_on_cuda(gpu, here, engines)));
    log->info("wizard: settings by hand, Custom from the estimate for this card");
  }
  integrate(s.paths, wizard, engines, s.ui.controls());
  for (const std::string& line : wizard_summary(wizard)) log->info("wizard: {}", line);
  if (auto written = save_settings(play_path, chosen_play); !written) log->warn("{}", written.error().detail);
  if (auto written = save_engine_settings(s.engines_path, engines); !written)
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
  note_crash_stage("setup assistant");
  // The language from before the assistant: chosen at the Welcome screen, applied live, it comes back if
  // cancelled.
  const i18n::Language language_before = i18n::language();
  const EnginesHere here = engines_here(s.paths);
  FirstRunView view = first_run_view(gpu, here, engines);
  const std::filesystem::path play_path = paths::play_settings(s.engines_path.parent_path());
  view.during_playback = during_playback;
  const bool from_start = s.options.first_run || s.restart_wizard;
  view.card = gpu;
  view.video_waiting = !during_playback && !s.options.file.empty();
  view.wizard = begin_wizard(view.facts, from_start ? 0 : engines.first_run_step);
  // Read again at each step: HDR may be turned on in the system, or the window moved, while the assistant is
  // open.
  const auto read_display = [&](FirstRunView& shown) {
    const auto saved = load_settings(play_path);
    follow_display(shown, saved ? saved->hdr_mode : HdrMode::Auto, s.options.sdr,
                   content_peak_nits(s.screen.window()));
  };
  read_display(view);
  host_notes(view, s.screen.window());
  view.retranslate = retranslation(gpu, here, engines, display_height(s.screen.window()),
                                   display_refresh_hz(s.screen.window()), play_path);
  view.retranslate(view);
  start_from_saved(view.wizard, play_path);
  bool keep_before = view.wizard.at == 0;
  const auto before_first_write = [&] {
    if (std::exchange(keep_before, false)) keep_before_wizard(play_path);
  };
  const auto on_step = [&](FirstRunView& shown) {
    if (!during_playback) {
      before_first_write();
      save_wizard_progress(s.engines_path, play_path, shown, engines);
    }
    read_display(shown);
    // The level of the engines ticked so far (CUDA unticked: Vulkan's level).
    const Tier tier = wizard_tier(gpu, here, settings_after(shown, engines));
    level_notes(shown, tier, display_height(s.screen.window()), play_path);
    follow_bench(s, shown, play_path, tier, engines);
  };
  int furthest = engines.first_run_step;
  auto chosen_view =
      welcome(s.screen, s.ui, std::move(view), s.options, next_key, snapshot, furthest, on_step);
  if (!chosen_view) return std::unexpected(std::move(chosen_view.error()));
  if (!*chosen_view) {
    // Closed along the way: the assistant will resume after the last screen seen.
    if (!during_playback && furthest > engines.first_run_step) {
      engines.first_run_step = furthest;
      if (auto written = save_engine_settings(s.engines_path, engines); !written)
        log->warn("{}", written.error().detail);
    }
    return false;
  }
  if ((*chosen_view)->cancelled) {
    i18n::set_language(language_before);
    return true;
  }
  engines = settings_after(**chosen_view, engines);
  before_first_write();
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

void note_unopened_engines(const Refusal& refused) {
  log_channel("app")->error("engines: none opens ({}): {}", name(refused.code), refused.detail);
  note_engine_facts("none", std::format("{}: {}", name(refused.code), refused.detail));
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
  // No engine opens (driver too old, module missing): the cause in the log and in the report, whose engine
  // facts would otherwise stay empty.
  if (!library && library.error().code != RefusalCode::Cancelled) note_unopened_engines(library.error());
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
  const core::Settings before = p.engines;
  if (use != nullptr) {
    p.engines = using_engine(std::move(p.engines), use->id);
  } else {
    auto shown = run_engine_screen(screen, p.engines, true, p.next_key, p.snapshot);
    if (!shown) return std::unexpected(std::move(shown.error()));
    if (!*shown) return false;
  }
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading the engine"));
  const gpu::BackendInit probe{
      .render = &p.screen.device(), .cache_dir = p.paths.engines, .log = backend_log()};
  auto library = open_backend(p.paths, p.engines, probe);
  const bool cut_short = !library && (library.error().code == RefusalCode::DeviceLost ||
                                      library.error().code == RefusalCode::Cancelled);
  const std::optional<core::EngineId> now = library ? engine_of_library((*library)->path()) : std::nullopt;
  // CUDA refused on a card that is not NVIDIA while an RTX is in the machine (laptop with two cards): the
  // cause is stated, with where to change it.
  const bool rtx_elsewhere = use != nullptr && use->id == core::EngineId::Cuda &&
                             gpu_facts(p.screen).vendor != GpuVendor::Nvidia &&
                             names_an_rtx(p.screen.device_names());
  if (use != nullptr) {
    // Cut short, the opening says nothing of the engine: the choice stays.
    if (cut_short ||
        keeps_engine_choice(use->id, now, library ? (*library)->passed_over_code() : std::nullopt,
                            rtx_elsewhere)) {
      if (auto written = save_engine_settings(screen.engines_path, p.engines); !written)
        log->warn("{}", written.error().detail);
    } else {
      p.engines = before;
    }
  }
  if (!library) {
    if (cut_short) return std::unexpected(std::move(library.error()));
    log->warn("engines: {}; {} stays in service", library.error().detail,
              core::to_utf8(p.library->path().filename()));
    p.add_notice(i18n::ui_tr("Engine unchanged: no other one opens (see log)"));
    return true;
  }
  p.library = std::move(*library);
  p.cuda_set_aside = false;
  log->info("engines: {}", core::to_utf8(p.library->path().filename()));
  const std::string name =
      now ? std::string(engine_label(*now)) : core::to_utf8(p.library->path().filename());
  if (use != nullptr && now != use->id) {
    p.add_notice(rtx_elsewhere ? i18n::ui_tr_format("{} does not open on this GPU: choose the NVIDIA card in "
                                                    "Settings > Video > General ({} stays active)",
                                                    engine_label(use->id), name)
                               : i18n::ui_tr_format("{} does not open on this GPU: {} stays active",
                                                    engine_label(use->id), name));
  } else {
    p.add_notice(i18n::ui_tr_format("Engine: {}", name));
  }
  return true;
}

std::string fallback_note(const core::Settings& engines, std::optional<core::EngineId> in_use,
                          const GpuFacts& gpu, std::optional<RefusalCode> refused) {
  const std::optional<core::EngineId> preferred = engines.preferred[usage(core::Usage::Upscale)];
  if (!preferred || !in_use || preferred == in_use) return {};
  if (*preferred == core::EngineId::Cuda) {
    if (const std::string problem = cuda_driver_problem(gpu); !problem.empty())
      return i18n::tr_format("{}: {} replaces it.", problem, engine_label(*in_use));
    if (!gpu.tensor_cores)
      return i18n::tr_format("CUDA is chosen but needs an NVIDIA RTX card: {} replaces it.",
                             engine_label(*in_use));
  }
  // The driver refused by the engine's runtime (cudaErrorInsufficientDriver): the action that helps.
  if (refused == RefusalCode::SdkRejected)
    return i18n::tr_format("{} needs a newer graphics driver: update it. {} replaces it until then.",
                           engine_label(*preferred), engine_label(*in_use));
  return i18n::tr_format("{} is chosen but does not open on this GPU (see log): {} replaces it.",
                         engine_label(*preferred), engine_label(*in_use));
}

}  // namespace kirari::app::play
