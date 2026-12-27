// "kirari play": the contract is in player.h. play() chains the launch (settings, screen, wizard, engines),
// then the videos, each one opened by run_chain (player_run.h) as many times as its settings ask.
#include "app/play/player/player.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/bench_events.h"
#include "app/play/bench/calibration_offer.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/backend_library.h"
#include "app/play/engines/engine_build.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/export/export_run.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_stats.h"
#include "app/play/live/chain_verdict.h"
#include "app/play/player/chain_end.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/crash_dump.h"
#include "app/play/player/drop_check.h"
#include "app/play/player/loop_watch.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/player_notices.h"
#include "app/play/player/player_probe.h"
#include "app/play/player/player_run.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/resource_usage.h"
#include "app/play/player/single_instance.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/look_catalog.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/session/list_tracker.h"
#include "app/play/session/resume.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/session.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings_options.h"
#include "app/play/system/update_thread.h"
#include "app/play/system/updater.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/calibration_screen.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/recent_list.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/update_screen.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/model_choice.h"
#include "chain/run/upscale_stage.h"
#include "core/ansi_path.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/settings.h"
#include "core/sha256.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "media/track.h"

namespace kirari::app::play {

// --- Small steps of play() ---

namespace {

// The window's title: the player's name, and the video's when there is one.
std::string window_title(const std::filesystem::path& file) {
  if (file.empty()) return "Kirari Player";
  return std::format("Kirari Player — {}", recent_title(file));
}

// A configuration file the player did not understand will be rewritten at the next settings change: it is set
// aside first ("name.invalid-YYYYMMDD-HHMMSS"), so that no valid setting it contained is lost without a
// copy. An unreadable file (lock, permissions) is not moved: load_settings and save_settings leave it intact,
// and the session says so. Returns the message to show on the home screen.
std::string set_aside(const std::filesystem::path& path, const Refusal& why) {
  std::error_code error;
  if (why.code == RefusalCode::FileUnreadable)
    return i18n::tr_format(
        "{} cannot be read: this session starts from the default settings. Only what you change is saved, "
        "once the file reads again",
        core::to_utf8(path.filename()));
  if (!std::filesystem::exists(path, error)) return {};
  const std::filesystem::path aside = invalid_copy_name(path);
  std::filesystem::rename(path, aside, error);
  if (error) {
    log_channel("app")->warn("{}: cannot set it aside ({})", core::to_utf8(path.filename()), error.message());
    return {};
  }
  log_channel("app")->warn("{} set aside in {}", core::to_utf8(path.filename()),
                           core::to_utf8(aside.filename()));
  prune_invalid_copies(path, aside);
  return i18n::tr_format("{} was invalid: copy kept as {}", core::to_utf8(path.filename()),
                         core::to_utf8(aside.filename()));
}

// A play.toml from before the Auto stages kept the assistant's tastes in its calibrations only: they become
// auto_sharper and auto_smoother once, before Auto rebuilds a chain.
void migrate_auto_stages(const std::filesystem::path& settings_path, PlaySettings& saved) {
  if (names_key(settings_path, "video", "auto_smoother") || names_key(settings_path, "video", "auto_sharper"))
    return;
  const CalibrationWish older = wish_of(load_calibrations(settings_path.parent_path()));
  if (older == CalibrationWish{}) return;
  saved.auto_sharper = older.span;
  saved.auto_smoother = older.rife;
  log_channel("app")->info("play.toml: Auto stages taken from the calibration (SPAN {}, RIFE {})", older.span,
                           older.rife);
  if (auto written = save_settings(settings_path, saved); !written)
    log_channel("app")->warn("{}", written.error().detail);
}

// play.toml, with the notice of the faulty values the default replaced added to the startup notes.
std::expected<PlaySettings, Refusal> load_with_notes(const std::filesystem::path& path,
                                                     std::vector<std::string>& notes) {
  std::vector<std::string> ignored;
  auto loaded = load_settings(path, &ignored);
  if (std::string note = ignored_values_note(ignored); !note.empty()) notes.push_back(std::move(note));
  if (loaded) migrate_auto_stages(path, *loaded);
  return loaded;
}

// The same at launch, in the language it asks for; a file that does not read is set aside for the defaults.
// The crash of the last session is said here too, in that language.
PlaySettings load_at_launch(const std::filesystem::path& path, std::vector<std::string>& notes) {
  auto saved = load_with_notes(path, notes);
  i18n::set_language(interface_language(saved ? saved->language : kSystemInterfaceLanguage));
  if (previous_session_crashed())
    notes.emplace_back(
        i18n::tr("The player stopped abruptly last time. To report it: Settings > General > Application."));
  if (saved) return std::move(*saved);
  log_channel("app")->warn("{}; default settings", saved.error().detail);
  notes.push_back(set_aside(path, saved.error()));
  return {};
}

// Another engine was asked for during playback (before: the one that played). The library open now answers
// for that choice, even as its replacement: machine_now and the next video read it. A preset follows its
// engine.
void follow_engine(const Player& player, const EngineChange& request, std::optional<core::EngineId> before,
                   Reopen& reopen, std::optional<core::EngineId>& library_wanted) {
  library_wanted = player.engines.preferred[static_cast<std::size_t>(core::Usage::Upscale)];
  if (rebuilds_preset(request, before, engine_of_library(player.library->path()))) reopen.rederive = true;
}

// The wizard rerun during playback wrote play.toml (languages, updates, calibrated chain). The video reopens
// like a file being opened, at the same place: settings read again, preset replayed, and neither the old
// chain in memory (Reopen::settings_written) nor its shortcuts change its choices. tracks: its dropped
// subtitles.
void follow_wizard(Player& player, const EngineChange& request, Reopen& reopen,
                   const std::filesystem::path& file, std::optional<RelaunchTracks>& tracks) {
  if (!std::holds_alternative<OpenWizard>(request)) return;
  reopen.next_file = file;
  reopen.next_start_us = reopen.position_us;
  reopen.next_paused = reopen.paused;
  reopen.settings_written = true;
  player.kept.shortcuts = {};
  tracks = tracks_after_wizard(player.relaunch_tracks());
}

// Does the preset build its chain again: for another screen or engine (Reopen::rederive), or because "Check
// the kernels" changed, with which Auto follows the calibration or no longer does? checks: those machine_now
// compares the calibration with, brought up to date.
bool rebuilds_chain(const Reopen& reopen, bool& checks) {
  const bool changed = std::exchange(checks, reopen.settings.kernel_check) != reopen.settings.kernel_check;
  return changed || reopen.rederive;
}

// Reopened under another preset, or the same one for another machine. Custom keeps the preset it comes from.
void refit(KeptChoices& kept, PresetFit fit) {
  if (fit.preset != Preset::Custom) kept.fit = std::move(fit);
}

// The playback's settings into play.toml, without the session shortcuts.
void save_playing(const Player& player, const PlaySettings& settings) {
  if (auto written = save_settings(player.settings_path, settings_kept(player, player.kept, settings));
      !written)
    log_channel("app")->warn("{}", written.error().detail);
}

// Before another video: the current chain into play.toml.
void save_before_next(Player& player, const Reopen& reopen, const PlaySettings& settings) {
  if (!reopen.settings_written) save_playing(player, settings);
  player.unsaved.reset();
}

// What was applied from the menu before the chain opened (outcome: what run_chain returned) is written now
// when the user closes the window, or opens the assistant, which starts from play.toml. A chain that does not
// open on its own writes nothing (Player::unsaved).
void save_before_leaving(Player& player, const std::expected<std::optional<Reopen>, Refusal>& outcome,
                         const PlaySettings& asked) {
  if (outcome && *outcome) {
    const std::optional<EngineChange>& request = (*outcome)->engines;
    if (request && std::holds_alternative<OpenWizard>(*request))
      save_before_next(player, **outcome, (*outcome)->settings);
    return;
  }
  if (!outcome && outcome.error().key != kWindowClosedKey) return;
  if (const auto left = player.loading.left_by_close(player.unsaved, asked)) save_playing(player, *left);
}

// The options that still give their setting: a chain built again must not undo what the menu changed.
PlayOptions holding(const Player& player, const PlaySettings& settings) {
  return without_options(player.options, options_left(player.kept, settings, player.started, player.options));
}

// The settings the video opens with, as save_playing would write them: an option of this launch is not a
// change to a play.toml that could not be read.
void note_opening(const std::filesystem::path& settings_path, const PlaySettings& kept,
                  const PlaySettings& from_file, const PlaySettings& started,
                  const PlayOptions& file_options) {
  note_session_start(settings_path, settings_to_save(kept, from_file, started, file_options));
}

// "Calibrate now" in playback: the chain is closed, its video memory freed; the calibration measures the
// machine alone, then playback resumes with what it kept, Auto adapted to this video (machine_now reads the
// new profile). The window closed meanwhile: what the screen left is written, and false.
bool calibrate_in_playback(Player& player, PlaySettings& settings, const auto& machine_now,
                           const core::SourceInfo& source, const PlayOptions& file_options) {
  note_crash_stage("calibrating in playback");
  const PlaySettings before = settings;
  const CalibrationOutcome calibrated =
      calibrate_on_screen(player.screen, player.ui, player.paths, player.settings_path.parent_path(),
                          settings, player.options.sdr);
  settings =
      settings_for(with_chain(calibrated.settings, apply_preset(calibrated.settings, machine_now(), source)),
                   file_options);
  follow_menu(player.kept, before, settings);  // the calibrated chain takes the place of a shortcut's
  if (calibrated.closed) save_playing(player, settings);
  return !calibrated.closed;
}

// A video dropped before the export or during it plays now, in place of the exported one; one the disk
// refuses is said when playback resumes.
void open_held_drop(Player& player, Reopen& outcome) {
  auto answer = player.drop_check.wait();
  if (!answer) return;
  if (answer->refused)
    player.add_notice(refused_drop_text(answer->video, *answer->refused));
  else
    outcome.next_file = std::move(answer->video);
}

// The update "Restart to install" asked for is prepared before the window goes. False: the window closed.
bool prepares_update(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                     const std::filesystem::path& settings_path) {
  return prepare_asked_update({.screen = screen, .ui = ui, .paths = paths, .settings_path = settings_path});
}

// The home screen left without a video: closed, or for a restart ("Restart to install", among others).
std::expected<void, Refusal> leave_home(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                        const std::filesystem::path& settings_path) {
  const bool restarts = paths.relaunch != nullptr && *paths.relaunch;
  if (restarts && !prepares_update(screen, ui, paths, settings_path)) withdraw_relaunch(paths);
  return {};
}

// After a chain closed for the export or for a restart: true when the player stops there. A setting applied
// at launch (card, engines) writes play.toml, then restarts on this video, at this instant.
bool leaves_after(Player& player, const PlayerPaths& paths, Reopen& outcome,
                  const std::filesystem::path& file) {
  if (outcome.export_job) {
    player.drop_check.hold(true);
    const ExportOutcome exported = [&] {
      const AwakeWhile awake;  // neither sleep nor screen off during an export, as during a build
      note_crash_stage(std::format("exporting {}", core::to_utf8(file.filename())));
      return run_export(player, *outcome.export_job);
    }();
    player.drop_check.hold(false);
    player.quit = exported.end == ExportEnd::Quit;
    if (player.quit) return true;
    // Said on the video that plays next, whichever it is. An export runs alone: what it left out, or why it
    // stopped, waits for the user, unless the user has just cancelled it.
    player.ui.controls().defer(exported.notice, exported.end != ExportEnd::Cancelled);
    open_held_drop(player, outcome);
  }
  if (!outcome.restart || paths.relaunch == nullptr) return false;
  save_before_next(player, outcome, outcome.settings);
  player.quit = true;
  if (!prepares_update(player.screen, player.ui, paths, player.settings_path)) return true;
  ask_relaunch(paths, file, outcome.position_us, outcome.paused, RelaunchReason::Settings,
               player.relaunch_tracks());
  return true;
}

// SDL turns off the screensaver as soon as it opens; the home screen and the wizard let it act, playback
// turns it off while a video advances (sleep_watch.h).
void allow_screensaver() {
  if (!SDL_EnableScreenSaver()) log_channel("app")->warn("screen saver: {}", SDL_GetError());
}

// One more notice ahead of those of the video that opens, once: first is emptied.
void announce_first(i18n::Translated& notice, i18n::Translated& first) {
  notice = joined_notices(first, notice);
  first = {};
}

// Announced once per launch, not at each video.
struct Announced {
  bool machine = false;  // what this card and this display call for
};

// The calibrated profile no longer fits this machine (calibration_offer.h): Auto plays the card's estimate,
// said once per change, when a video opens; nothing blocks the episode.
void announce_profile(Player& player, const PlaySettings& saved, const CalibrationHost& host) {
  if (saved.preset != Preset::Auto) return;  // Custom and the fixed presets do not follow the profile
  const std::filesystem::path data_dir = player.settings_path.parent_path();
  std::optional<MachineCalibration> measured;
  if (auto loaded = load_calibration_at(data_dir, host.display_height, host.display_hz))
    measured = std::move(*loaded);
  const WantedMeasure wanted = wanted_of(saved);
  const ProfileState state = profile_state(measured, host, wanted);
  if (!machine_changed(state)) return;
  const std::filesystem::path file = paths::notices(data_dir);
  const std::string key = change_key(state, host, measured);
  if (load_noticed(file) == key) return;
  if (auto written = save_noticed(file, key); !written)
    log_channel("app")->warn("{}", written.error().detail);
  log_channel("app")->info("calibration: the profile no longer fits ({}), announced once", key);
  player.add_notice(i18n::ui_tr_format(
      "{} Auto plays the estimate for this card meanwhile; Calibrate now is in Video > General.",
      profile_reason(state, measured, host, wanted)));
}

// An update installed or undone, a version ready to install, or a newer version the launch screen did not
// offer; an engine this card was never offered, ahead of a profile that no longer fits: calibrating comes
// after that choice. A scripted run (a trial of the calibration, a snapshot) uses up no offer.
void announce_once(Player& player, Announced& announced, UpdateNews& news, UpdateMode mode,
                   const PlaySettings& saved, const CalibrationHost& host, const GpuFacts& gpu,
                   bool scripted) {
  player.update_news = &news;
  if (auto notice = take_update_notice(news, mode)) player.add_notice(*notice);
  if (!announced.machine) {
    announced.machine = true;
    if (!scripted) {
      const std::filesystem::path notices = paths::notices(player.settings_path.parent_path());
      const EnginesHere here = engines_here(player.paths);
      player.add_notice(engine_offer(notices, gpu, here, player.engines));
      player.add_notice(idle_rtx_notice(notices, gpu, player.screen.device_names(), here, player.engines));
    }
    announce_profile(player, saved, host);
  }
}

// The resume point: settings.toml ([playback] resume_position) allows it, and --no-resume sets it aside for
// one playback. A start already chosen (an instant given, a next episode) stays.
std::int64_t resume_point(Player& player, const PlayOptions& options,
                          const std::filesystem::path& settings_path, std::int64_t start_us, bool forced) {
  if (!options.resume || !player.engines.resume_position) return start_us;
  player.resume_path = paths::resume(settings_path.parent_path());
  if (start_us != 0 || forced) return start_us;
  const auto at = resume_from(player.resume_path, options.file);
  if (!at) return start_us;
  player.resumed = true;
  log_channel("app")->info("resuming at {}", format_position(*at));
  return *at;
}

// A lost GPU (TDR, Xid, sleep) does not come back in this process; the player relaunches itself once, in
// playback as on the home screen or when the engines open, and says so. A second loss within the minute of
// the relaunch stops playback with the message (LossRight): the home screen cannot draw on the lost device.
// The --relaunched argument says so even when relaunch.txt could not be written (full disk).
struct LossRelaunch {
  const PlayerPaths& paths;
  PlayerUi& ui;  // its bar holds the mute
  LossRight right;

  LossRelaunch(const PlayerPaths& at, PlayerUi& player_ui, const PlayOptions& options,
               const std::optional<RelaunchTarget>& reopened, std::int64_t now_s)
      : paths(at), ui(player_ui), right(loss_right(options, reopened, now_s)) {}

  // True if the player relaunches: play() then returns without an error.
  bool operator()(const Refusal& refused, const std::filesystem::path& file,
                  std::optional<std::int64_t> start_us, bool paused, RelaunchTracks tracks = {}) const {
    if (refused.code != RefusalCode::DeviceLost) return false;
    // Our kernels crashed, or the device was lost twice with the same CUDA chain (run_chain, keep_cuda_loss):
    // the relaunch says so, its chain plays under Vulkan.
    const RelaunchReason reason = loss_reason(refused);
    if (!right.allows(reason, core::unix_now_s())) return false;
    // Already asked by run_chain before its teardown, for the same reason: relaunch.txt is not written again.
    const bool asked = paths.relaunch != nullptr && *paths.relaunch && paths.relaunch_reason != nullptr &&
                       *paths.relaunch_reason == relaunched_for(reason);
    tracks.muted = ui.controls().muted();
    if (!asked && !ask_relaunch(paths, file, start_us, paused, reason, tracks)) return false;
    log_channel("app")->error("{}; the player restarts", refused.detail);
    return true;
  }
};

// Said in play.toml's language, set before, not in the module's (English); empty if the given file reads.
std::string unreadable_text(const std::filesystem::path& file, const std::optional<Refusal>& why) {
  if (!why) return {};
  return i18n::tr_format("\"{}\" could not be opened: {}", core::to_utf8(file.filename()),
                         visible_error(*why));
}

// The files set aside at startup, in one line.
std::string joined_notes(const std::vector<std::string>& notes) {
  std::string line;
  for (const std::string& note : notes) {
    if (note.empty()) continue;
    line += line.empty() ? note : " · " + note;
  }
  return line;
}

// The resume position (resume_from) is only read further down: the relaunch computes it here, otherwise the
// reopened video would start again from 0:00 (the relaunch target always counts as "forced").
std::int64_t relaunch_position(const std::optional<std::int64_t>& forced_start,
                               const PlayOptions& file_options, const core::Settings& engines,
                               const std::filesystem::path& settings_path,
                               const std::filesystem::path& file) {
  if (forced_start) return *forced_start;
  if (file_options.resume && engines.resume_position) {
    if (const auto at = resume_from(paths::resume(settings_path.parent_path()), file)) return *at;
  }
  return file_options.start_us;
}

// A video that does not open brings back to the home screen with the reason. The position and pause forced
// for it (relaunch, assistant) must not carry over to the next video chosen there.
std::string drop_unopened(std::filesystem::path& file, const Refusal& refused,
                          std::optional<std::int64_t>& forced_start, bool& forced_paused) {
  std::string problem = i18n::tr_format("\"{}\" could not be opened: {}", core::to_utf8(file.filename()),
                                        visible_error(refused));
  file.clear();
  forced_start.reset();
  forced_paused = false;
  return problem;
}

// Where --start places the launch's video, for a relaunch before it opens; nothing: the resume point.
std::optional<std::int64_t> asked_start(const PlayOptions& options) {
  return options.start_us > 0 ? std::optional(options.start_us) : std::nullopt;
}

// The screen just opened. Which card, among which, and its driver: in the log from the launch on, and in the
// report. A crash before the first video, or a player opened again only to report one, has no other line
// about them.
void note_screen(const PlaceboScreen& screen) {
  set_relaunch_card(screen.device_facts().name);
  allow_screensaver();
  const GpuFacts gpu = gpu_facts(screen);
  const std::string& driver = screen.device().driver_version;
  std::string cards;
  for (const std::string& name : screen.device_names()) cards += (cards.empty() ? "" : ", ") + name;
  log_channel("app")->info("card: {} · driver {} · cards: {}", gpu_line(gpu),
                           driver.empty() ? "unknown" : driver, cards.empty() ? "none" : cards);
  note_card_facts(gpu, screen.device());
}

// The window and the swapchain the command line and play.toml request.
ScreenOptions screen_options(const PlayOptions& options, const PlaySettings& saved, const PlayerPaths& paths,
                             const std::string& title) {
  return ScreenOptions{
      .title = title,
      .width = options.hidden ? 16 : options.window_width,
      .height = options.hidden ? 9 : options.window_height,
      .interface_size = options.window_asked ? std::nullopt : std::optional(saved.ui_scale),
      .fullscreen = options.fullscreen && !options.hidden,
      .hidden = options.hidden,
      .offscreen = options.hidden,
      .offscreen_width = options.window_width,
      .offscreen_height = options.window_height,
      .hdr_mode = saved.hdr_mode,
      .sdr = options.sdr,
      .kde_sdr_nits = options.kde_sdr_nits,
      .kde_sdr_auto = options.kde_sdr_auto,
      .allow_software = options.software_gpu,
      .device_name = options.software_gpu ? std::string() : saved.gpu,
      .present = options.present,
      .swap_mode = options.swap_mode,
      .shader_cache = paths::shader_cache(paths),
      .screen_stamps = options.stats ? std::filesystem::path(*options.stats).replace_extension(".screen.tsv")
                                     : std::filesystem::path()};
}

// settings.toml read, or the defaults with the reason in notes. True when the file is there but cannot be
// read (a lock held longer than the retries, permissions): its answers hold, the assistant is not opened on
// the defaults that replace them for this session.
bool settle_engines(std::expected<core::Settings, Refusal>& engines, const std::filesystem::path& path,
                    const std::vector<std::string>& skipped, std::vector<std::string>& notes) {
  const auto log = log_channel("app");
  for (const std::string& value : skipped) log->warn("settings.toml: {} set aside", value);
  if (engines) return false;
  const bool unread = engines.error().code == RefusalCode::FileUnreadable;
  if (unread) note_engines_unread(path);
  log->warn("{}; {}", engines.error().detail, unread ? "default engines" : "welcome screen");
  notes.push_back(set_aside(path, engines.error()));
  engines = core::Settings{};
  return unread;
}

// A relaunch after a lost GPU starts as soon as the teardown ends, while the driver may still be coming back
// (Windows resets it in 2 to 10 s after a TDR, Linux reloads the module after some Xid): the screen opens
// again, every kCardRetryStep up to kCardReturnLimit, as long as no card answers or the one to wait for
// (card_back) is not back, instead of stopping on "no suitable device" or settling on another card for the
// whole session.
constexpr auto kCardReturnLimit = std::chrono::seconds(10);
constexpr auto kCardRetryStep = std::chrono::seconds(1);

std::expected<std::unique_ptr<PlaceboScreen>, Refusal> open_screen(
    const ScreenOptions& screen, const PlayOptions& options, const std::optional<RelaunchTarget>& reopened) {
  auto opened = PlaceboScreen::open(screen);
  if (!relaunched_after_loss(options, reopened)) return opened;
  const std::string lost_card = reopened ? reopened->gpu : std::string();
  const auto until = std::chrono::steady_clock::now() + kCardReturnLimit;
  while (std::chrono::steady_clock::now() < until) {
    // An instance or swapchain refused while the driver resets is LibraryUnavailable: tried again too.
    if (opened ? card_back(screen.device_name, lost_card, (*opened)->device_facts().name)
               : opened.error().code != RefusalCode::DeviceMismatch &&
                     opened.error().code != RefusalCode::LibraryUnavailable)
      break;
    log_channel("app")->info("after the GPU loss, the card is not back yet ({}): new attempt in {} s",
                             opened ? (*opened)->device_facts().name : opened.error().detail,
                             kCardRetryStep.count());
    opened = std::unexpected(Refusal{RefusalCode::DeviceMismatch, {}});  // the window and device go first
    std::this_thread::sleep_for(kCardRetryStep);
    opened = PlaceboScreen::open(screen);
  }
  return opened;
}

// The updates after the wizard: the launch's screen (update_screen.h), then the session's threads. None for a
// benchmark run or a separate settings folder, no screen for a scripted run. false: the player stops (window
// closed, or a restart to install the update).
bool start_updates(const EngineScreen& at, bool scripted, std::atomic<bool>& playing, UpdateNews& news,
                   UpdateThreads& threads) {
  if (at.options.bench_out || at.options.data_dir) return true;
  const std::filesystem::path settings_path = paths::play_settings(at.engines_path.parent_path());
  const bool screened = !scripted && at.paths.updates;
  if (screened && run_launch_update({.screen = at.screen,
                                     .ui = at.ui,
                                     .paths = at.paths,
                                     .settings_path = settings_path,
                                     .file = at.options.file,
                                     .start_us = asked_start(at.options),
                                     .relaunched = at.options.relaunched != RelaunchedFor::None},
                                    news) != LaunchUpdate::Go)
    return false;
  threads = start_update_threads(settings_path, at.paths, playing, news,
                                 at.options.relaunched != RelaunchedFor::None);
  return true;
}

// The interface returns its textures to the screen before they go, whatever the exit.
class ReleaseUi {
 public:
  ReleaseUi(PlayerUi& ui, PlaceboScreen& screen) : ui_(ui), screen_(screen) {}
  ReleaseUi(const ReleaseUi&) = delete;
  ReleaseUi& operator=(const ReleaseUi&) = delete;
  ReleaseUi(ReleaseUi&&) = delete;
  ReleaseUi& operator=(ReleaseUi&&) = delete;
  ~ReleaseUi() { ui_.release(screen_); }

 private:
  PlayerUi& ui_;
  PlaceboScreen& screen_;
};

// The interface, from its first screen on with the saved size and accent, and what [keys] left out.
std::expected<std::unique_ptr<PlayerUi>, Refusal> open_ui(const PlaceboScreen& screen,
                                                          const PlaySettings& saved, std::string title,
                                                          FontSearch& fonts) {
  auto ui = PlayerUi::create(screen.window(), std::move(title), fonts);
  if (!ui) return ui;
  (*ui)->set_running(saved);
  note_ignored_keys((*ui)->controls());
  return ui;
}

// The player leaves: its teardown takes up to seconds, and a video another launch hands over meanwhile would
// be acknowledged without ever opening.
class RefuseFiles {
 public:
  RefuseFiles() = default;
  RefuseFiles(const RefuseFiles&) = delete;
  RefuseFiles& operator=(const RefuseFiles&) = delete;
  RefuseFiles(RefuseFiles&&) = delete;
  RefuseFiles& operator=(RefuseFiles&&) = delete;
  ~RefuseFiles() { mark_instance_closing(); }
};

// Over the end of what play() declares between `stuck` and this: nobody sees the player any more, and past
// the limit the process ends. what: the cause, for the log.
CloseWatchOnExit guarded_end(std::optional<CloseWatch>& stuck, std::string_view what) {
  return CloseWatchOnExit(stuck, kCloseWaitLimit, [what] {
    exit_stuck(std::format("closing the player blocked for {} s ({})", kCloseWaitLimit.count(), what));
  });
}

// What passes from one video to the next and joins a thread at its end, under a closing guard.
struct AcrossVideos {
  explicit AcrossVideos(PlayerUi& shown) : ui(shown) {}
  AcrossVideos(const AcrossVideos&) = delete;
  AcrossVideos& operator=(const AcrossVideos&) = delete;
  AcrossVideos(AcrossVideos&&) = delete;
  AcrossVideos& operator=(AcrossVideos&&) = delete;
  // The interface outlives the guard: with its own hold on the lists, their thread was joined without one.
  ~AcrossVideos() { ui.set_lists(nullptr); }

  // Back to the home screen, from a next file that did not open too: system HDR turned on for playback is
  // restored, the activity of the last episode goes, and the shortcuts end; the next episode keeps all three.
  void back_home(SDL_Window* window, const std::filesystem::path& dir) {
    playback_hdr.follow(window, false, dir);
    discord.show(std::nullopt);
    shortcuts = {};
  }

  PlayerUi& ui;
  std::optional<CloseWatch> stuck;     // over the end of what follows
  DiscordPresence discord;             // Player::discord; its end clears the activity
  std::shared_ptr<ListTracker> lists;  // Player::lists
  ShortcutChoices shortcuts;           // of the video before, for the next one
  PlaybackHdr playback_hdr;            // its thread joined, then the screen restored
  CloseWatchOnExit guard = guarded_end(stuck, "the system does not answer about the screen");
};

void log_screen(const std::optional<DisplayFacts>& display) {
  if (display)
    log_channel("app")->info("screen {}: {}", display->connector, describe_for_log(*display));
  else
    log_channel("app")->info("screen: EDID unreadable, OLED unknown");
}

// A swapchain call frozen by a TDR relaunches on this video too (present_watch.h), as long as it plays and a
// loss may relaunch.
class StallRelaunchArmed {
 public:
  StallRelaunchArmed(const LossRight& right, const PlayerPaths& paths, const std::filesystem::path& file,
                     const RelaunchTracks& tracks, bool paused) {
    if (!right.scripted)
      set_stall_relaunch(paths, file, tracks, paused, right.from_s(RelaunchReason::GpuLost));
  }
  StallRelaunchArmed(const StallRelaunchArmed&) = delete;
  StallRelaunchArmed& operator=(const StallRelaunchArmed&) = delete;
  StallRelaunchArmed(StallRelaunchArmed&&) = delete;
  StallRelaunchArmed& operator=(StallRelaunchArmed&&) = delete;
  ~StallRelaunchArmed() { clear_stall_relaunch(); }
};

core::SourceInfo source_of(const media::TrackInfo& video) {
  return {.width = video.width, .height = video.height, .fps = fps_of(video.frame_rate)};
}

// What the session keeps from one video to the next: the subtitle delay and the tracks chosen by hand. The
// mute goes back to the bar, which keeps it.
RelaunchTracks session_of(const RelaunchTracks& tracks, Controls& controls) {
  if (tracks.muted != controls.muted()) static_cast<void>(controls.toggle_mute());
  return {.subtitle_delay_ms = tracks.subtitle_delay_ms, .manual = tracks.manual};
}

// The tracks of the video a relaunch reopens (relaunch_target.h), for its first opening only.
void take_relaunch_tracks(Player& player, std::optional<RelaunchTracks>& tracks) {
  std::optional<RelaunchTracks> kept = std::exchange(tracks, std::nullopt);
  if (!kept) return;
  player.audio_track = kept->audio;
  player.subtitle_track = kept->subtitle;
  player.dropped_subtitles = std::move(kept->dropped_subtitles);
}

}  // namespace

// --- play() ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
std::expected<void, Refusal> play(const PlayOptions& launch_options, const PlayerPaths& paths) {
  // --- Launch: settings, screen, interface ---
  const auto log = log_channel("app");
  // A relaunch of the player (GPU lost, engine updated) reopens the video that was playing, at its instant
  // (relaunch_target.h), in place of the file from the arguments.
  PlayOptions options = with_full_path(launch_options);
  const std::int64_t launched_s = core::unix_now_s();
  const std::optional<RelaunchTarget> reopened_after = take_relaunch(options, paths, launched_s);
  set_bench_child(options.bench_out.has_value());  // a benchmark run talks to its parent (bench_events.h)
  simulate_display(options.display_hz, options.display_peak);  // hidden runs only (validate_play_options)
  std::optional<CloseWatch> stuck_threads;  // over the end of what follows, once the screen is gone
  FontSearch fonts = FontSearch::start();   // while the settings are read and the screen opens
  // A scripted run reads the given file before opening the window: an unreadable file opens none, and the
  // exit code says so. Otherwise the probe runs while the screen opens and is waited for once the window is
  // open.
  std::optional<media::TrackInfo> given;
  std::optional<Refusal> unreadable_why;  // the given file does not read: said on the home screen
  std::optional<GivenProbe> given_probe;
  if (!options.file.empty() && scripted_run(options)) {
    auto video = probe_video(options.file, false);
    if (!video) return std::unexpected(std::move(video.error()));
    given = std::move(*video);
  } else if (!options.file.empty()) {
    given_probe = start_given_probe(options.file, options.relaunched);
  }
  std::atomic<bool> playing{false};  // the update check waits for the end of the video
  UpdateNews update_news{.file = paths::update_state(paths.data)};  // before the thread that sets it
  UpdateThreads update_threads;
  const std::filesystem::path settings_path = paths::play_settings(paths::settings_dir(paths));
  std::vector<std::string> startup_notes;  // files set aside or a crash, said on the home screen
  std::optional<PlaySettings> saved = load_at_launch(settings_path, startup_notes);
  const std::jthread resource_log = start_resource_log();
  load_user_keys(paths::user_keys(settings_path.parent_path()));  // [keys] only
  const CloseWatchOnExit threads_end = guarded_end(stuck_threads, "a background thread does not stop");
  const std::string title = window_title(given ? options.file : std::filesystem::path());
  auto screen = open_screen(screen_options(options, *saved, paths, title), options, reopened_after);
  if (!screen) return std::unexpected(std::move(screen.error()));
  note_screen(**screen);
  std::optional<CloseWatch> stuck_ui;  // the screen has its own guard
  auto ui = open_ui(**screen, *saved, given ? recent_title(options.file) : "", fonts);
  if (!ui) return std::unexpected(std::move(ui.error()));
  if (!settle_given_probe(given_probe, **screen, **ui, options.file, given, unreadable_why)) return {};
  const std::string unreadable = unreadable_text(options.file, unreadable_why);
  const ReleaseUi release(**ui, **screen);
  const CloseWatchOnExit ui_end = guarded_end(stuck_ui, "a task of the menu does not stop");
  const LoopWatch loop_watch;       // before the guards of the closing, which have their own limits
  const RefuseFiles leaving_early;  // from the wizard or the update screen
  SnapshotPlan snapshot{.path = options.snapshot,
                        .at_us = options.snapshot_at_us,
                        .frames = options.snapshot_frames,
                        .pause_at_us = options.pause_at_us};
  std::size_t next_key = 0;

  // --- Engines: wizard ---
  // The engines: settings.toml, chosen on the welcome screen at the first launch.
  const std::filesystem::path engines_path = paths::engine_settings(settings_path.parent_path());
  std::vector<std::string> engines_skipped;  // the values set aside one by one
  auto engines = load_engine_settings(engines_path, &engines_skipped);
  const bool engines_unread = settle_engines(engines, engines_path, engines_skipped, startup_notes);
  // A retired engine is set aside as soon as settings.toml is read (core::retired_engine).
  const EngineScreen engine_screen{
      .screen = **screen, .ui = **ui, .options = options, .paths = paths, .engines_path = engines_path};
  // The wizard opens at the first launch in all cases, double-click included: the requested video waits, then
  // starts at the end. Only driven launches (trials, snapshots, benchmark, separate settings folder) skip it.
  const LossRelaunch relaunch_after_loss(paths, **ui, options, reopened_after, launched_s);
  const bool scripted = relaunch_after_loss.right.scripted;
  const bool wizard_runs = options.first_run || (!engines->first_run_done && !scripted && !engines_unread);
  if (wizard_runs) {
    auto shown = run_engine_screen(engine_screen, *engines, false, next_key, snapshot);
    if (!shown && relaunch_after_loss(shown.error(), options.file, asked_start(options), false)) return {};
    if (!shown) return std::unexpected(std::move(shown.error()));
    if (!*shown) return {};
    // The wizard has just written play.toml (HDR, calibrated chain, Fast auto): the home screen starts from
    // there, otherwise it would take back the previous settings and rewrite them on top.
    if (auto reread = load_settings(settings_path)) saved = std::move(*reread);
  }
  // After the wizard, which chooses the update mode; a restart to install leaves here.
  if (!start_updates(engine_screen, scripted, playing, update_news, update_threads)) return {};

  // --- Videos, one by one ---
  // The home screen comes back at the end of each one (ends_at_home). A video dropped on the window during
  // playback takes the place of the current one.
  bool from_home = !given || (reopened_after && launch_options.file.empty());
  std::filesystem::path file = unreadable.empty() ? options.file : std::filesystem::path();
  std::string problem = unreadable;  // the chosen video does not read: said on the home screen
  std::string set_aside_notes = joined_notes(startup_notes);  // play.toml or settings.toml set aside
  // On the home screen, under its buttons; in direct playback, on the first video's image.
  if (from_home && !set_aside_notes.empty())
    problem += problem.empty() ? set_aside_notes : " · " + set_aside_notes;
  if (from_home) set_aside_notes.clear();
  std::shared_ptr<BackendLibrary> library;       // opened at the first video, kept for the following ones
  std::optional<core::EngineId> library_wanted;  // the preferred engine when it was opened
  bool cuda_set_aside = false;  // the library is Vulkan by the verdict (Player::cuda_set_aside)
  // Shot pre-analysis (chain_shots.h) and its cache: only the video being played is analysed.
  ShotWork shots = shot_work(paths::shot_cache(paths), options, gpu_facts(**screen));
  // A refused or cancelled stage ("Cancel and watch") lets the video play without it; the refusal holds for
  // the session, the cancellation for its video (stage_fallback.h). play.toml keeps nothing of it.
  StageMemory stage_memory;
  RelaunchTracks session;            // session_of: from one video to the next, never in play.toml
  i18n::Translated engine_fallback;  // the chosen engine replaced at opening: to say on the video
  // The next file's instant and pause, in place of the resume point: a relaunch, or the wizard over a video.
  std::optional<std::int64_t> forced_start;
  bool forced_paused = false;
  i18n::Translated relaunch_note;                 // said on the next video: a GPU loss, a cut file before it
  std::optional<RelaunchTracks> relaunch_tracks;  // of a video opened again, for its first opening
  if (reopened_after && given) {
    forced_start = reopened_after->start_us;
    forced_paused = reopened_after->paused;
    relaunch_tracks = reopened_after->tracks;
  }
  if (reopened_after) session = session_of(reopened_after->tracks, (*ui)->controls());
  relaunch_note = relaunch_notice(options, reopened_after, !file.empty() && given, problem);
  Announced announced;  // the update seen, the calibration of another card
  const HomeScreen home{
      .screen = **screen, .ui = **ui, .options = options, .paths = paths, .settings_path = settings_path};
  AcrossVideos across(**ui);  // destroyed before the window
  const RefuseFiles leaving;  // last: before everything above is torn down
  while (true) {
    if (file.empty()) {
      across.back_home((*screen)->window(), settings_path.parent_path());
      HomeState state{.saved = *saved, .engines = *engines, .next_key = next_key, .snapshot = snapshot};
      state.session = session;
      auto picked = run_home(home, state, problem);
      if (!picked && relaunch_after_loss(picked.error(), {}, std::nullopt, false, session)) return {};
      if (!picked) return std::unexpected(std::move(picked.error()));
      if (!*picked) return leave_home(**screen, **ui, paths, settings_path);
      file = std::move(**picked);
      relaunch_tracks.reset();
      from_home = true;                                      // whatever the launch opened, a driven one too
      show_loading(**screen, **ui, i18n::ui_tr("Loading"));  // its probe may wait kProbeLimit
    }
    media::TrackInfo video;
    if (given) {
      video = std::move(*given);
      given.reset();
    } else {
      auto probed = probe_video(file, true);
      if (!probed) {
        log->warn("{}", probed.error().detail);
        problem = drop_unopened(file, probed.error(), forced_start, forced_paused);
        continue;
      }
      video = std::move(*probed);
      problem.clear();
      // Settings read again: the home screen or the previous video may have changed them.
      if (auto reread = load_settings(settings_path)) {
        saved = std::move(*reread);
        i18n::set_language(interface_language(saved->language));
      }
      SDL_SetWindowTitle((*screen)->window(), window_title(file).c_str());
      (*ui)->set_title(recent_title(file));
    }
    note_crash_stage(std::format("opening {}", core::to_utf8(file.filename())));
    (*ui)->set_file(file);
    PlayOptions file_options = without_options(options, options_left_so_far());
    file_options.file = file;
    file_options.start_us = take_launch_start(options.start_us, options.file, file);
    core::SourceInfo source = source_of(video);

    PlaySettings chosen = *saved;
    chosen.subtitle_delay_ms = session.subtitle_delay_ms;
    // The tier measured by "Calibrate this machine" (bench.toml), if it is from this card.
    std::optional<BenchResult> measured_tier;
    if (auto bench = load_bench(paths::bench(settings_path.parent_path()))) measured_tier = std::move(*bench);
    // The card and the engine of this opening: the measurement only holds for them.
    const GpuFacts here = gpu_facts(**screen);
    // Read again by machine_now: after a change of screen, its own calibration (height and refresh rate).
    // The library and the engine settings move into the Player during playback: host() reads them there
    // (a screen change, a kernel verdict that sends the chain to Vulkan).
    const std::shared_ptr<BackendLibrary>* library_now = &library;
    const core::Settings* engines_now = &*engines;
    const auto host = [&] {
      CalibrationHost now = calibration_host(here, (*screen)->window(), library_now->get(), library_wanted,
                                             *engines_now, paths);
      now.kernel_check = chosen.kernel_check && options.kernel_check;
      return now;
    };
    const auto relaunch_start_us = [&] {
      return relaunch_position(forced_start, file_options, *engines, settings_path, file);
    };
    // The library opens before the preset's chain: Auto's tier depends on the engine that plays.
    // Another engine chosen since (home screen, Settings): the library reopens on it, otherwise the choice
    // would be saved without being applied.
    const std::optional<core::EngineId> wanted =
        engines->preferred[static_cast<std::size_t>(core::Usage::Upscale)];
    if (library && wanted != library_wanted) library.reset();
    if (!library) {
      cuda_set_aside = false;
      show_loading(**screen, **ui, i18n::ui_tr("Loading"));
      const gpu::BackendInit probe{
          .render = &(*screen)->device(), .cache_dir = paths.engines, .log = backend_log()};
      auto opened = open_backend(paths, *engines, probe);
      if (!opened) {
        if (opened.error().code == RefusalCode::Cancelled) return {};  // window closed
        if (relaunch_after_loss(opened.error(), file, relaunch_start_us(), forced_paused,
                                relaunch_tracks.value_or(session)))
          return {};
        if (scripted) return std::unexpected(std::move(opened.error()));
        // The video, chosen on the home screen or by double-click, brings back there with the reason.
        problem = drop_unopened(file, opened.error(), forced_start, forced_paused);
        continue;
      }
      library = std::move(*opened);
      library_wanted = wanted;
      // The chosen engine refuses this GPU (driver too old, damaged module): another one replaces it, slower;
      // said on screen once, the reason in the log and in Video > General.
      engine_fallback = fallback_notice(library->passed_over_code(), wanted,
                                        engine_of_library(library->path()), here.tensor_cores);
    }

    const CalibrationHost hosted = host();  // at this opening
    // The preset (Auto, Fast…) rebuilds the chain for this card, this screen and this video; Custom leaves
    // the settings as they are.
    const OpeningMachine opening = opening_machine(here, measured_tier, hosted.on_cuda, file_options, chosen);
    // run_chain reopens rederived when a refused kernel verdict moves the chain to Vulkan.
    const auto machine_now = [&] {
      return machine_playing((*screen)->window(), here, measured_tier, opening, settings_path.parent_path(),
                             host());
    };
    KeptChoices kept{.fit = PresetFit{chosen.preset, machine_now(), source}};
    chosen = with_chain(chosen, apply_preset(chosen, kept.fit->machine, source));
    PlaySettings settings = settings_for(chosen, file_options);
    if (auto valid = validate(settings); !valid) return std::unexpected(std::move(valid.error()));
    note_opening(settings_path, with_kept_choices(kept, settings), *saved, settings, file_options);
    (*ui)->controls().restore_volume(settings.volume);
    Player player{.options = file_options,
                  .paths = paths,
                  .screen = **screen,
                  .ui = **ui,
                  .library = std::move(library),
                  .video = video,
                  .settings_path = settings_path,
                  .from_file = *saved,
                  .started = settings,
                  .snapshot = std::move(snapshot),
                  .details = settings.stats.all,
                  .next_key = next_key,
                  .engines = std::move(*engines),
                  .display = window_display((*screen)->window()),
                  .discord = across.discord,
                  .lists = across.lists,
                  .playback_hdr = across.playback_hdr};
    player.cuda_set_aside = cuda_set_aside;
    player.kept = std::move(kept);
    settings = with_shortcuts(player.kept, across.shortcuts, std::move(settings));
    player.display_of = SDL_GetDisplayForWindow((*screen)->window());
    library_now = &player.library;
    engines_now = &player.engines;
    player.shots = options.bench_out ? nullptr : &shots;  // chain_shots.h, shot_work
    player.stages = &stage_memory;
    player.manual_tracks = &session.manual;
    player.subtitle_delay_ms = session.subtitle_delay_ms;
    player.back_home = ends_at_home(from_home, scripted);
    take_relaunch_tracks(player, relaunch_tracks);
    player.loss_right = relaunch_after_loss.right;
    const StallRelaunchArmed stall_relaunch(player.loss_right, paths, file, player.relaunch_tracks(),
                                            forced_paused);
    announce_once(player, announced, update_news, saved->update_mode, *saved, hosted, here, scripted);
    announce_first(player.notice, relaunch_note);
    announce_first(player.notice, engine_fallback);
    // Already translated by set_aside(): shown as is.
    i18n::Translated aside = i18n::Translated::data(std::exchange(set_aside_notes, {}));
    announce_first(player.notice, aside);
    log_screen(player.display);
    bool start_paused = std::exchange(forced_paused, false);
    const std::optional<std::int64_t> forced = std::exchange(forced_start, std::nullopt);
    std::int64_t start_us = resume_point(player, file_options, settings_path,
                                         forced.value_or(file_options.start_us), forced.has_value());
    std::expected<void, Refusal> result;
    std::optional<std::filesystem::path> next_file;
    while (true) {
      playing.store(true);
      auto outcome = run_chain(player, settings, start_us, start_paused);
      playing.store(false);
      save_before_leaving(player, outcome, settings);
      if (!outcome) {
        result = std::unexpected(std::move(outcome.error()));
        break;
      }
      if (!*outcome) break;
      player.subtitle_delay_ms = (*outcome)->settings.subtitle_delay_ms;  // changed during a preparation too
      if (const std::optional<EngineChange>& request = (*outcome)->engines) {
        const std::optional<core::EngineId> before = engine_of_library(player.library->path());
        auto handled = handle_engine_change(player, *request);
        if (!handled) {
          result = std::unexpected(std::move(handled.error()));
          break;
        }
        if (!*handled) {
          // An updated engine relaunches the player: on this video, at this instant.
          if (paths.relaunch != nullptr && *paths.relaunch)
            ask_relaunch(paths, file, (*outcome)->position_us, (*outcome)->paused,
                         RelaunchReason::EngineUpdated, player.relaunch_tracks());
          player.quit = true;
          break;
        }
        follow_engine(player, *request, before, **outcome, library_wanted);
        follow_wizard(player, *request, **outcome, file, relaunch_tracks);
      }
      if (leaves_after(player, paths, **outcome, file)) break;  // export, relaunch
      settings = (*outcome)->settings;
      source = source_of(player.video);  // its size may have changed on the way (Player::resized)
      if (rebuilds_chain(**outcome, chosen.kernel_check))
        settings = rederived(settings, machine_now(), source, holding(player, settings), player.kept);
      if ((*outcome)->calibrate &&
          !calibrate_in_playback(player, settings, machine_now, source, holding(player, settings))) {
        player.quit = true;
        break;
      }
      start_us = (*outcome)->position_us;
      start_paused = (*outcome)->paused;
      player.details = settings.stats.all;
      if ((*outcome)->next_file) {
        save_before_next(player, **outcome, settings);
        across.shortcuts = player.kept.shortcuts;
        next_file = (*outcome)->next_file;
        forced_start = (*outcome)->next_start_us;
        forced_paused = (*outcome)->next_paused;
        break;
      }
      refit(player.kept, PresetFit{settings.preset, machine_now(), source});
      player.unsaved = settings;  // written when the reopened chain is open (run_chain)
      log->info("reopening at {}", format_position(start_us));
    }
    std::string failed;
    if (!result) {
      // A video that fails brings back to the home screen with the reason, dropped, chosen there or opened by
      // a double-click; only driven launches (trials, benchmark, snapshots) keep the exit code.
      if (scripted || player.quit) return result;
      if (result.error().key == kWindowClosedKey) return {};  // the close button during a load: quit
      // The GPU lost: a relaunch on this video, at this instant (relaunch_after_loss).
      if (relaunch_after_loss(result.error(), file, player.stopped_at_us, player.stopped_paused,
                              player.relaunch_tracks()))
        return {};
      log->error("{}", result.error().detail);
      failed = i18n::tr_format("\"{}\" stopped: {}", core::to_utf8(file.filename()),
                               visible_error(result.error()));
      log->error("{}", failed);
    }
    // What playback changed carries over to the next video or the home screen.
    if (across.lists) across.lists->end_video();
    library = std::move(player.library);
    cuda_set_aside = player.cuda_set_aside;
    session.subtitle_delay_ms = player.subtitle_delay_ms;
    snapshot = std::move(player.snapshot);
    next_key = player.next_key;
    *engines = std::move(player.engines);
    if (!follow_video({.failed = std::move(failed),
                       .cut_short = std::move(player.cut_short),
                       .next = std::move(next_file),
                       .back_home = player.back_home,
                       .quit = player.quit},
                      file, problem, relaunch_note))
      return {};
    if (auto reread = load_settings(settings_path)) {
      saved = std::move(*reread);
      i18n::set_language(interface_language(saved->language));
    }
  }
}

// --- Composed LUT stack (--bake-looks) ---

// --bake-looks: the settings' LUT stack as a single one, as the player reads it (intensities, order).
std::expected<void, Refusal> bake_looks(const std::filesystem::path& settings_file,
                                        const std::filesystem::path& luts_dir,
                                        const std::filesystem::path& out) {
  auto settings = load_settings(settings_file);
  if (!settings) return std::unexpected(std::move(settings.error()));
  const PlaySettings& s = *settings;
  LoadedLooks looks = load_looks(s, luts_dir);
  if (!looks.failed.empty())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("--bake-looks: {} unreadable", looks.failed.front()));
  const std::vector<LookLayer> slots = look_slots(s);
  std::array<const render::CubeLut*, render::kLookSlots> luts{};
  std::array<double, render::kLookSlots> mixes{};
  for (std::size_t i = 0; i < render::kLookSlots && i < slots.size(); ++i) {
    const render::CubeLut* lut = looks.luts.at(i).get();
    if (lut == nullptr) continue;
    luts.at(i) = lut;
    mixes.at(i) = slots[i].mix;
    log_channel("app")->info("--bake-looks: {} at {:.0f} %", slots[i].key, 100.0 * slots[i].mix);
  }
  render::CubeLut baked = render::compose_luts(luts, mixes);
  baked.title = "kirari anime HDR (composed stack)";
  std::ofstream file(out, std::ios::binary);
  file << render::write_cube(baked);
  if (!file)
    return refuse(RefusalCode::FileUnreadable,
                  std::format("--bake-looks: {} cannot be written", core::to_utf8(out)));
  log_channel("app")->info("--bake-looks: {} written ({} points)", core::to_utf8(out.filename()), baked.size);
  return {};
}

}  // namespace kirari::app::play
