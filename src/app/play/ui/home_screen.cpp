// The home screen (home_screen.h): "Open a video" dialog, what the menu offers without a video, files dropped
// on the window, and the home screen loop.
#include "app/play/ui/home_screen.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/engines/cuda_arch.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/span_variants.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_stats.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/single_instance.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/wayland_activation.h"
#include "app/play/session/input.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/save_failure.h"
#include "app/play/settings/settings_options.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/calibration_screen.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_idle.h"
#include "app/play/ui/home_recent.h"
#include "app/play/ui/menu/chain_choices.h"
#include "app/play/ui/menu/host_choices.h"
#include "audio/devices.h"
#include "chain/plan/gmfss_engine.h"
#include "chain/plan/model_choice.h"
#include "core/clock.h"
#include "core/engines.h"
#include "core/keys.h"
#include "core/log.h"
#include "core/overloaded.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- "Open a video" dialog ---

namespace {

using core::Overloaded;

constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

// The filters of the "Open a video" dialog: SDL reads them until the answer, hence the static. The extensions
// are those of video_extensions().
const std::array<SDL_DialogFileFilter, 2> kVideoFiltersEn{{
    {.name = "Videos", .pattern = video_dialog_pattern()},
    {.name = "All files", .pattern = "*"},
}};
const std::array<SDL_DialogFileFilter, 2> kVideoFiltersFr{{
    {.name = "Vidéos", .pattern = video_dialog_pattern()},  // i18n-ok: the dialog's filter follows the
                                                            // language
    {.name = "Tous les fichiers", .pattern = "*"},          // i18n-ok
}};
const std::array<SDL_DialogFileFilter, 2>& video_filters() {
  return i18n::language() == i18n::Language::French ? kVideoFiltersFr : kVideoFiltersEn;
}

// The dialog's answer, returned by SDL on another thread depending on the system. Shared with the callback:
// the home screen can close before it.
class FilePick {
 public:
  bool open() const {
    const std::scoped_lock lock(mutex_);
    return open_;
  }
  std::optional<std::filesystem::path> take() {
    const std::scoped_lock lock(mutex_);
    return std::exchange(chosen_, std::nullopt);
  }
  // The dialog could not open (no portal nor zenity/kdialog, an error of the system's picker): once, true.
  bool take_failure() {
    const std::scoped_lock lock(mutex_);
    return std::exchange(failed_, false);
  }

  // One dialog at a time, opened from the player's window, in the videos folder.
  static void show(const std::shared_ptr<FilePick>& pick, SDL_Window* window) {
    {
      const std::scoped_lock lock(pick->mutex_);
      if (pick->open_) return;
      pick->open_ = true;
    }
    const char* videos = SDL_GetUserFolder(SDL_FOLDER_VIDEOS);
    pick->start_in_ = videos != nullptr ? videos : "";
    SDL_ShowOpenFileDialog(&FilePick::answered, new std::shared_ptr<FilePick>(pick), window,
                           video_filters().data(), static_cast<int>(video_filters().size()),
                           pick->start_in_.empty() ? nullptr : pick->start_in_.c_str(), false);
  }

 private:
  static void SDLCALL answered(void* userdata, const char* const* files, int /*filter*/) {
    const std::unique_ptr<std::shared_ptr<FilePick>> owner(static_cast<std::shared_ptr<FilePick>*>(userdata));
    FilePick& pick = **owner;
    const std::scoped_lock lock(pick.mutex_);
    pick.open_ = false;
    if (files == nullptr) {
      log_channel("app")->warn("Open a video: {}", SDL_GetError());
      pick.failed_ = true;
    } else if (files[0] != nullptr) {
      pick.chosen_ = core::path_from_utf8(files[0]);
    }
  }

  mutable std::mutex mutex_;
  bool open_ = false;
  bool failed_ = false;
  std::optional<std::filesystem::path> chosen_;
  std::string start_in_;
};

// --- Settings and menu without a video ---

// The settings the home screen takes, and their language at once: the next frame is in the new one. By value:
// a reference to the returned parameter would not survive a temporary well.
PlaySettings with_language(PlaySettings wanted) {
  i18n::set_language(interface_language(wanted.language));
  return wanted;
}

// The presumed native SPAN, on an RTX with the CUDA module chosen for playback: it offers the Quality notch;
// the engine confirms it when a video opens.
bool native_span_here(const HomeScreen& h, const HomeState& st, bool on_cuda) {
  const GpuFacts gpu = gpu_facts(h.screen);
  return on_cuda && chosen(st.engines, core::EngineId::Cuda) && gpu.vendor == GpuVendor::Nvidia &&
         span_native_presumed(gpu.name);
}

// The presumed upscaling under Vulkan (the preferred engine, otherwise Vulkan for want of CUDA): the
// Performance notch (INT8) is offered there; the chain checks it at opening.
bool home_upscale_vulkan(const HomeState& st, bool on_cuda) {
  const std::optional<core::EngineId> preferred = st.engines.preferred[usage(core::Usage::Upscale)];
  return preferred ? *preferred == core::EngineId::Vulkan : !on_cuda;
}

// The effective engine is only known at opening: the one the plan's rule presumes (gmfss_engine.h).
bool home_gmfss_supported(const HomeState& st, GpuVendor vendor, bool cuda_present) {
  return gmfss_runs_on(gmfss_engine({.vendor = vendor,
                                     .cuda_present = cuda_present,
                                     .cuda_chosen = chosen(st.engines, core::EngineId::Cuda)}));
}

// What the menu offers without an open video: the machine's models and engines, the typical source.
SettingsChoices home_choices(const HomeScreen& h, const HomeState& st, const PlaySettings& running) {
  const auto model = choose_model(h.options, h.paths.home, running, h.paths.models);
  std::optional<ModelChoice> rife;
  if (auto found = choose_rife_model(h.options, h.paths.home, running, rife_preference(gpu_facts(h.screen)),
                                     h.paths.models))
    rife = std::move(*found);
  const std::vector<std::filesystem::path> places = motion_model_dirs(h.paths, rife, h.options.gmfss_dir);
  const std::optional<DrbaModel> drba_file = find_distil_drba(places);
  const bool drba = drba_file.has_value();
  const bool on_cuda = cuda_backend_present(h.paths);
  const bool gmfss_supported = home_gmfss_supported(st, gpu_facts(h.screen).vendor, on_cuda);
  GmfssMenuProbe probe;
  const GmfssAvailability gmfss = gmfss_supported ? probe.read(places) : GmfssAvailability{};
  const std::int64_t period = display_period_us(h.screen.window());
  const std::optional<DisplayFacts> display = window_display(h.screen.window());
  SettingsChoices choices{
      .models = model ? model->available : std::vector<std::string>{},
      .default_model = model ? model->default_name : std::string(),
      .source_width = kHomeSource.width,
      .source_height = kHomeSource.height,
      .source_fps = kHomeSource.fps,
      .source_rate = media::Rational{.num = 24000, .den = 1001},
      .display_hz = period > 0 ? 1e6 / static_cast<double>(period) : 0.0,
      .display_vrr = display && display->vrr.value_or(false),
      .display_vrr_armed = display ? display->vrr_armed : std::nullopt,
      .display_oled = display && display->oled,
      .rife_available = rife.has_value() || drba,
      .span_tiers = model ? span_tiers(model->path, {.native = native_span_here(h, st, on_cuda),
                                                     .int8 = home_upscale_vulkan(st, on_cuda),
                                                     .int8_dir = paths::derived_models(h.paths)})
                          : TierSupport{},
      .distil_drba_available = drba,
      .gmfss_available = gmfss.available,
      .rife_loaded = false,
      .rife_models = rife ? rife->available : std::vector<std::string>{},
      .default_rife_model = rife ? rife->default_name : std::string(),
      .rife_folder = places.empty() ? std::string() : core::to_utf8(places.front()),
      .refresh_motion_models =
          motion_models_refresh(h.options, h.paths, gpu_facts(h.screen), gmfss_supported, std::move(probe)),
      .hdr_output = hdr_wanted(running.hdr_mode, h.options.sdr, content_peak_nits(h.screen.window())),
      .auto_peak = auto_peak_nits(content_peak_nits(h.screen.window())),
      .engine_in_use = st.engines.preferred[usage(core::Usage::Upscale)],
      .display_text = display ? describe(*display) : std::string(i18n::tr("EDID unreadable: OLED unknown")),
      .source_file = {},
      .display_height = display_height(h.screen.window())};
  // Video > General without an open video: the card, its tier, the sound outputs, as during playback.
  fill_host_choices(choices, h.screen, h.paths, h.settings_path.parent_path());
  choices.no_video = true;
  return choices;
}

// The settings playback will take: play.toml, then the command-line options.
PlaySettings home_settings(const HomeScreen& h, const PlaySettings& base) {
  return settings_for(base, h.options);
}

// Something moves without an event and is being watched: the home screen keeps its full pace (home_idle.h).
bool home_busy(const HomeScreen& h, const HomeView& view) {
  const bool scripted = !h.options.keys.empty() || h.options.snapshot.has_value();
  return scripted || view.dialog_open || h.ui.controls().toast(host_now_us()).has_value() ||
         h.ui.animating(host_now_us(), true);
}

// The assistant from the home screen, for "Run the setup assistant again". It writes play.toml: st.saved
// reads it again, otherwise the home screen would write its previous settings over it. Returns false when the
// window closes.
bool home_wizard(const HomeScreen& h, HomeState& st, LatestWriter& writer) {
  writer.flush();  // the screen that opens reads and writes play.toml: the home screen's last write first
  const EngineScreen screen{.screen = h.screen,
                            .ui = h.ui,
                            .options = h.options,
                            .paths = h.paths,
                            .engines_path = paths::engine_settings(h.settings_path.parent_path()),
                            .restart_wizard = true};
  auto shown = run_engine_screen(screen, st.engines, true, st.next_key, st.snapshot);
  if (!shown) log_channel("app")->warn("wizard: {}", shown.error().detail);
  if (auto reread = load_settings(h.settings_path)) st.saved = std::move(*reread);
  return !shown || *shown;
}

// "Calibrate now" in the settings: the measure on this window, then play.toml written with what it kept,
// even when the window closed (false then).
bool home_calibration(const HomeScreen& h, HomeState& st, LatestWriter& writer) {
  writer.flush();  // the screen that opens writes play.toml: the home screen's last write first
  CalibrationOutcome calibrated =
      calibrate_on_screen(h.screen, h.ui, h.paths, h.settings_path.parent_path(), st.saved);
  if (calibrated.settings != st.saved) {
    st.saved = std::move(calibrated.settings);
    if (auto written = save_settings(h.settings_path, st.saved); !written)
      log_channel("app")->warn("{}", written.error().detail);
  }
  return !calibrated.closed;
}

// The home screen switches to another network engine: settings.toml keeps it for the video that will open.
void keep_engine(const HomeScreen& h, HomeState& st, core::EngineId id) {
  st.engines = using_engine(std::move(st.engines), id);
  if (auto written = core::save_settings(paths::engine_settings(h.settings_path.parent_path()), st.engines);
      !written)
    log_channel("app")->warn("{}", written.error().detail);
  log_channel("app")->info("network engine: {}", engine_label(id));
}

}  // namespace

// --- Dropped files ---

std::optional<std::filesystem::path> dropped_file(const SDL_Event& event) {
  auto drop = dropped(event);
  if (!drop || drop->kind != DropKind::Video) return std::nullopt;
  return std::move(drop->path);
}

void raise_for_forwarded(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE || event.drop.source == nullptr) return;
  if (std::string_view(event.drop.source) != kForwardedDrop) return;
  int count = 0;
  SDL_Window** windows = SDL_GetWindows(&count);
  if (windows == nullptr) return;
  if (count > 0) {
    if ((SDL_GetWindowFlags(windows[0]) & SDL_WINDOW_MINIMIZED) != 0) SDL_RestoreWindow(windows[0]);
    SDL_RaiseWindow(windows[0]);
    // Under Wayland (KWin, Mutter), the window only comes to the front with an activation token: the one the
    // launcher gave to the forwarding launch. Without it, the taskbar at least flags it until it has the
    // focus.
    if (!wayland_activate(windows[0], take_forwarded_activation()))
      SDL_FlashWindow(windows[0], SDL_FLASH_UNTIL_FOCUSED);
  }
  SDL_free(static_cast<void*>(windows));
}

bool DeferredDrops::keep(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE) return false;
  // dropped() brings the window to the front, even for an empty drop (the icon launched again).
  const std::optional<Dropped> drop = dropped(event);
  if (!drop) return true;
  if (drop->kind != DropKind::Video) {
    log_channel("app")->info("file dropped while waiting, set aside: {}",
                             core::to_utf8(drop->path.filename()));
    return true;
  }
  log_channel("app")->info("video received while waiting, kept for later: {}",
                           core::to_utf8(drop->path.filename()));
  files_.push_back(core::to_utf8(drop->path));
  return true;
}

void DeferredDrops::release() {
  if (files_.empty()) return;
  push_forwarded_files(files_);
  files_.clear();
}

DeferredDrops::~DeferredDrops() {
  release();
}

DropKind drop_kind(const std::filesystem::path& path) {
  std::string extension = core::to_utf8(path.extension());
  std::ranges::transform(extension, extension.begin(),
                         [](char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
  if (std::ranges::find(video_extensions(), extension) != video_extensions().end()) return DropKind::Video;
  if (extension == ".ass" || extension == ".ssa" || extension == ".srt") return DropKind::Subtitles;
  return DropKind::Other;
}

// The three gestures are separate and named (the window coming to the front, reading the disk, sorting by
// extension). The disk is only read for a video.
std::optional<Dropped> dropped(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE || event.drop.data == nullptr) return std::nullopt;
  raise_for_forwarded(event);
  std::filesystem::path path = core::path_from_utf8(event.drop.data);
  // A folder or a file that is not a video (image, text, PDF) does not close the current playback: it would
  // not play, and the video would be lost for nothing. The sorting is done by extension, without touching the
  // disk (a network share or a sleeping disk would block the event loop); only a "video file" is checked,
  // because it is about to be read at once and a folder named "x.mkv" must not close playback.
  const DropKind kind = drop_kind(path);
  if (kind == DropKind::Video) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error) return std::nullopt;
  }
  return Dropped{.path = std::move(path), .kind = kind};
}

// --- Home screen loop ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<std::optional<std::filesystem::path>, Refusal> run_home(const HomeScreen& h, HomeState& st,
                                                                      const std::string& problem) {
  log_channel("app")->info("home: Open a video, or a file dropped on the window");
  SDL_SetWindowTitle(h.screen.window(), "Kirari Player");
  PlaySettings from_file = st.saved;
  PlaySettings running = home_settings(h, st.saved);
  PlaySettings started = running;
  const auto refresh = [&] { h.ui.set_settings(running, home_choices(h, st, running), true); };
  refresh();
  h.ui.open_settings();
  const auto pick = std::make_shared<FilePick>();
  HomeView view{.problem = problem};
  const RecentStore recent = recent_store(h, st, view);
  bool dirty = false;
  std::int64_t saved_at = host_now_us();
  // play.toml is written outside the interface thread (slow disk); exit waits for the last write.
  LatestWriter writer;
  const auto save = [&] {
    st.saved = settings_to_save(running, from_file, started, h.options);
    writer.post("play.toml", save_job(h.settings_path, st.saved));
    dirty = false;
    saved_at = host_now_us();
  };
  const auto changed = [&](const PlaySettings& wanted) {
    running = with_language(wanted);
    running.volume = h.ui.controls().volume();
    h.ui.set_running(running);
    dirty = true;
  };
  const core::KeyMap& keys = configured_keys();
  const std::int64_t opened = host_now_us();
  std::vector<Input> actions;
  std::optional<std::filesystem::path> chosen;
  bool quit = false;
  // A screen over the home screen that writes play.toml (assistant, calibration): it starts from the
  // up-to-date settings, and the home screen starts again from what it wrote.
  const auto over = [&](bool (*screen)(const HomeScreen&, HomeState&, LatestWriter&)) {
    save();
    quit = !screen(h, st, writer);
    from_file = st.saved;
    started = running = home_settings(h, st.saved);
    refresh();
  };
  std::int64_t last_event = opened;  // at rest, the home screen slows down (home_idle.h)
  while (!chosen && !quit) {
    for (; st.next_key < h.options.keys.size() && host_now_us() - opened >= h.options.keys[st.next_key].first;
         ++st.next_key)
      press(h.options.keys[st.next_key].second, h.screen.window());
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      last_event = host_now_us();
      if (auto dropped = dropped_file(event)) {
        if (!chosen) chosen = std::move(*dropped);
        continue;
      }
      if (h.ui.handle(event, host_now_us(), actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    if (!chosen) chosen = pick->take().or_else([&] { return recent_actions(view, recent); });
    if (pick->take_failure())
      view.problem = i18n::tr("The file dialog could not open: drop a video on this window instead.");
    for (const Input& input : actions) {
      std::visit(Overloaded{[&](const Command& command) {
                              if (std::holds_alternative<cmd::Quit>(command)) quit = true;
                            },
                            [&](const ToggleFullscreen&) { h.screen.set_fullscreen(!h.screen.fullscreen()); },
                            [&](const LeaveFullscreen&) {
                              if (h.ui.settings_open()) {
                                h.ui.close_settings();
                              } else if (h.screen.fullscreen()) {
                                h.screen.set_fullscreen(false);
                              }
                            },
                            [&](const ToggleSettings&) { h.ui.toggle_settings(); },
                            [&](const ToggleMute&) {
                              static_cast<void>(h.ui.controls().toggle_mute());
                              changed(running);
                            },
                            [&](const VolumeStep& step) {
                              static_cast<void>(h.ui.controls().step_volume(step.delta));
                              changed(running);
                            },
                            [&](const ApplySettings& apply) { changed(apply.settings); },
                            [&](const RestartPlayer& restart) {
                              changed(restart.settings);  // written when leaving the home screen, then the
                                                          // restart
                              quit = ask_relaunch(h.paths, {}, std::nullopt, false, RelaunchReason::Settings);
                            },
                            [&](const UseEngine& use) {
                              keep_engine(h, st, use.id);
                              refresh();
                            },
                            [&](const OpenWizard&) { over(home_wizard); },
                            [&](const StartCalibration&) { over(home_calibration); },
                            [&](const PlayFile& play) {
                              if (play.file.empty() || chosen) return;
                              chosen = play.file;
                              st.start = play;
                            },
                            [](const auto&) {}},  // tracks, chapters, export: nothing without a video
                 input);
    }
    actions.clear();
    if (settings_save_due(writer, h.ui, dirty, saved_at, host_now_us())) save();
    st.snapshot.maybe(h.screen, opened);
    view.dialog_open = pick->open();
    const ImDrawData* draw = h.ui.home(host_now_us(), view, actions);
    if (std::exchange(view.open_file, false)) FilePick::show(pick, h.screen.window());
    if (std::exchange(view.show_settings, false)) h.ui.open_settings();
    if (auto shown = h.screen.show(ShowRequest{.ui = draw}); !shown)
      return std::unexpected(std::move(shown.error()));
    (void)SDL_WaitEventTimeout(nullptr, home_wait_ms(host_now_us(), last_event, home_busy(h, view)));
  }
  if (dirty) save();
  if (!chosen) return std::nullopt;
  log_channel("app")->info("home: {}", core::to_utf8(chosen->filename()));
  if (!st.start) h.ui.close_settings();  // PlayFile: the panel stays open
  return chosen;
}

}  // namespace kirari::app::play
