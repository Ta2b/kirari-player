// kirari: "kirari play <file> [options]", or "kirari <file>"; "kirari --register" registers it with the
// system as a video player (default_player.h).
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_messagebox.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

extern "C" {
#include <libavutil/log.h>
}

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <tuple>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <spawn.h>
#include <unistd.h>

extern char** environ;  // NOLINT : env: inherited by the relaunch
#endif
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/bench/auto_bench_run.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/bench_env.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/launch_data.h"
#include "app/play/player/opened_together.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_args.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/session_end.h"
#include "app/play/player/single_instance.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/config_home.h"
#include "app/play/system/console.h"
#include "app/play/system/default_player.h"
#include "app/play/system/update_install.h"
#include "app/play/system/update_thread.h"
#include "app/play/system/update_trial.h"
#include "app/play/system/updater.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/log_file.h"
#include "core/log_history.h"
#include "core/log_redact.h"
#include "core/thread.h"
#include "core/thread_role.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "media/ffmpeg_log.h"

#ifdef _WIN32
// timeapi.h wants windows.h before it.
// clang-format off
#include <windows.h>
#include <timeapi.h>
// clang-format on
#endif

#ifdef _WIN32
// Laptops with two GPUs (Optimus, PowerXpress): the NVIDIA and AMD drivers give the dedicated GPU, at full
// power, to the executable that exports these symbols (RTX 4050 mobile, RX 6500M) rather than the iGPU that
// drives the screen.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;         // NOLINT
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;  // NOLINT
}
#endif

namespace {

// Before SDL_Init: FFmpeg's errors go to the log (its probe warnings are noise), and SDL receives the
// application's name, version and identifier. The identifier becomes the Wayland app_id and the X11 WM_CLASS:
// the desktop ties the window to the .desktop entry (icon, pinning). The mixer of the desktop looks for the
// installed icon by the same name; SDL's own default is a gamepad.
void prepare_libraries() {
  kirari::media::route_ffmpeg_log_to_journal();
  SDL_SetAppMetadata(std::string(kirari::app::play::kAppName).c_str(),
                     std::string(kirari::app::play::installed_version()).c_str(),
                     std::string(kirari::app::play::kAppId).c_str());
  SDL_SetHint(SDL_HINT_AUDIO_DEVICE_APP_ICON_NAME, std::string(kirari::app::play::kAppId).c_str());
  // SDL's double click at the same interval as the deferred pause (ui.h, kDoubleClickUs): a second click
  // after the pause no longer toggles full screen.
  SDL_SetHint(SDL_HINT_MOUSE_DOUBLE_CLICK_TIME, "300");
}

// SDL returns its paths in UTF-8, whatever the system.
std::filesystem::path sdl_path(const char* path) {
  return path != nullptr ? kirari::core::path_from_utf8(path) : std::filesystem::path();
}

// The player, which the registration names: next to SDL_GetBasePath outside macOS, where Kirari.app registers
// through its Info.plist.
#ifdef _WIN32
constexpr std::string_view kExecutable = "kirari.exe";
#else
constexpr std::string_view kExecutable = "kirari";
#endif

// The backends' modules (CMake MODULE libraries: .so outside Windows, macOS included).
#ifdef _WIN32
constexpr std::string_view kModuleSuffix = ".dll";
#else
constexpr std::string_view kModuleSuffix = ".so";
#endif

// The folders where a module is looked for: the executable's, then, in a .app bundle (where SDL_GetBasePath
// returns Contents/Resources), Contents/PlugIns.
std::vector<std::filesystem::path> module_dirs(const std::filesystem::path& base) {
  std::vector<std::filesystem::path> dirs{base};
#ifdef __APPLE__
  dirs.push_back(base / ".." / "PlugIns");
#endif
  return dirs;
}

// The log is open: a refusal is written there.
bool& log_open() {
  static bool open = false;
  return open;
}

int fail(const kirari::Refusal& refusal) {
  if (log_open()) {
    kirari::log_channel("app")->error("{} {}", kirari::name(refusal.code),
                                      refusal.detail);  // stderr included
  } else {
    std::fprintf(stderr, "kirari: %s %s\n", std::string(kirari::name(refusal.code)).c_str(),
                 refusal.detail.c_str());
  }
  return 1;
}

// A refusal before any window, launched by a double click: without a console, nobody reads stderr, a box says
// it. SDL_ShowSimpleMessageBox does without SDL_Init. No box during a scripted run, which must finish on its
// own.
int fail_shown(const kirari::Refusal& refusal, const kirari::app::play::PlayOptions& options) {
  const int code = fail(refusal);
  if (kirari::app::play::scripted_run(options)) return code;
  const std::string text = "kirari: " + refusal.detail;
  SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
  return code;
}

// A refused command line (unknown or removed option, shortcut or .desktop entry from an earlier version) is
// also said in a box when nobody reads stderr: neither a terminal nor a scripted run.
int fail_arguments(const kirari::Refusal& refusal, std::span<const std::string_view> args) {
  const int code = fail(refusal);
  const bool scripted = std::ranges::any_of(args, [](std::string_view arg) {
    return arg.starts_with("--hidden") || arg.starts_with("--keys") || arg.starts_with("--snapshot") ||
           arg.starts_with("--bench-out") || arg.starts_with("--seconds");
  });
#ifdef _WIN32
  const bool terminal = _isatty(_fileno(stderr)) != 0;
#else
  const bool terminal = isatty(STDERR_FILENO) != 0;
#endif
  if (scripted || terminal || kirari::app::play::output_captured()) return code;
  const std::string text =
      kirari::app::play::i18n::tr_format("The player could not start with these options: {}", refusal.detail);
  SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
  return code;
}

// --report=FILE of bench and compare: a missing or protected folder returns 1 with the path.
int write_report(const std::optional<std::filesystem::path>& file, const std::string& report) {
  if (!file) return 0;
  std::ofstream out(*file, std::ios::binary);
  out << report;
  out.flush();
  if (out) return 0;
  return fail({kirari::RefusalCode::FileUnwritable,
               std::format("--report: {} cannot be written", kirari::core::to_utf8(*file))});
}

// Failures are said in a box, except during a scripted run (scripted_run), which must finish on its own: a
// zenity box would wait for a click forever. Set as soon as the options are read.
bool& quiet_failures() {
  static bool quiet = false;
  return quiet;
}

// A line appended to kirari.log when the log is already closed (the relaunch flushed it before execv).
void append_to_log(const std::filesystem::path& log_file, std::string_view line) {
  if (log_file.empty()) return;
  std::ofstream out(log_file, std::ios::binary | std::ios::app);
  // Outside the sink: the cause may quote a path with the user name.
  out << "[error] " << kirari::reduce_log_paths(kirari::redact_log_text(line)) << '\n';
}

// A failed relaunch no longer closes the window without a word. The log is already closed: the cause goes to
// the end of kirari.log, to stderr, and into a box.
int relaunch_failed(const std::filesystem::path& log_file, const std::string& cause) {
  const std::string line = "cannot restart: " + cause;  // i18n-ok: log
  append_to_log(log_file, line);
  std::fprintf(stderr, "kirari: %s\n", line.c_str());
  if (!quiet_failures()) {
    const std::string text = kirari::app::play::i18n::tr("The player could not restart: open it again.");
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
  }
  return 1;
}

// Relaunches the player with the same arguments, after an engine update or the loss of the GPU: it replaces
// this process (POSIX) or starts in its place (Windows). fresh (POSIX): a new process by posix_spawn, the
// caller exiting afterwards; a frozen shutdown cannot do execv, which would wait for the end of a thread
// blocked in a driver ioctl.
int relaunch(const std::filesystem::path& executable, int argc, char** argv,
             kirari::app::play::RelaunchedFor reason, const std::filesystem::path& log_file,
             bool fresh = false) {
  const std::vector<std::string_view> launched(argv + 1, argv + argc);
  const std::vector<std::string> kept = kirari::app::play::relaunch_arguments(launched, reason);
  kirari::log_channel("app")->info("relaunch ({})", reason == kirari::app::play::RelaunchedFor::None
                                                        ? "as launched"
                                                        : kirari::app::play::relaunched_name(reason));
  kirari::app::play::end_session();  // an intended relaunch is not a crash
  kirari::close_log();               // execv replaces the process: the log queue is written before
#ifdef _WIN32
  static_cast<void>(fresh);  // _wspawnv always launches a new process
  // Wide strings, whatever the code page: a folder named in Japanese does not depend on the UTF-8 manifest.
  // The arguments are UTF-8 (the manifest's argv), quoted, then widened. Kept until the launch.
  const auto wide = [](const std::string& utf8) { return kirari::core::path_from_utf8(utf8).native(); };
  const std::wstring program = executable.native();
  std::vector<std::wstring> arguments{
      wide(kirari::app::play::windows_quoted(kirari::core::to_utf8(executable)))};
  for (const std::string& argument : kept)
    arguments.push_back(wide(kirari::app::play::windows_quoted(argument)));
  std::vector<const wchar_t*> pointers;
  for (const std::wstring& argument : arguments) pointers.push_back(argument.c_str());
  pointers.push_back(nullptr);
  if (_wspawnv(_P_NOWAIT, program.c_str(), pointers.data()) != -1) return 0;
  const int error = errno;
  return relaunch_failed(log_file, std::format("_wspawnv: {} (errno {})", std::strerror(error), error));
#else
  // In an AppImage, the .AppImage file: close_on_exec_all makes the mount disappear at relaunch.
  const std::filesystem::path program =
      kirari::app::play::relaunch_program(executable, kirari::app::play::appimage_launcher());
  kirari::app::play::close_on_exec_all();
  // The new process reads its base priority from its first thread: the playback raise does not pass to it.
  kirari::base_priority_for_exec();
  std::vector<char*> arguments{const_cast<char*>(program.c_str())};
  for (const std::string& argument : kept) arguments.push_back(const_cast<char*>(argument.c_str()));
  arguments.push_back(nullptr);
  char** env = environ;  // env: inherited
  if (fresh) {
    pid_t child = 0;
    const int spawned = posix_spawn(&child, program.c_str(), nullptr, nullptr, arguments.data(), env);
    if (spawned == 0) return 0;
    return relaunch_failed(log_file,
                           std::format("posix_spawn: {} (errno {})", std::strerror(spawned), spawned));
  }
  execve(program.c_str(), arguments.data(), env);
  const int error = errno;  // execve only returns on failure
  return relaunch_failed(log_file, std::format("execve: {} (errno {})", std::strerror(error), error));
#endif
}

// The relaunch that a shutdown stuck on the GPU does itself (relaunch_target.h: exit_stuck), with the
// launch's arguments. Set once by run_player, read by the guard on its thread.
struct StuckRelaunch {
  std::filesystem::path executable;
  int argc = 0;
  char** argv = nullptr;
  std::filesystem::path log_file;
  std::filesystem::path target;  // relaunch.txt
  // The reason ask_relaunch gave (PlayerPaths::relaunch_reason): a setting's restart stuck on a mute network
  // share is not a GPU loss.
  const kirari::app::play::RelaunchedFor* reason = nullptr;
};
StuckRelaunch& stuck_relaunch_args() {
  static StuckRelaunch args;
  return args;
}
void relaunch_when_stuck() {
  const StuckRelaunch& args = stuck_relaunch_args();
  // The relaunch asked for, replayed with its reason; without one, a stuck shutdown is taken for a GPU that
  // no longer answers.
  const auto reason = args.reason != nullptr ? *args.reason : kirari::app::play::RelaunchedFor::GpuLost;
  kirari::app::play::reopen_left_video(args.target, kirari::app::play::take_left_files(),
                                       kirari::core::unix_now_s());
  if (args.argv != nullptr)
    (void)relaunch(args.executable, args.argc, args.argv, reason, args.log_file, /*fresh=*/true);
}
// The engines' folder, and the relaunch armed before playback.
void before_play(const kirari::app::play::PlayerPaths& paths, int argc, char** argv,
                 const std::filesystem::path& log_file) {
  std::error_code error;
  std::filesystem::create_directories(paths.engines, error);
  stuck_relaunch_args() = StuckRelaunch{.executable = paths.executable,
                                        .argc = argc,
                                        .argv = argv,
                                        .log_file = log_file,
                                        .target = kirari::app::play::relaunch_target_file(paths),
                                        .reason = paths.relaunch_reason};
  kirari::app::play::set_stuck_relaunch(&relaunch_when_stuck);
}

// The player's closing, once its threads have stopped: the single instance goes, then SDL. Only the user's
// player (the instance holder) installs an update, the one the user asked for, when it restarts (restarting:
// the update screen or "Restart to install" asked for it, update_thread.h); the relaunch then starts the new
// version. When there is something to do, it takes the install lock before it lets the instance go, so a
// player launched meanwhile waits for it (update_trial.h), and lets it go before SDL_Quit, which can hang on
// a driver. A player that comes back keeps the instance while it installs, so the video another launch
// brings meanwhile is its own to reopen. A clean closing first ends the trial of the version in place. A
// relaunch after a lost device (reason) is not a clean closing: it neither proves the trial nor installs.
// The waits for the instance's thread and for SDL are guarded: no window shows the process any more. The
// installation is not, which a slow disk may make last. Returns why the player starts again, if it does: also
// on a video another launch handed over while it was closing for good.
std::optional<kirari::app::play::RelaunchedFor> close_player(
    std::shared_ptr<kirari::app::play::InstanceListener>& instance,
    kirari::app::play::SessionEnd& session_end, const kirari::app::play::PlayerPaths& paths,
    const std::expected<void, kirari::Refusal>& played, bool restarting,
    kirari::app::play::RelaunchedFor reason) {
  using kirari::app::play::RelaunchedFor;
  const bool lost = restarting && (reason == RelaunchedFor::GpuLost || reason == RelaunchedFor::CudaCrash ||
                                   reason == RelaunchedFor::SurfaceLost);
  const bool clean = played || played.error().code == kirari::RefusalCode::Cancelled;
  const bool comes_back = played && restarting;
  const bool holds_instance = instance != nullptr;
  const std::filesystem::path target = kirari::app::play::relaunch_target_file(paths);
  std::optional<kirari::app::play::CloseWatch> stuck;
  const auto guard = [&stuck] {
    stuck.emplace(kirari::app::play::kCloseWaitLimit, [] {
      kirari::app::play::exit_stuck(std::format(
          "closing the player blocked for {} s (the instance's channel, or the system's window and sound)",
          kirari::app::play::kCloseWaitLimit.count()));
    });
  };
  {
    std::optional<kirari::onnx::KeyLock> held;
    if (instance && !paths.data.empty() && !lost && kirari::app::play::update_work_at_close(paths, clean)) {
      if (auto locked = kirari::app::play::lock_install(paths.data, true))
        held.emplace(std::move(*locked));
      else
        kirari::app::play::update_held_back(paths, comes_back, locked.error());
    }
    if (!comes_back) {
      guard();
      instance.reset();
      stuck.reset();
    }
    if (held) kirari::app::play::install_update_at_close(paths, clean, comes_back, *held);
    guard();
    instance.reset();  // before SDL_Quit: the channel's thread pushes into SDL's queue
  }
  if (comes_back)
    kirari::app::play::reopen_left_video(target, kirari::app::play::take_left_files(),
                                         kirari::core::unix_now_s());
  const bool left = !comes_back && holds_instance && clean &&
                    kirari::app::play::start_again_on_left_video(target, kirari::core::unix_now_s());
  session_end.leave_queue();  // its thread pushes into SDL's queue too
  SDL_Quit();
  // Last: the installation can outlast the freshness of the video to reopen.
  if (comes_back || left) kirari::app::play::redate_relaunch_target(target, kirari::core::unix_now_s());
  if (left) return RelaunchedFor::Settings;
  return comes_back ? std::optional(reason) : std::nullopt;
}

// "kirari compare <file> --a=… --b=…": two chains side by side (auto_bench_run.h).
int run_compare_command(const std::vector<std::string_view>& args) {
  namespace play = kirari::app::play;
  const auto options = play::parse_compare_options(args);
  if (!options) {
    std::fputs(play::compare_usage().c_str(), stderr);
    return fail(options.error());
  }
  if (options->help) {
    std::fputs(play::compare_usage().c_str(), stdout);
    return 0;
  }
  std::error_code error;
  const auto work = std::filesystem::temp_directory_path(error) / "kirari-compare";
  std::filesystem::create_directories(work, error);
  const auto compare_data = kirari::app::play::prefs_dir();
  const play::BenchPlan plan{.executable = sdl_path(SDL_GetBasePath()) / std::string(kExecutable),
                             .video = options->file,
                             .work_dir = work,
                             .data = compare_data,
                             .diagnostics = play::local_data(compare_data),
                             .seconds = options->seconds,
                             .fullscreen = options->fullscreen};
  const play::Variant a{.name = "A", .args = options->a, .settings = options->a_settings};
  const play::Variant b{.name = "B", .args = options->b, .settings = options->b_settings};
  const auto outcome = play::run_compare(plan, a, b, std::stop_token{}, [](const std::string& step) {
    std::fprintf(stdout, "%s\n", step.c_str());
    std::fflush(stdout);
  });
  std::filesystem::remove_all(work, error);
  if (!outcome) return fail(outcome.error());
  const std::string report = play::format_compare_report(*outcome);
  std::fputs(report.c_str(), stdout);
  return write_report(options->report, report);
}

// "kirari bench <file>": the runs are "kirari play" processes; this one opens neither a window nor SDL.
int run_bench_command(const std::vector<std::string_view>& args) {
  namespace play = kirari::app::play;
  const auto options = play::parse_bench_options(args);
  if (!options) {
    std::fputs(play::bench_usage().c_str(), stderr);
    return fail(options.error());
  }
  if (options->help) {
    std::fputs(play::bench_usage().c_str(), stdout);
    return 0;
  }
  const auto base = sdl_path(SDL_GetBasePath());
  const auto data = kirari::app::play::prefs_dir();
  std::error_code error;
  const auto work = std::filesystem::temp_directory_path(error) / "kirari-bench";
  std::filesystem::create_directories(work, error);
  const play::BenchPlan plan{.executable = base / std::string(kExecutable),
                             .video = options->file,
                             .work_dir = work,
                             .data = data,
                             .diagnostics = play::local_data(data),
                             .seconds = options->seconds,
                             .fullscreen = options->fullscreen,
                             .silent = options->silent};
  const auto report = play::evaluate_machine(plan, data, std::stop_token{}, [](const std::string& step) {
    std::fprintf(stdout, "%s\n", step.c_str());
    std::fflush(stdout);
  });
  std::filesystem::remove_all(work, error);
  if (!report) return fail(report.error());
  std::fputs(report->report.c_str(), stdout);
  return write_report(options->report, report->report);
}

// A whole option value within [low, high]: "abc" or "99999" never give 0 or an absurd value.
bool int_in(std::string_view text, int low, int high, int& out) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() || value < low || value > high) return false;
  out = value;
  return true;
}

// "kirari calibrate [--display-height=N] [--display-hz=N] [--tier=N] [--no-matrix] [--visible]": the
// calibration screen's search, from the command line (runs on a measurement machine); writes this display's
// calibration file in the user's data. --tier: the card's level (0 Economy to 4 Ultra), which gives the
// models played (auto_config.h); this command does not open the card and cannot estimate it: without
// --tier, 3 (Quality, Tier::Quality), the level of the measurement machine's RTX 4070 Ti. --no-matrix: the
// models of a card without matrix units (ArtCNN C4F16 instead of SPAN), which it cannot guess either.
int run_calibrate_command(const std::vector<std::string_view>& args) {
  namespace play = kirari::app::play;
  int display_height = 2160;
  int tier = static_cast<int>(play::Tier::Quality);
  bool silent = true;
  bool matrices = true;
  int display_hz = 0;  // 0: unknown, the file of the height alone
  constexpr const char* kUsage =
      "kirari calibrate [--display-height=N 360..4320] [--display-hz=N 24..500] [--tier=N 0..4] "
      "[--no-matrix] [--visible]\n";
  for (const std::string_view arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fputs(kUsage, stdout);
      return 0;
    }
    if (arg.starts_with("--tier=")) {
      if (!int_in(arg.substr(7), 0, play::kTierCount - 1, tier)) {
        std::fputs("kirari calibrate: --tier=N, N from 0 (Economy) to 4 (Ultra)\n", stderr);
        return 2;
      }
    } else if (arg.starts_with("--display-height=")) {
      if (!int_in(arg.substr(17), 360, 4320, display_height)) {
        std::fputs("kirari calibrate: --display-height=N, N from 360 to 4320\n", stderr);
        return 2;
      }
    } else if (arg.starts_with("--display-hz=")) {
      if (!int_in(arg.substr(13), 24, 500, display_hz)) {
        std::fputs("kirari calibrate: --display-hz=N, N from 24 to 500\n", stderr);
        return 2;
      }
    } else if (arg == "--visible") {
      silent = false;
    } else if (arg == "--no-matrix") {
      matrices = false;  // the models of a card without matrix units (calibration_models)
    } else {
      std::fputs(kUsage, stderr);
      return 2;
    }
  }
  const auto base = sdl_path(SDL_GetBasePath());
  // The player's settings folder (settings.toml, chosen engines), like the bench panel.
  const auto data = kirari::app::play::prefs_dir();
  std::error_code error;
  const play::BenchPlan plan{.executable = base / std::string(kExecutable),
                             .video = kirari::app::play::local_data(data) / std::string(play::kBenchClipName),
                             .work_dir = play::calibration_work_dir(data),
                             .data = data,
                             .diagnostics = play::local_data(data),
                             .silent = silent,
                             .display_width = display_height * 16 / 9,
                             .display_height = display_height,
                             .display_hz = static_cast<double>(display_hz),
                             .matrices = matrices};
  // The user's play.toml: its Auto stages bound the search like the player's own calibration. The engine
  // asked is left unknown: the one that played stands for it (calibration_use).
  const play::PlaySettings base_settings =
      play::load_settings(data / "play.toml").value_or(play::PlaySettings{});
  // Each trial as it starts and as it is read, like the calibration screen.
  const play::SearchWatch watch{.starts =
                                    [](const play::ChainCandidate& chain) {
                                      std::fprintf(stdout, "trying %s\n", play::describe(chain).c_str());
                                      std::fflush(stdout);
                                    },
                                .recorded =
                                    [](const play::CandidateTrial& trial) {
                                      std::fprintf(stdout, "  %s, %.1f / %.0f fps\n",
                                                   trial.holds ? "holds" : "does not hold", trial.fps,
                                                   trial.target_fps);
                                      std::fflush(stdout);
                                    }};
  const auto done = play::calibrate_machine(
      plan, base_settings, display_height, static_cast<play::Tier>(tier), std::stop_token{}, watch,
      {.span = base_settings.auto_sharper, .rife = base_settings.auto_smoother});
  if (!done) return fail(done.error());
  std::fprintf(
      stdout, "SPAN %s FP16, RIFE %s\n",
      done->models.span.empty() ? std::string(play::kDefaultModelFile).c_str() : done->models.span.c_str(),
      done->models.rife.c_str());
  for (const play::CandidateTrial& t : done->tried)
    std::fprintf(stdout, "%-48s %s  %.1f / %.0f fps, 1 %% low %.1f, %.1f %% lost%s\n",
                 play::describe(t.chain).c_str(), t.holds ? "holds        " : "does not hold", t.fps,
                 t.target_fps, t.low_fps, t.lost_percent, t.chain == done->chosen ? "  ← recommended" : "");
  if (!done->unsaved) return 0;
  std::fputs("kirari calibrate: the profile could not be written (see the log)\n", stderr);
  return 1;
}

// --register, --unregister: the registration with the system, then exit. The Windows uninstaller runs
// --unregister (tools/release/windows/kirari.iss).
int run_registration(kirari::app::play::Registration registration,
                     const kirari::app::play::PlayerPlace& place) {
  namespace play = kirari::app::play;
  const auto unregister = [&place] {
#ifdef _WIN32
    return play::unregister_for_good(place, play::paths::engine_settings(place.app_data));
#else
    return play::unregister_player(place);
#endif
  };
  const auto done =
      registration == play::Registration::Register ? play::register_player(place) : unregister();
  if (!done) return fail(done.error());
  std::fprintf(stdout, "%s\n", done->c_str());
  return 0;
}

// What claim_player took back of the player's first name, said once the log is open.
std::vector<std::string>& adopted_data() {
  static std::vector<std::string> lines;
  return lines;
}

// The session's log; returns its file (empty: stderr only). trial_dir: --data-dir, where settings and log
// then go (the benchmark's runs). owner: this launch holds the player instance; another one (a scripted run
// on the user's folder) writes its own kirari-scripted.log, so the log of the player already open is neither
// rotated away nor mixed. alone: why it holds none (InstanceClaim). debug: --log-debug, the debug lines too
// (info otherwise).
std::filesystem::path open_journal(const std::filesystem::path& home, const std::filesystem::path& data,
                                   const std::filesystem::path& trial_dir, bool owner,
                                   const std::string& alone, bool debug) {
  // The log also goes to <data>/kirari.log, started anew at each launch: opened from the Finder or Explorer,
  // the player has no terminal, and it is the file to attach to a report. Without a file (read-only folder,
  // path outside the code page), stderr only. Each line goes in cleaned: the home folder becomes "~".
  kirari::set_log_home(kirari::core::to_utf8(home));
  std::vector<spdlog::sink_ptr> sinks{
      kirari::redacting_sink(std::make_shared<spdlog::sinks::stderr_color_sink_mt>())};
  // Log and minidumps in the local folder (not in Windows' roaming profile); those of an earlier version move
  // there, which is said once the log is open.
  std::vector<std::string> moved = std::exchange(adopted_data(), {});
  std::filesystem::path diagnostics = trial_dir.empty() ? data : trial_dir;
  if (trial_dir.empty() && !data.empty()) {
    diagnostics = kirari::app::play::local_data(data);
    kirari::app::play::move_diagnostics(data, diagnostics,
                                        [&](const std::string& line) { moved.push_back(line); });
  }
  const std::filesystem::path log_file = diagnostics.empty()           ? std::filesystem::path()
                                         : owner || !trial_dir.empty() ? diagnostics / "kirari.log"
                                                                       : diagnostics / "kirari-scripted.log";
  if (!log_file.empty()) {
    // Bounded during the session: past 32 MB, kirari.log becomes kirari.1.log (then kirari.2.log), an evening
    // of playback no longer fills the disk.
    constexpr std::size_t kLogBytes = std::size_t{32} * 1024 * 1024;
    constexpr std::size_t kLogParts = 2;
    kirari::rotate_session_logs(log_file, kirari::app::play::kKeptSessionLogs, kLogParts);
    // Opened by its path (UTF-16 under Windows): a data folder with a Japanese name no longer makes the log
    // go away without a word.
    if (spdlog::sink_ptr file_sink = kirari::log_file_sink(log_file, kLogBytes, kLogParts))
      sinks.push_back(kirari::redacting_sink(std::move(file_sink)));
  }
  const bool logs_to_file = sinks.size() > 1;
  sinks.push_back(kirari::redacting_sink(kirari::log_history_sink(kirari::log_history())));
  kirari::install_log_sinks(std::move(sinks), debug ? spdlog::level::debug : spdlog::level::info,
                            /*asynchronous=*/true);  // 1.11
  log_open() = true;
  if (logs_to_file) {
    // A crash in a driver flushes nothing (no safe flush from a signal): a quarter of a second at most is
    // lost, the stage that was running stays in the log.
    spdlog::flush_every(std::chrono::milliseconds(250));
    kirari::log_channel("app")->info("log: {} · kirari {}", kirari::core::to_utf8(log_file.filename()),
                                     kirari::app::play::installed_version());
  } else if (!log_file.empty()) {
    kirari::log_channel("app")->warn("log: {} does not open, stderr only",
                                     kirari::core::to_utf8(log_file.filename()));
  }
  for (const std::string& line : moved) kirari::log_channel("app")->info("data: {}", line);
  if (!alone.empty()) kirari::log_channel("app")->warn("instance: {}", alone);
  return log_file;
}

// A role refused by the system (MMCSS, rtkit) is said once in the log; otherwise, a frame rate drifting under
// load could not be told apart from a player defect.
void report_role_refusals() {
  kirari::set_role_refusal_reporter([](kirari::ThreadRole role, const char* what) noexcept {
    try {
      kirari::log_channel("app")->warn("thread role {}: {}",
                                       role == kirari::ThreadRole::Background ? "background"
                                       : role == kirari::ThreadRole::Awaited  ? "awaited"
                                       : role == kirari::ThreadRole::Audio    ? "audio"
                                                                              : "playback",
                                       what);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the log failed, the role stays as it is
    }
  });
}

// The player, then waiting for a write that the end of a video did not wait for (slow disk): it finishes
// before the process leaves. The channel stays held until close_player, but no longer takes files: nobody
// reads SDL's queue any more.
std::expected<void, kirari::Refusal> play_then_settle(const kirari::app::play::PlayOptions& options,
                                                      const kirari::app::play::PlayerPaths& paths) {
  auto played = kirari::app::play::play(options, paths);
  kirari::app::play::mark_instance_closing();
  kirari::app::play::LatestWriter::wait_abandoned(std::chrono::seconds(5));
  return played;
}

// A launch that does not hold the player instance (--data-dir, bench, --keys, --snapshot): it shares the
// settings folder without being the user's player.
bool scripted_launch(const kirari::app::play::PlayOptions& options, std::span<const std::string_view> args) {
  return options.data_dir || options.bench_out || !kirari::app::play::shares_instance(args);
}

// The report's marks and facts, with what sets this launch apart from a double click: its options and the
// bench variables of its environment. A shortcut that keeps --sdr or a variable left from a trial explains a
// picture the settings do not.
void start_report(const std::filesystem::path& settings_dir, const std::filesystem::path& log_file,
                  const kirari::app::play::PlayOptions& options, std::span<const std::string_view> args) {
  namespace play = kirari::app::play;
  play::start_diagnostics(settings_dir, log_file, options.relaunched, scripted_launch(options, args));
  std::string launch = play::launch_options_text(args);
  if (const std::string bench = play::all_bench_text(); !bench.empty())
    launch += (launch.empty() ? "" : " ") + bench;
  if (launch.empty()) return;
  kirari::log_channel("app")->info("launch options: {}", launch);
  play::note_report_fact("Launch options", launch);
}

// A single player: a double click on a video opens it in the window already there. Nothing to claim for a
// launch that is not the user's player (--data-dir, bench, a scripted run). The data of the player's first
// name are taken back before: the channel and the log would fill the folder.
kirari::app::play::InstanceClaim claim_player(const kirari::app::play::PlayOptions& options,
                                              std::span<const std::string_view> args,
                                              const std::filesystem::path& data) {
  if (options.data_dir || options.bench_out || data.empty() || !kirari::app::play::shares_instance(args))
    return {};
  adopted_data() = kirari::app::play::adopt_ajp_data(data);
  std::vector<std::string> files;
  std::error_code absolute;
  const std::filesystem::path file = std::filesystem::absolute(options.file, absolute);
  if (!options.file.empty()) files.push_back(kirari::core::to_utf8(file));
  const bool relaunched = options.relaunched != kirari::app::play::RelaunchedFor::None;
  // A relaunched player takes the old one's place, even if it still holds the channel.
  auto claim =
      kirari::app::play::claim_instance(data, kirari::app::play::instance_key(data), files, relaunched);
  // The player that opens: the other files of the same gesture reach it from the start of SDL's clock on.
  if (!claim.forwarded && !relaunched && !files.empty())
    static_cast<void>(kirari::app::play::opens_now(file, 0));
  return claim;
}

// The user's player, before it loads anything from its folder (update_trial.h). A version installed at the
// last closing that failed twice since, or an installation cut in the middle: the previous version is back,
// and starts in this one's place. Also after waiting for another process of the player that was installing:
// this one started from the old files. It starts again as it was launched (relaunched): on its own video for
// a launch by the user, on the one to reopen for a restart, or on the video another launch handed over
// meanwhile. An installation that still runs after the wait, or a rollback that could not finish, is said,
// and the launch stops. The exit code when this launch stops here.
std::optional<int> update_step(std::shared_ptr<kirari::app::play::InstanceListener>& instance,
                               const kirari::app::play::PlayerPlace& place, int argc, char** argv,
                               kirari::app::play::RelaunchedFor relaunched,
                               const std::filesystem::path& log_file) {
  namespace play = kirari::app::play;
  if (!instance) return std::nullopt;
  const play::TrialStep step = play::begin_update_trial(play::paths::update_state(place.app_data),
                                                        play::launch_install_place(place.executable));
  if (step == play::TrialStep::Go) return std::nullopt;
  if (step == play::TrialStep::Relaunch) play::keep_files_for_relaunch();
  instance.reset();
  if (step == play::TrialStep::Busy) {
    const std::string text =
        play::i18n::tr("Kirari is still installing an update. Open it again in a moment.");
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, "Kirari Player", text.c_str(), nullptr);
    return 0;
  }
  if (step == play::TrialStep::Broken) {
    const std::string text = play::i18n::tr(
        "Some files of the previous version of Kirari could not be put back. Close the other programs, then "
        "open Kirari again; if this persists, install Kirari again.");
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
    return 1;
  }
  const std::filesystem::path target = play::relaunch_target_file(place.app_data);
  const std::int64_t now_s = kirari::core::unix_now_s();
  if (relaunched != play::RelaunchedFor::None)
    play::reopen_left_video(target, play::take_left_files(), now_s);
  else if (play::start_again_on_left_video(target, now_s))
    relaunched = play::RelaunchedFor::Settings;
  return relaunch(place.executable, argc, argv, relaunched, log_file);
}

// This account's folders, and the language of all that is said from here on: the commands, and the refusal of
// an option, speak it too.
struct Account {
  std::filesystem::path home;
  std::filesystem::path data;  // empty: refused, for the reason below
  std::string no_data;
};
Account settle_account() {
  namespace play = kirari::app::play;
  Account account{.home = sdl_path(SDL_GetUserFolder(SDL_FOLDER_HOME)), .data = play::prefs_dir()};
  if (account.data.empty()) account.no_data = SDL_GetError();
  // The system's language and reduced motion, before any setting: the defaults take them.
  play::read_system_preferences(account.home);
  if (!account.data.empty()) play::set_launch_language(play::paths::play_settings(account.data));
  return account;
}

// This copy of the player, in this account and this session.
kirari::app::play::PlayerPlace place_here(const Account& account, const std::filesystem::path& base) {
  namespace play = kirari::app::play;
  return {.executable = base / std::string(kExecutable),
          .home = account.home,
          .data = play::user_data(account.data),
          .config = play::config_home().value_or(std::filesystem::path()),
          .data_dirs = play::system_data_dirs(),
          .app_data = account.data};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
int run_player(int argc, char** argv, kirari::app::play::SessionEnd& session_end) {
  // The four CUDA lanes, the decoding stream, the copy stream and the networks' auxiliary streams share 8
  // hardware queues by default: unrelated streams line up there. 32 gives one to each, under Linux as under
  // Windows (where MSVC's CRT carries the variable into the process environment, which nvcuda.dll reads).
  // Read at the first CUDA call: set here, before any library; a user value takes precedence.
  SDL_setenv_unsafe("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
#if defined(__linux__)
  // Mesa's Intel driver (ANV) only exposes one graphics queue, which the display and the engines would share:
  // two, each its own context on the render engine, which the GPU alternates by time slices. A value already
  // set by the user wins; other drivers ignore it. Read when the Vulkan instance enumerates the devices; set
  // here, before any thread: glibc's getenv is not safe against a concurrent setenv (fontconfig's thread).
  SDL_setenv_unsafe("ANV_QUEUE_OVERRIDE", "gc=2", 0);
#endif
#ifdef _WIN32
  // The DLLs a loaded library asks for by name alone (the CUDA runtime) are no longer looked for in
  // the PATH or the current folder: the player's folder, System32, and the folders core/dynamic_library.cpp
  // adds for each opened library.
  SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  // 1 ms timer: short waits (export drain, startup) are not rounded to Windows' default 15.6 ms. The playback
  // frame rate, for its part, follows the swapchain.
  timeBeginPeriod(1);
#ifdef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
  // Windows 11 otherwise ignores the requested resolution of a process whose window is hidden, and may
  // throttle it for power saving: playback is not background work.
  PROCESS_POWER_THROTTLING_STATE throttling{.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                            .ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED |
                                                           PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
                                            .StateMask = 0};
  SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &throttling, sizeof(throttling));
#endif
#endif
  kirari::app::play::leave_lone_console();
  const Account account = settle_account();
  const std::filesystem::path& data = account.data;
  std::vector<std::string_view> args(argv + 1, argv + argc);
  if (!args.empty() && args.front() == "bench") {
    args.erase(args.begin());
    return run_bench_command(args);
  }
  if (!args.empty() && args.front() == "calibrate") {
    args.erase(args.begin());
    return run_calibrate_command(args);
  }
  if (!args.empty() && args.front() == "compare") {
    args.erase(args.begin());
    return run_compare_command(args);
  }
  if (!args.empty() && args.front() == "play") args.erase(args.begin());
  const auto options = kirari::app::play::parse_play_options(args);
  if (!options) {
    std::fputs(kirari::app::play::play_usage().c_str(), stderr);
    return fail_arguments(options.error(), args);
  }
  if (const auto text = kirari::app::play::help_or_version(*options)) {
    std::fputs(text->c_str(), stdout);
    return 0;
  }
  quiet_failures() = kirari::app::play::scripted_run(*options);
  const auto base = sdl_path(SDL_GetBasePath());
  const bool normal_launch = !options->data_dir && !options->bench_out;
  if (data.empty())  // play.toml and engines/ would go into the current folder
    return fail_shown({kirari::RefusalCode::FileUnwritable, "SDL_GetPrefPath: " + account.no_data}, *options);
  const kirari::app::play::PlayerPlace place = place_here(account, base);
  if (options->registration != kirari::app::play::Registration::None)
    return run_registration(options->registration, place);
  // Returned before each relaunch.
  auto claim = claim_player(*options, args, data);
  if (claim.forwarded) return 0;
  std::shared_ptr<kirari::app::play::InstanceListener> instance = std::move(claim.listener);
  // --data-dir: settings, profiles and log elsewhere (the benchmark's runs); engines and models stay.
  std::filesystem::path settings_dir = data;
  if (options->data_dir) {
    settings_dir = *options->data_dir;
    std::error_code made;
    std::filesystem::create_directories(settings_dir, made);
    kirari::app::play::set_launch_language(kirari::app::play::paths::play_settings(settings_dir));
  }
  const std::filesystem::path log_file =
      open_journal(place.home, data, options->data_dir ? settings_dir : std::filesystem::path(),
                   instance != nullptr, claim.alone, options->log_debug);
  start_report(settings_dir, log_file, *options, args);
  report_role_refusals();
  if (normal_launch) {
    if (const auto stopped = update_step(instance, place, argc, argv, options->relaunched, log_file))
      return *stopped;
  }
  for (const std::string& flag : options->retired_flags)
    kirari::log_channel("app")->warn(
        "option {} removed: no effect (its setting is the default or no longer exists)", flag);
  // The main thread presents the frames: it goes ahead of background work (core/thread_role.h).
  kirari::set_thread_role(kirari::ThreadRole::Playback);
  if (options->bake_looks) {
    const auto baked =
        kirari::app::play::bake_looks(kirari::app::play::paths::play_settings(settings_dir),
                                      kirari::app::play::local_data(data) / "luts", *options->bake_looks);
    if (!baked) return fail(baked.error());
    return 0;
  }
  prepare_libraries();
  if (!SDL_Init(SDL_INIT_VIDEO))
    return fail_shown({kirari::RefusalCode::LibraryUnavailable, std::string("SDL_Init: ") + SDL_GetError()},
                      *options);
  session_end.listen();
  // Linux: the main thread and the playback threads go ahead of background work (rtkit if needed).
  {
    const bool raised = kirari::set_thread_priority_raiser(
        []() noexcept { return SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_HIGH); });
#ifdef __linux__
    kirari::log_channel("app")->info("high priority: {}", raised ? "granted" : "refused");
#else
    static_cast<void>(raised);
#endif
  }
  // Audio is optional: without a server or a sound card (virtual machine, session without PipeWire), the
  // video plays on the host clock (the audio sink retries the initialization and reports its refusal) instead
  // of not starting. The connection to PipeWire or WASAPI happens before the window; its duration is reported
  // when it is noticeable.
  const auto audio_from = std::chrono::steady_clock::now();
  if (!SDL_InitSubSystem(SDL_INIT_AUDIO))
    kirari::log_channel("app")->warn("audio unavailable, playing without sound: {}", SDL_GetError());
  if (const auto took = std::chrono::steady_clock::now() - audio_from; took > std::chrono::milliseconds(100))
    kirari::log_channel("app")->info("audio ready in {} ms",
                                     std::chrono::duration_cast<std::chrono::milliseconds>(took).count());
  const kirari::app::play::DataPlaces places = kirari::app::play::settle_data(data, place, normal_launch);
  const std::filesystem::path& heavy = places.heavy;
  const std::filesystem::path& cache = places.cache;
  bool engines_updated = false;  // an engine updated or the GPU lost: the player relaunches (play())
  auto relaunch_reason = kirari::app::play::RelaunchedFor::EngineUpdated;
  kirari::app::play::PlayerPaths paths{
      .home = place.home,
      .data = data,  // the player's data folder
      .executable = place.executable,
      .engines = cache / "engines",
      .heavy = heavy,
      .cache = cache,
      .settings = settings_dir,
      .models = base / "models",
      .relaunch = &engines_updated,
      .relaunch_reason = &relaunch_reason,
      .updates = instance != nullptr && normal_launch,
  };
  // CUDA first (NVIDIA cards), then Vulkan (the fallback everywhere); each next to the executable, then in
  // the build tree.
  const auto beside = [&](std::string_view backend) {
    for (const std::filesystem::path& dir : module_dirs(base))
      paths.backends.push_back(
          dir / (std::string("kirari_backend_") + std::string(backend) + std::string(kModuleSuffix)));
  };
  beside("cuda");
#ifdef KIRARI_BACKEND_CUDA
  paths.backends.emplace_back(KIRARI_BACKEND_CUDA);
#endif
  beside("metal");
#ifdef KIRARI_BACKEND_METAL
  paths.backends.emplace_back(KIRARI_BACKEND_METAL);
#endif
  beside("vulkan");
#ifdef KIRARI_BACKEND_VULKAN
  paths.backends.emplace_back(KIRARI_BACKEND_VULKAN);
#endif
  before_play(paths, argc, argv, log_file);
  const auto played = play_then_settle(*options, paths);
  if (const auto again = close_player(instance, session_end, paths, played, engines_updated, relaunch_reason))
    return relaunch(place.executable, argc, argv, *again, log_file);
  if (played) return 0;
  // The window closed during a wait (engine, probe) is an intended exit: neither an error nor code 1.
  if (played.error().code == kirari::RefusalCode::Cancelled) {
    kirari::log_channel("app")->info("closed while waiting: {}", played.error().detail);
    return 0;
  }
  // Through the log, which also writes it to stderr: the refusal stays in kirari.log.
  kirari::log_channel("app")->error("{} {}", kirari::name(played.error().code), played.error().detail);
  // Launched by a double click, nobody reads stderr: the window does not close without a word. No box during
  // a scripted run (--keys, --snapshot, bench), which must finish on its own, nor for an intended
  // cancellation.
  if (!quiet_failures()) {
    namespace i18n = kirari::app::play::i18n;
    std::string text =
        i18n::tr_format("Playback stopped: {}.", kirari::app::play::visible_error(played.error()));
    if (!log_file.empty()) text += "\n\n" + i18n::tr_format("Details in {}", kirari::core::to_utf8(log_file));
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
  }
  return 1;
}

}  // namespace

// An exception that leaves the player, or a std::terminate, leaves its cause in kirari.log and flushes the
// log's asynchronous queue before stopping.
int main(int argc, char** argv) {
#ifndef _WIN32
  // The log also goes to stderr: once its reader is gone, the next line would kill the player. Child
  // processes take the default back (core/process_posix.cpp).
  std::signal(SIGPIPE, SIG_IGN);
#endif
  kirari::install_terminate_flush();
  kirari::install_system_thread_names();  // Nsight, gdb and the dumps name each thread
  bool threw = true;                      // set back to false by run_player when it returns
  kirari::app::play::SessionEnd session_end;
  const int code = kirari::run_logged([&] {
    const int returned = run_player(argc, argv, session_end);
    threw = false;
    return returned;
  });
  if (threw) {
    // An exception (memory full) no longer closes the window without a word, and the session stays marked
    // open: the next launch attaches this log to the report.
    if (!quiet_failures()) {
      const std::string text = kirari::app::play::i18n::tr("The player stopped on an internal error.");
      SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
    }
  } else {
    kirari::app::play::end_session(code != 0);  // an exit that comes back up to here is not a crash
  }
  session_end.finish();
  // A file probe stuck on a silent share (run_pumped_for): an instant to finish, otherwise the process ends
  // without it, before it logs after close_log.
  if (!kirari::app::play::settle_abandoned_threads(std::chrono::seconds(2))) {
    kirari::log_channel("app")->warn("probe of a file still blocked: exiting without waiting for it");
    kirari::close_log();
    std::quick_exit(code);
  }
  kirari::close_log();
  return code;
}
