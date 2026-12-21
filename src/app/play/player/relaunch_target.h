// The video to reopen after a relaunch of the player: a relaunch replays the launch's arguments (main.cpp),
// which do not name the current video. The player that relaunches writes the video, the instant and the pause
// here, and why; the next one reads them once, then deletes the file.
//
// A text file (relaunch.txt, in the data folder), one key per line: "file", "start_us", "paused", "reason"
// ("gpu-lost", "engine-updated", "settings", "cuda-crash", "surface-lost"), "written_s" (seconds since the
// epoch) and "fullscreen" (the window was in full screen: the relaunched one opens so).
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

// Settings: a setting applied at launch (card, engines), applied from the menu.
// CudaCrash: our CUDA kernels crashed (an error that names a kernel fault while the screen's device stayed
// healthy) or the device was lost twice with the same CUDA chain; kept with the kernel verdicts
// (chain_verdict.h, keep_cuda_loss), the relaunched chain plays under Vulkan.
// SurfaceLost: the window's surface was lost (screen unplugged, output destroyed), not the card.
enum class RelaunchReason : std::uint8_t { GpuLost, EngineUpdated, Settings, CudaCrash, SurfaceLost };

struct RelaunchTarget {
  std::filesystem::path file;
  // Absent when the video did not yet have an imposed instant (relaunch at opening): the remembered resume
  // point then applies as for an ordinary opening.
  std::optional<std::int64_t> start_us;
  bool paused = false;
  RelaunchReason reason = RelaunchReason::EngineUpdated;
  std::int64_t written_s = 0;  // when the relaunch was requested
  bool fullscreen = false;     // the window was in full screen (key F, Alt+Enter, button)
};

// Older than this, the file is from another session (a relaunch that did not succeed): ignored.
inline constexpr std::int64_t kRelaunchFreshS = 120;
// A GPU loss within the minute following a relaunch for the same reason does not relaunch: playback stops
// with its message (the home screen cannot draw on the lost device).
inline constexpr std::int64_t kRelaunchAgainS = 60;

// The reason of a relaunch after a DeviceLost, by its key: our CUDA kernels (kCudaCrashKey), the window's
// surface (kSurfaceLostKey), otherwise the card.
RelaunchReason loss_reason(const Refusal& lost);

std::filesystem::path relaunch_target_file(const std::filesystem::path& data);

std::expected<void, Refusal> write_relaunch_target(const std::filesystem::path& store,
                                                   const RelaunchTarget& target);
// Read then deleted; nothing if the file is missing, unreadable or older than kRelaunchFreshS at now_s.
std::optional<RelaunchTarget> take_relaunch_target(const std::filesystem::path& store, std::int64_t now_s);

// The requested relaunch (*paths.relaunch) with the video to reopen and the window's full screen: true if it
// is. Without file, the relaunch replays the launch's arguments as they are.
struct PlayerPaths;
bool ask_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                  std::optional<std::int64_t> start_us, bool paused, RelaunchReason reason);

// The video of the player that relaunched itself: options.file becomes it, and options.fullscreen is set if
// the window was in full screen. Nothing for a run or a benchmark.
// Only the relaunched process (--relaunched=) takes the file: a launch by the user, even within two minutes
// of a failed relaunch, opens its own video and removes the leftover file.
struct PlayOptions;
std::optional<RelaunchTarget> take_relaunch(PlayOptions& options, const PlayerPaths& paths,
                                            std::int64_t now_s);

// The GPU no longer answers during a closing (teardown of the chain or the screen) that nothing bounds. The
// guard (close_watch.h) then exits the process; a relaunch requested by ask_relaunch (GPU loss) is not lost:
// the function main set relaunches the player before exiting. Without it, the exit (75, EX_TEMPFAIL: the
// machine, not the video), and relaunch.txt would expire with nobody to read it; box, when not empty, says
// why first (a closing the user did not ask for: a window that vanishes without a word looks like a crash).
// The log is written before the exit.
void set_stuck_relaunch(void (*relaunch)());
[[noreturn]] void exit_stuck(std::string_view why, const std::string& box = {});
// The chain's teardown stuck; the cause said in the log is not only the GPU. tell: the box (the user did not
// ask to quit, and the run is not scripted).
[[noreturn]] void exit_chain_stuck(bool tell);
// What exit_stuck does; pure, for the tests.
enum class StuckExit : std::uint8_t { Relaunch, Tell, Silent };
StuckExit stuck_exit(bool relaunch_asked, bool can_relaunch, bool tell);
// A box on its own thread; returns when it is closed or after kStuckBoxWait without anyone to close it (a
// bench, an unattended session): the exit is never held up by a click.
inline constexpr std::chrono::seconds kStuckBoxWait{30};
void tell_before_exit(const std::string& text);
inline constexpr int kStuckExitCode = 75;

}  // namespace kirari::app::play
