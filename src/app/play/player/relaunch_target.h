// The video to reopen after a relaunch of the player: a relaunch replays the launch's arguments (main.cpp),
// which do not name the current video. The player that relaunches writes the video, the instant and the pause
// here, and why; the next one reads them once, then deletes the file.
//
// A text file (relaunch.txt, in the launch's settings folder), one key per line: "file" (or "home=1": the
// home screen), "start_us", "paused", "reason"
// ("gpu-lost", "engine-updated", "settings", "cuda-crash", "surface-lost"), "written_s" (seconds since the
// epoch), "fullscreen" (1 or 0: the relaunched window opens so), "gpu" (the card that was playing), then the
// tracks:
// "audio", "subtitle" (a stream index, or "none") and one "subtitle_file" per subtitles dropped on the
// window; and what holds for the session: "muted", "subtitle_delay_ms", "manual_audio" and "manual_subtitle"
// (the language, the title, "forced" and the stream index separated by tabs, or "none").
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/player/options.h"
#include "app/play/session/tracks.h"
#include "core/types.h"

namespace kirari::app::play {

struct PlaySettings;

// Settings: a setting applied at launch (card, engines), applied from the menu.
// CudaCrash: our CUDA kernels crashed (an error that names a kernel fault while the screen's device stayed
// healthy) or the device was lost twice with the same CUDA chain; kept with the kernel verdicts
// (chain_verdict.h, keep_cuda_loss), the relaunched chain plays under Vulkan.
// SurfaceLost: the window's surface was lost (screen unplugged, output destroyed), not the card.
enum class RelaunchReason : std::uint8_t { GpuLost, EngineUpdated, Settings, CudaCrash, SurfaceLost };

// The tracks of the video playing, kept across a relaunch like its instant: the audio and subtitle streams
// (pipeline.h; subtitle: nothing = choice by language, nullopt inside = none) and the subtitles dropped on
// the window, added back in the same order, hence at the same numbers. Then what the session keeps from one
// video to the next, which the home screen's relaunch carries alone.
struct RelaunchTracks {
  std::optional<int> audio;
  std::optional<std::optional<int>> subtitle;
  std::vector<std::filesystem::path> dropped_subtitles;
  int subtitle_delay_ms = 0;  // "This session only"
  ManualTracks manual;        // chosen by hand, for the next videos too
  bool muted = false;         // held by the bar (Controls): filled in when the relaunch is asked
};

// The same after the assistant rerun during playback, which may have changed the languages: the tracks are
// chosen again by them, the subtitles dropped on the window stay, and stay shown if an external file was.
RelaunchTracks tracks_after_wizard(RelaunchTracks tracks);
// The tracks of a video that reopens, or relaunches, with the settings wanted in place of running: the ones
// it plays, unless a language setting changed. They are then chosen again as above, and the tracks chosen by
// hand before it no longer count either: the last gesture wins.
RelaunchTracks tracks_for_settings(RelaunchTracks tracks, const PlaySettings& running,
                                   const PlaySettings& wanted);
// What of them goes to another video: what holds for the session, not the tracks of the one they are from.
RelaunchTracks session_tracks(const RelaunchTracks& tracks);

struct RelaunchTarget {
  std::filesystem::path file;
  // Absent when the video did not yet have an imposed instant (relaunch at opening): the remembered resume
  // point then applies as for an ordinary opening.
  std::optional<std::int64_t> start_us;
  bool paused = false;
  RelaunchReason reason = RelaunchReason::EngineUpdated;
  std::int64_t written_s = 0;  // when the relaunch was requested
  // The window was in full screen (key F, Alt+Enter, button) or not; absent: a file that does not say.
  std::optional<bool> fullscreen;
  std::string gpu;  // the card that was playing, which a relaunch after its loss waits for; empty: unknown
  RelaunchTracks tracks;
  std::vector<std::string> left;  // the options of the command line that no longer hold (PlayOptions::left)
};

// Older than this, the file is from another session (a relaunch that did not succeed): ignored.
inline constexpr std::int64_t kRelaunchFreshS = 120;
// A GPU loss within the minute following a relaunch for the same reason does not relaunch: playback stops
// with its message (the home screen cannot draw on the lost device).
inline constexpr std::int64_t kRelaunchAgainS = 60;

// The reason of a relaunch after a DeviceLost, by its key: our CUDA kernels (kCudaCrashKey), the window's
// surface (kSurfaceLostKey), otherwise the card.
RelaunchReason loss_reason(const Refusal& lost);

// The reason as the relaunched player's --relaunched= says it.
RelaunchedFor relaunched_for(RelaunchReason reason);

struct PlayerPaths;
std::filesystem::path relaunch_target_file(const std::filesystem::path& dir);
// This launch's: in the settings folder it was given (--data-dir, which the relaunch replays), otherwise in
// the player's data folder.
std::filesystem::path relaunch_target_file(const PlayerPaths& paths);

// A relaunch after a loss: the card (GpuLost), our kernels or the device lost twice with the same CUDA chain,
// a TDR too (CudaCrash), or the window's surface (SurfaceLost). Such a relaunch waits for the card to come
// back before it opens the screen, and a second loss within kRelaunchAgainS does not relaunch again.
bool relaunched_after_loss(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened);

std::expected<void, Refusal> write_relaunch_target(const std::filesystem::path& store,
                                                   const RelaunchTarget& target);
// Read then deleted; nothing if the file is missing, unreadable or older than kRelaunchFreshS at now_s.
std::optional<RelaunchTarget> take_relaunch_target(const std::filesystem::path& store, std::int64_t now_s);

// The same target dated now_s: the relaunch comes only after the work of the closing, where an update is
// installed for longer than kRelaunchFreshS on a slow disk. Nothing without a target.
void redate_relaunch_target(const std::filesystem::path& store, std::int64_t now_s);

// The video among files (take_left_files) that the user opened last, while the player was leaving to start
// again: the relaunched player opens it in place of the target's, at its own resume point, as the open player
// would have. What holds for the session stays. Nothing without a video.
void reopen_left_video(const std::filesystem::path& store, std::span<const std::string> files,
                       std::int64_t now_s);
// The player leaves for good, its instance let go: a video that another launch handed over once the loop had
// read its last event was answered "ok", and that launch has ended. One received before the user closed the
// window, while a video was loading, does not count. True: the target names it, and the player starts again
// on it.
bool start_again_on_left_video(const std::filesystem::path& store, std::int64_t now_s);

// The card the screen opened on, for the relaunches asked from here on.
void set_relaunch_card(std::string name);
// The options that no longer hold (options_left), told at each writing of play.toml, which keeps the setting
// in their place: for the next video, and for the relaunches asked from here on.
void set_options_left(std::vector<std::string> left);
std::vector<std::string> options_left_so_far();
// After a loss, is the card that answered (open) the one to wait for? The one asked for in the settings, or,
// without a choice there, the one that was lost: with a second card in the machine, the driver being reset
// leaves the other one alone to answer. Both empty: any card.
bool card_back(std::string_view asked, std::string_view lost, std::string_view open);

// The requested relaunch (*paths.relaunch) with the video to reopen and the window's full screen: true if it
// is. Without file, the relaunch opens the home screen ("home=1"), not the launch's file. The files of other
// launches are kept for the relaunched player from here on (keep_files_for_relaunch).
bool ask_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                  std::optional<std::int64_t> start_us, bool paused, RelaunchReason reason,
                  const RelaunchTracks& tracks = {});
// The end of a closing that nothing bounds and that the user did not ask for: a relaunch on the video wanted
// in place of the one that closes, otherwise on the one received meanwhile (another launch, a drop), which
// was acknowledged and that no loop will read. A relaunch already asked for takes the latter itself. False:
// nothing to relaunch on. session: session_tracks of the video that closes.
bool ask_stuck_relaunch(const PlayerPaths& paths, const std::optional<RelaunchTarget>& wanted,
                        const RelaunchTracks& session);
// The user closed the window before the relaunch asked for: the player stops as from any other closing.
void withdraw_relaunch(const PlayerPaths& paths);

// The relaunch of a guard that sees the window's thread frozen in the driver (present_watch.h): a TDR or a
// wake-up holds a swapchain call for seconds, and the thread that would see the loss is the frozen one. The
// player names the video it plays (set_stall_relaunch, not in a scripted run) and from when on, in seconds
// since the epoch, a loss may relaunch (from_s: not a second one within kRelaunchAgainS); the guard then asks
// a relaunch on it, at the last instant followed (its resume point before the first frame), and exit_stuck
// relaunches. follow_stall_position: that instant, stored at every round without a lock; the smallest value
// (no frame yet) keeps the previous one.
// update_stall_relaunch: the tracks and the pause that changed since, nothing when no video is set.
// clear_stall_relaunch: the video is over. ask_stall_relaunch: false when nothing is set, or before from_s.
void set_stall_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                        const RelaunchTracks& tracks, bool paused, std::int64_t from_s = 0);
void follow_stall_position(std::int64_t position_us);
void update_stall_relaunch(const RelaunchTracks& tracks, bool paused);
void clear_stall_relaunch();
bool ask_stall_relaunch();

// What update_stall_relaunch is told of, as the loop that presents compares it at every round: no path nor
// string, so that only a change copies some.
struct PlayingMarks {
  std::optional<int> audio;
  std::optional<int> subtitle;  // nothing: off
  std::size_t dropped_subtitles = 0;
  int subtitle_delay_ms = 0;
  bool muted = false;
  bool paused = false;
  bool operator==(const PlayingMarks&) const = default;
};
// kept becomes now; true if that changed something, and the first time.
bool take_marks(std::optional<PlayingMarks>& kept, const PlayingMarks& now);

// The video of the player that relaunched itself: options.file becomes it, options.start_us no longer counts,
// the window's full screen replaces the --fullscreen of the launch, which the relaunch replays, and the
// options left (RelaunchTarget::left) no longer count either. Nothing for a benchmark, which plays its own
// video.
// Only the relaunched process (--relaunched=) takes the file: a launch by the user, even within two minutes
// of a failed relaunch, opens its own video and removes the leftover file.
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
