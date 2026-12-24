// The video to reopen after a relaunch, and the exit of a stuck closing: the contract and the format of
// relaunch.txt are in relaunch_target.h.
#include "app/play/player/relaunch_target.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

#include <SDL3/SDL_messagebox.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>

#include "app/play/i18n/i18n.h"
#include "app/play/player/player.h"
#include "app/play/player/single_instance.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/session/frame_stats.h"
#include "app/play/session/tsv_store.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_options.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/visible_error.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

// Read by the guard of a stuck closing, on its own thread (exit_stuck).
std::atomic<bool>& relaunch_asked() {
  static std::atomic<bool> asked{false};
  return asked;
}
std::atomic<void (*)()>& stuck_relaunch() {
  static std::atomic<void (*)()> relaunch{nullptr};
  return relaunch;
}

struct RelaunchCard {
  std::mutex mutex;  // asked from the guard of a frozen presentation too
  std::string name;
};
RelaunchCard& relaunch_card() {
  static RelaunchCard card;
  return card;
}
std::string relaunch_card_name() {
  RelaunchCard& card = relaunch_card();
  const std::scoped_lock lock(card.mutex);
  return card.name;
}

struct LeftOptions {
  std::mutex mutex;  // read from the guard of a frozen presentation too
  std::vector<std::string> names;
};
LeftOptions& left_options() {
  static LeftOptions left;
  return left;
}

// A stream index read back: beyond it, the line is someone else's.
constexpr std::int64_t kMaxStream = 1 << 16;

bool parse_int(std::string_view text, std::int64_t& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// The player's window in full screen, read from SDL when the relaunch is asked: the relaunch replays the
// launch's arguments, where only --fullscreen would say so. Nothing without a window.
std::optional<bool> window_fullscreen() {
  int count = 0;
  SDL_Window** windows = SDL_GetWindows(&count);
  if (windows == nullptr || count <= 0) {
    SDL_free(static_cast<void*>(windows));
    return std::nullopt;
  }
  bool fullscreen = false;
  for (int i = 0; i < count; ++i)
    fullscreen = fullscreen || (SDL_GetWindowFlags(windows[i]) & SDL_WINDOW_FULLSCREEN) != 0;
  SDL_free(static_cast<void*>(windows));
  return fullscreen;
}

// A track chosen by hand, on one line; its title without the tab nor the line breaks that would cut it.
std::string track_text(const TrackLike& track) {
  return std::format("{}\t{}\t{}\t{}", tsv::one_line(track.language), tsv::one_line(track.title),
                     track.forced ? "forced" : "", track.index);
}

// Nothing without a language: it is what the next episode's tracks are recognised by.
std::optional<TrackLike> track_of(std::string_view text) {
  const std::vector<std::string_view> fields = tsv::fields(text);
  if (fields.size() < 2 || fields[0].empty()) return std::nullopt;
  TrackLike track{.language = std::string(fields[0]), .title = std::string(fields[1])};
  track.forced = fields.size() > 2 && fields[2] == "forced";
  std::int64_t index = 0;
  if (fields.size() > 3 && parse_int(fields[3], index) && index >= 0 && index <= kMaxStream)
    track.index = static_cast<int>(index);
  return track;
}

// The session's lines (mute, ManualTracks, the subtitle delay); empty for what was not chosen.
std::string session_lines(const RelaunchTracks& tracks) {
  std::string lines = tracks.muted ? "muted=1\n" : "";
  if (tracks.subtitle_delay_ms != 0) lines += std::format("subtitle_delay_ms={}\n", tracks.subtitle_delay_ms);
  if (tracks.manual.audio) lines += std::format("manual_audio={}\n", track_text(*tracks.manual.audio));
  if (tracks.manual.subtitles)
    lines += std::format("manual_subtitle={}\n",
                         *tracks.manual.subtitles ? track_text(**tracks.manual.subtitles) : "none");
  return lines;
}

bool read_session_key(std::string_view key, std::string_view value, RelaunchTracks& tracks) {
  std::int64_t number = 0;
  if (key == "subtitle_delay_ms") {
    if (parse_int(value, number))
      tracks.subtitle_delay_ms = static_cast<int>(
          std::clamp<std::int64_t>(number, limits::kSubtitleDelayMs.lo, limits::kSubtitleDelayMs.hi));
  } else if (key == "muted") {
    tracks.muted = value == "1";
  } else if (key == "manual_audio") {
    tracks.manual.audio = track_of(value);
  } else if (key == "manual_subtitle") {
    if (value == "none") tracks.manual.subtitles = std::optional<TrackLike>();
    if (auto track = track_of(value)) tracks.manual.subtitles = std::move(track);
  } else {
    return false;
  }
  return true;
}

// A line of the tracks (RelaunchTracks) read into tracks; false when key is not one of theirs.
bool read_track_key(std::string_view key, std::string_view value, RelaunchTracks& tracks) {
  std::int64_t number = 0;
  const bool stream = parse_int(value, number) && number >= 0 && number <= kMaxStream;
  if (key == "audio") {
    if (stream) tracks.audio = static_cast<int>(number);
  } else if (key == "subtitle") {
    if (value == "none") tracks.subtitle = std::optional<int>();
    if (stream) tracks.subtitle = static_cast<int>(number);
  } else if (key == "subtitle_file") {
    if (!value.empty()) tracks.dropped_subtitles.push_back(core::path_from_utf8(value));
  } else {
    return read_session_key(key, value, tracks);
  }
  return true;
}

std::string_view reason_name(RelaunchReason reason) {
  switch (reason) {
    case RelaunchReason::GpuLost:
      return "gpu-lost";
    case RelaunchReason::Settings:
      return "settings";
    case RelaunchReason::CudaCrash:
      return "cuda-crash";
    case RelaunchReason::SurfaceLost:
      return "surface-lost";
    case RelaunchReason::EngineUpdated:
      break;
  }
  return "engine-updated";
}

RelaunchReason reason_of(std::string_view name) {
  return name == "gpu-lost"       ? RelaunchReason::GpuLost
         : name == "settings"     ? RelaunchReason::Settings
         : name == "cuda-crash"   ? RelaunchReason::CudaCrash
         : name == "surface-lost" ? RelaunchReason::SurfaceLost
                                  : RelaunchReason::EngineUpdated;
}

}  // namespace

RelaunchTracks tracks_after_wizard(RelaunchTracks tracks) {
  tracks.audio.reset();
  const bool external = tracks.subtitle && tracks.subtitle->value_or(0) >= kExternalSubtitleBase;
  if (!external || tracks.dropped_subtitles.empty()) tracks.subtitle.reset();
  return tracks;
}

RelaunchTracks tracks_for_settings(RelaunchTracks tracks, const PlaySettings& running,
                                   const PlaySettings& wanted) {
  if (!languages_changed(running, wanted)) return tracks;
  tracks.manual = {};
  return tracks_after_wizard(std::move(tracks));
}

RelaunchTracks session_tracks(const RelaunchTracks& tracks) {
  return {.subtitle_delay_ms = tracks.subtitle_delay_ms, .manual = tracks.manual, .muted = tracks.muted};
}

RelaunchReason loss_reason(const Refusal& lost) {
  if (lost.key == kCudaCrashKey) return RelaunchReason::CudaCrash;
  if (lost.key == kSurfaceLostKey) return RelaunchReason::SurfaceLost;
  return RelaunchReason::GpuLost;
}

RelaunchedFor relaunched_for(RelaunchReason reason) {
  switch (reason) {
    case RelaunchReason::GpuLost:
      return RelaunchedFor::GpuLost;
    case RelaunchReason::Settings:
      return RelaunchedFor::Settings;
    case RelaunchReason::CudaCrash:
      return RelaunchedFor::CudaCrash;
    case RelaunchReason::SurfaceLost:
      return RelaunchedFor::SurfaceLost;
    case RelaunchReason::EngineUpdated:
      break;
  }
  return RelaunchedFor::EngineUpdated;
}

std::filesystem::path relaunch_target_file(const std::filesystem::path& dir) {
  return dir / "relaunch.txt";
}

std::filesystem::path relaunch_target_file(const PlayerPaths& paths) {
  return relaunch_target_file(paths.settings.empty() ? paths.data : paths.settings);
}

bool relaunched_after_loss(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened) {
  const auto lost = [](RelaunchReason reason) {
    return reason == RelaunchReason::GpuLost || reason == RelaunchReason::CudaCrash ||
           reason == RelaunchReason::SurfaceLost;
  };
  return options.relaunched == RelaunchedFor::GpuLost || options.relaunched == RelaunchedFor::CudaCrash ||
         options.relaunched == RelaunchedFor::SurfaceLost || (reopened && lost(reopened->reason));
}

std::expected<void, Refusal> write_relaunch_target(const std::filesystem::path& store,
                                                   const RelaunchTarget& target) {
  const std::string file = core::to_utf8(target.file);
  if (file.find_first_of("\n\r") != std::string::npos)
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "restart: path with a line break"});
  const std::string what = file.empty() ? std::string("home=1\n") : std::format("file={}\n", file);
  const std::string start = target.start_us ? std::format("start_us={}\n", *target.start_us) : std::string();
  std::string tracks;
  if (target.tracks.audio) tracks += std::format("audio={}\n", *target.tracks.audio);
  if (target.tracks.subtitle)
    tracks +=
        *target.tracks.subtitle ? std::format("subtitle={}\n", **target.tracks.subtitle) : "subtitle=none\n";
  for (const std::filesystem::path& dropped : target.tracks.dropped_subtitles) {
    const std::string name = core::to_utf8(dropped);
    if (!name.empty() && name.find_first_of("\n\r") == std::string::npos)
      tracks += std::format("subtitle_file={}\n", name);
  }
  tracks += session_lines(target.tracks);
  std::string window =
      target.fullscreen ? std::format("fullscreen={}\n", *target.fullscreen ? 1 : 0) : std::string();
  if (!target.gpu.empty()) window += std::format("gpu={}\n", tsv::one_line(target.gpu));
  for (const std::string& option : target.left) window += std::format("left={}\n", option);
  return core::write_text_atomically(
      store, std::format("{}{}paused={}\nreason={}\nwritten_s={}\n{}{}", what, start, target.paused ? 1 : 0,
                         reason_name(target.reason), target.written_s, window, tracks));
}

namespace {

// The target written, whatever its age; nothing without a file, or for one that names no video or no date.
std::optional<RelaunchTarget> read_relaunch_target(const std::filesystem::path& store) {
  RelaunchTarget target;
  bool has_file = false;
  bool has_time = false;
  std::ifstream in(store, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    // A file with Windows line endings (written in text mode, or by hand): the \r is not part of the value.
    if (line.ends_with('\r')) line.pop_back();
    const std::size_t equal = line.find('=');
    if (equal == std::string::npos) continue;
    const std::string_view key = std::string_view(line).substr(0, equal);
    const std::string_view value = std::string_view(line).substr(equal + 1);
    std::int64_t number = 0;
    if (key == "file" && !value.empty()) {
      target.file = core::path_from_utf8(value);
      has_file = true;
    } else if (key == "home" && value == "1") {
      has_file = true;  // the home screen: no file
    } else if (key == "start_us" && parse_int(value, number)) {
      target.start_us = number < 0 ? 0 : number;
    } else if (key == "paused") {
      target.paused = value == "1";
    } else if (key == "reason") {
      target.reason = reason_of(value);
    } else if (key == "fullscreen") {
      target.fullscreen = value == "1";
    } else if (key == "gpu") {
      target.gpu = value;
    } else if (key == "left") {
      target.left.emplace_back(value);
    } else if (read_track_key(key, value, target.tracks)) {
    } else if (key == "written_s" && parse_int(value, number)) {
      target.written_s = number;
      has_time = true;
    }
  }
  if (!has_file || !has_time) return std::nullopt;
  return target;
}

}  // namespace

std::optional<RelaunchTarget> take_relaunch_target(const std::filesystem::path& store, std::int64_t now_s) {
  std::error_code error;
  if (!std::filesystem::exists(store, error)) return std::nullopt;
  std::optional<RelaunchTarget> target = read_relaunch_target(store);
  std::filesystem::remove(store, error);  // read once: a following relaunch does not replay it
  if (target && (now_s - target->written_s > kRelaunchFreshS || target->written_s > now_s + 5))
    return std::nullopt;
  return target;
}

void redate_relaunch_target(const std::filesystem::path& store, std::int64_t now_s) {
  std::string lines;
  {
    std::ifstream in(store, std::ios::binary);  // closed before the file is replaced, for Windows
    for (std::string line; std::getline(in, line);)
      if (!line.starts_with("written_s=")) lines += line + '\n';
  }
  if (lines.empty()) return;
  if (auto written = core::write_text_atomically(store, std::format("{}written_s={}\n", lines, now_s));
      !written)
    log_channel("app")->warn("restart: {}; its date stays", written.error().detail);
}

namespace {

// The video opened last among the files left; empty without one.
std::filesystem::path last_video(std::span<const std::string> files) {
  std::filesystem::path video;
  for (const std::string& file : files)
    if (std::filesystem::path path = core::path_from_utf8(file); drop_kind(path) == DropKind::Video)
      video = std::move(path);
  return video;
}

bool write_left_video(const std::filesystem::path& store, const RelaunchTarget& target) {
  if (auto written = write_relaunch_target(store, target); !written) {
    log_channel("app")->warn("restart: {}; the video received is lost", written.error().detail);
    return false;
  }
  log_channel("app")->info("restart: on {}, received while leaving", core::to_utf8(target.file.filename()));
  return true;
}

}  // namespace

void reopen_left_video(const std::filesystem::path& store, std::span<const std::string> files,
                       std::int64_t now_s) {
  const std::filesystem::path video = last_video(files);
  if (video.empty()) return;
  RelaunchTarget target = read_relaunch_target(store).value_or(RelaunchTarget{});
  target.file = video;
  target.start_us.reset();
  target.paused = false;
  target.written_s = now_s;
  target.tracks = session_tracks(target.tracks);
  static_cast<void>(write_left_video(store, target));
}

bool start_again_on_left_video(const std::filesystem::path& store, std::int64_t now_s) {
  const std::filesystem::path video = last_video(take_left_files(/*after_closing=*/true));
  return !video.empty() && write_left_video(store, {.file = video,
                                                    .reason = RelaunchReason::Settings,
                                                    .written_s = now_s,
                                                    .left = options_left_so_far()});
}

void set_relaunch_card(std::string name) {
  RelaunchCard& card = relaunch_card();
  const std::scoped_lock lock(card.mutex);
  card.name = std::move(name);
}

void set_options_left(std::vector<std::string> left) {
  LeftOptions& kept = left_options();
  const std::scoped_lock lock(kept.mutex);
  kept.names = std::move(left);
}

std::vector<std::string> options_left_so_far() {
  LeftOptions& kept = left_options();
  const std::scoped_lock lock(kept.mutex);
  return kept.names;
}

bool card_back(std::string_view asked, std::string_view lost, std::string_view open) {
  if (!asked.empty()) return open == asked;
  return lost.empty() || open == lost;
}

bool ask_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                  std::optional<std::int64_t> start_us, bool paused, RelaunchReason reason,
                  const RelaunchTracks& tracks) {
  if (paths.relaunch == nullptr) return false;
  {
    // Without a file, the home screen: written too, otherwise the relaunch would replay the launch's file.
    std::error_code absolute_error;
    const std::filesystem::path absolute =
        file.empty() ? file : std::filesystem::absolute(file, absolute_error);
    if (auto written = write_relaunch_target(relaunch_target_file(paths),
                                             RelaunchTarget{.file = absolute_error ? file : absolute,
                                                            .start_us = start_us,
                                                            .paused = paused,
                                                            .reason = reason,
                                                            .written_s = core::unix_now_s(),
                                                            .fullscreen = window_fullscreen(),
                                                            .gpu = relaunch_card_name(),
                                                            .tracks = tracks,
                                                            .left = options_left_so_far()});
        !written)
      log_channel("app")->warn("restart: {}; the launch is replayed as is, the position is lost",
                               written.error().detail);
  }
  *paths.relaunch = true;
  if (paths.relaunch_reason != nullptr) *paths.relaunch_reason = relaunched_for(reason);
  relaunch_asked().store(true, std::memory_order_release);
  keep_files_for_relaunch();
  return true;
}

bool ask_stuck_relaunch(const PlayerPaths& paths, const std::optional<RelaunchTarget>& wanted,
                        const RelaunchTracks& session) {
  if (wanted)
    return ask_relaunch(paths, wanted->file, wanted->start_us, wanted->paused, wanted->reason,
                        wanted->tracks);
  if (relaunch_asked().load(std::memory_order_acquire)) return true;
  const std::filesystem::path video = last_video(take_left_files());
  // Settings: the reason that says nothing on screen.
  return !video.empty() && ask_relaunch(paths, video, std::nullopt, false, RelaunchReason::Settings, session);
}

void withdraw_relaunch(const PlayerPaths& paths) {
  if (paths.relaunch == nullptr) return;
  *paths.relaunch = false;
  relaunch_asked().store(false, std::memory_order_release);
  static_cast<void>(take_left_files());
}

namespace {

constexpr std::int64_t kNoPosition = std::numeric_limits<std::int64_t>::min();

struct StallRelaunch {
  std::mutex mutex;
  const PlayerPaths* paths = nullptr;  // under mutex; null: nothing to relaunch
  std::filesystem::path file;
  RelaunchTracks tracks;
  bool paused = false;
  std::int64_t from_s = 0;
  std::atomic<std::int64_t> position_us{kNoPosition};  // stored at every round, without the lock
};
StallRelaunch& stall_relaunch() {
  static StallRelaunch relaunch;
  return relaunch;
}

}  // namespace

void set_stall_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                        const RelaunchTracks& tracks, bool paused, std::int64_t from_s) {
  StallRelaunch& stall = stall_relaunch();
  const std::scoped_lock lock(stall.mutex);
  stall.paths = &paths;
  stall.file = file;
  stall.tracks = tracks;
  stall.paused = paused;
  stall.from_s = from_s;
  stall.position_us.store(kNoPosition, std::memory_order_relaxed);
}

void follow_stall_position(std::int64_t position_us) {
  if (position_us != kNoPosition)
    stall_relaunch().position_us.store(std::max<std::int64_t>(position_us, 0), std::memory_order_relaxed);
}

void update_stall_relaunch(const RelaunchTracks& tracks, bool paused) {
  StallRelaunch& stall = stall_relaunch();
  const std::scoped_lock lock(stall.mutex);
  if (stall.paths == nullptr) return;
  stall.tracks = tracks;
  stall.paused = paused;
}

void clear_stall_relaunch() {
  StallRelaunch& stall = stall_relaunch();
  const std::scoped_lock lock(stall.mutex);
  stall.paths = nullptr;
  stall.file.clear();
  stall.tracks = {};
  stall.paused = false;
  stall.position_us.store(kNoPosition, std::memory_order_relaxed);
}

bool ask_stall_relaunch() {
  StallRelaunch& stall = stall_relaunch();
  const std::scoped_lock lock(stall.mutex);
  if (stall.paths == nullptr || core::unix_now_s() < stall.from_s) return false;
  const std::int64_t position = stall.position_us.load(std::memory_order_relaxed);
  return ask_relaunch(*stall.paths, stall.file,
                      position != kNoPosition ? std::optional(position) : std::nullopt, stall.paused,
                      RelaunchReason::GpuLost, stall.tracks);
}

bool take_marks(std::optional<PlayingMarks>& kept, const PlayingMarks& now) {
  return std::exchange(kept, now) != now;
}

std::optional<RelaunchTarget> take_relaunch(PlayOptions& options, const PlayerPaths& paths,
                                            std::int64_t now_s) {
  if (options.bench_out) return std::nullopt;
  const std::filesystem::path store = relaunch_target_file(paths);
  if (options.relaunched == RelaunchedFor::None) {
    std::error_code error;
    if (std::filesystem::remove(store, error)) log_channel("app")->info("restart: file still removed");
    return std::nullopt;
  }
  std::optional<RelaunchTarget> target = take_relaunch_target(store, now_s);
  if (!target) return std::nullopt;
  if (target->file.empty()) {
    log_channel("app")->info("restart: on the home screen");
  } else {
    log_channel("app")->info(
        "restart: {} at {}", core::to_utf8(target->file.filename()),
        target->start_us ? format_position(*target->start_us) : std::string("its resume point"));
  }
  options.file = target->file;
  options.start_us = 0;  // --start, replayed with the launch's arguments, placed the video of that launch
  options.fullscreen = target->fullscreen.value_or(options.fullscreen);
  options = without_options(std::move(options), target->left);
  set_options_left(options.left);
  return target;
}

void set_stuck_relaunch(void (*relaunch)()) {
  stuck_relaunch().store(relaunch, std::memory_order_release);
}

void exit_chain_stuck(bool tell) {
  exit_stuck(
      "closing the chain blocked for 60 s (silent GPU, file on a disk or share that no longer answers, or "
      "subtitles too heavy to draw)",
      tell ? i18n::tr(
                 "Closing the video blocked for a minute (graphics driver, a file on a disk or share that "
                 "no longer answers, or subtitles too heavy to draw). Kirari will close: start it again.")
           : std::string());
}

StuckExit stuck_exit(bool relaunch_asked, bool can_relaunch, bool tell) {
  if (relaunch_asked && can_relaunch) return StuckExit::Relaunch;
  return tell ? StuckExit::Tell : StuckExit::Silent;
}

void tell_before_exit(const std::string& text) {
  auto closed = std::make_shared<std::atomic<bool>>(false);
  auto box =
      start_thread("stuck exit box", ThreadReport([](const Refusal&) {}),
                   [closed, text](const std::stop_token&, const ThreadReport&) {
                     SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Kirari Player", text.c_str(), nullptr);
                     closed->store(true, std::memory_order_release);
                   });
  if (!box) return;
  // Detached: the exit that follows takes it away, closed or not.
  box->detach();
  const auto until = std::chrono::steady_clock::now() + kStuckBoxWait;
  while (!closed->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

void exit_stuck(std::string_view why, const std::string& box) {
  const auto log = log_channel("app");
  void (*const again)() = stuck_relaunch().load(std::memory_order_acquire);
  const StuckExit action =
      stuck_exit(relaunch_asked().load(std::memory_order_acquire), again != nullptr, !box.empty());
  // The cause comes from the caller: a stuck teardown can also be a file read on a silent network share, not
  // only the GPU.
  log->error("{}: the player exits without waiting for it{}", why,
             action == StuckExit::Relaunch ? " and restarts" : "");
  // std::_Exit skips close_log: without this wait, the asynchronous queue would lose the line that explains
  // the exit (the relaunch closes the log itself).
  constexpr std::chrono::seconds kFlushLimit{2};
  if (!flush_log(kFlushLimit)) std::fputs("kirari: the log could not be written before exiting\n", stderr);
  if (action == StuckExit::Relaunch)
    again();  // POSIX: execv replaces the process; Windows: the new player starts, this one exits
  if (action == StuckExit::Tell) tell_before_exit(box);
#ifdef _WIN32
  // std::_Exit goes through ExitProcess, which sends DLL_PROCESS_DETACH to the driver's DLLs too: one of them
  // can wait there for a lock the frozen thread holds, and the old process would keep the video memory and
  // the instance pipe. TerminateProcess detaches nothing.
  TerminateProcess(GetCurrentProcess(), kStuckExitCode);
#endif
  std::_Exit(kStuckExitCode);
}

}  // namespace kirari::app::play
