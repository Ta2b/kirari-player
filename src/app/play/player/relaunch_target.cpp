// The video to reopen after a relaunch, and the exit of a stuck closing: the contract and the format of
// relaunch.txt are in relaunch_target.h.
#include "app/play/player/relaunch_target.h"

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <format>
#include <fstream>
#include <string_view>
#include <system_error>

#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>

#include "app/play/player/player.h"
#include "app/play/session/frame_stats.h"
#include "app/play/ui/visible_error.h"
#include "core/file_sync.h"
#include "core/log.h"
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

bool parse_int(std::string_view text, std::int64_t& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// The player's window in full screen, read from SDL when the relaunch is asked: the relaunch replays the
// launch's arguments, where only --fullscreen would say so.
bool window_fullscreen() {
  int count = 0;
  SDL_Window** windows = SDL_GetWindows(&count);
  bool fullscreen = false;
  for (int i = 0; windows != nullptr && i < count; ++i)
    fullscreen = fullscreen || (SDL_GetWindowFlags(windows[i]) & SDL_WINDOW_FULLSCREEN) != 0;
  SDL_free(static_cast<void*>(windows));
  return fullscreen;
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

}  // namespace

RelaunchReason loss_reason(const Refusal& lost) {
  if (lost.key == kCudaCrashKey) return RelaunchReason::CudaCrash;
  if (lost.key == kSurfaceLostKey) return RelaunchReason::SurfaceLost;
  return RelaunchReason::GpuLost;
}

std::filesystem::path relaunch_target_file(const std::filesystem::path& data) {
  return data / "relaunch.txt";
}

std::expected<void, Refusal> write_relaunch_target(const std::filesystem::path& store,
                                                   const RelaunchTarget& target) {
  const std::string file = core::to_utf8(target.file);
  if (file.find_first_of("\n\r") != std::string::npos)
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "restart: path with a line break"});
  const std::string start = target.start_us ? std::format("start_us={}\n", *target.start_us) : std::string();
  return core::write_text_atomically(
      store,
      std::format("file={}\n{}paused={}\nreason={}\nwritten_s={}\n{}", file, start, target.paused ? 1 : 0,
                  reason_name(target.reason), target.written_s, target.fullscreen ? "fullscreen=1\n" : ""));
}

std::optional<RelaunchTarget> take_relaunch_target(const std::filesystem::path& store, std::int64_t now_s) {
  std::error_code error;
  if (!std::filesystem::exists(store, error)) return std::nullopt;
  RelaunchTarget target;
  bool has_file = false;
  bool has_time = false;
  {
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
      } else if (key == "start_us" && parse_int(value, number)) {
        target.start_us = number < 0 ? 0 : number;
      } else if (key == "paused") {
        target.paused = value == "1";
      } else if (key == "reason") {
        target.reason = value == "gpu-lost"       ? RelaunchReason::GpuLost
                        : value == "settings"     ? RelaunchReason::Settings
                        : value == "cuda-crash"   ? RelaunchReason::CudaCrash
                        : value == "surface-lost" ? RelaunchReason::SurfaceLost
                                                  : RelaunchReason::EngineUpdated;
      } else if (key == "fullscreen") {
        target.fullscreen = value == "1";
      } else if (key == "written_s" && parse_int(value, number)) {
        target.written_s = number;
        has_time = true;
      }
    }
  }
  std::filesystem::remove(store, error);  // read once: a following relaunch does not replay it
  if (!has_file || !has_time || now_s - target.written_s > kRelaunchFreshS || target.written_s > now_s + 5)
    return std::nullopt;
  return target;
}

bool ask_relaunch(const PlayerPaths& paths, const std::filesystem::path& file,
                  std::optional<std::int64_t> start_us, bool paused, RelaunchReason reason) {
  if (paths.relaunch == nullptr) return false;
  if (!file.empty()) {
    std::error_code absolute_error;
    const std::filesystem::path absolute = std::filesystem::absolute(file, absolute_error);
    if (auto written = write_relaunch_target(relaunch_target_file(paths.data),
                                             RelaunchTarget{.file = absolute_error ? file : absolute,
                                                            .start_us = start_us,
                                                            .paused = paused,
                                                            .reason = reason,
                                                            .written_s = core::unix_now_s(),
                                                            .fullscreen = window_fullscreen()});
        !written)
      log_channel("app")->warn("restart: {}; the launch is replayed as is, the position is lost",
                               written.error().detail);
  }
  *paths.relaunch = true;
  if (paths.relaunch_reason != nullptr)
    *paths.relaunch_reason = reason == RelaunchReason::GpuLost       ? RelaunchedFor::GpuLost
                             : reason == RelaunchReason::Settings    ? RelaunchedFor::Settings
                             : reason == RelaunchReason::CudaCrash   ? RelaunchedFor::CudaCrash
                             : reason == RelaunchReason::SurfaceLost ? RelaunchedFor::SurfaceLost
                                                                     : RelaunchedFor::EngineUpdated;
  relaunch_asked().store(true, std::memory_order_release);
  return true;
}

std::optional<RelaunchTarget> take_relaunch(PlayOptions& options, const PlayerPaths& paths,
                                            std::int64_t now_s) {
  if (options.bench_out || options.data_dir) return std::nullopt;
  const std::filesystem::path store = relaunch_target_file(paths.data);
  if (options.relaunched == RelaunchedFor::None) {
    std::error_code error;
    if (std::filesystem::remove(store, error)) log_channel("app")->info("restart: file still removed");
    return std::nullopt;
  }
  std::optional<RelaunchTarget> target = take_relaunch_target(store, now_s);
  if (!target) return std::nullopt;
  log_channel("app")->info(
      "restart: {} at {}", core::to_utf8(target->file.filename()),
      target->start_us ? format_position(*target->start_us) : std::string("its resume point"));
  options.file = target->file;
  options.fullscreen = options.fullscreen || target->fullscreen;
  return target;
}

void set_stuck_relaunch(void (*relaunch)()) {
  stuck_relaunch().store(relaunch, std::memory_order_release);
}

void exit_chain_stuck() {
  exit_stuck(
      "closing the chain blocked for 60 s (silent GPU, or file on a disk or share "
      "that no longer answers)");
}

void exit_stuck(std::string_view why) {
  const auto log = log_channel("app");
  const bool relaunch = relaunch_asked().load(std::memory_order_acquire);
  // The cause comes from the caller: a stuck teardown can also be a file read on a silent network share, not
  // only the GPU.
  log->error("{}: the player exits without waiting for it{}", why, relaunch ? " and restarts" : "");
  log->flush();
  if (void (*const again)() = stuck_relaunch().load(std::memory_order_acquire); relaunch && again != nullptr)
    again();  // POSIX: execv replaces the process; Windows: the new player starts, this one exits
  std::_Exit(kStuckExitCode);
}

}  // namespace kirari::app::play
