// The relaunch's arguments and program: the contract is in relaunch_args.h.
#include "app/play/player/relaunch_args.h"

#include <cstdlib>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/close_range.h>
#include <sys/syscall.h>
#endif
#endif

#include "core/utf8_path.h"

namespace kirari::app::play {

std::vector<std::string> relaunch_arguments(std::span<const std::string_view> launched,
                                            RelaunchedFor reason) {
  std::vector<std::string> arguments;
  // --first-run is not replayed: a module installed by the wizard relaunches the player on the video, not on
  // the wizard's first step. After "--", only files: kept as they are, and --relaunched= goes before them,
  // where it is still read as an option.
  const std::string relaunched = "--relaunched=" + std::string(relaunched_name(reason));
  const auto say_why = [&] {
    if (reason != RelaunchedFor::None) arguments.push_back(relaunched);
  };
  bool files_only = false;
  for (const std::string_view argument : launched) {
    if (!files_only && argument == "--") {
      say_why();
      files_only = true;
    }
    const bool dropped = !files_only && (argument.starts_with("--relaunched=") || argument == "--first-run");
    if (!dropped) arguments.emplace_back(argument);
  }
  if (!files_only) say_why();
  return arguments;
}

std::string windows_quoted(const std::string& argument) {
  if (!argument.empty() && argument.find_first_of(" \t\"") == std::string::npos) return argument;
  std::string out = "\"";
  std::size_t backslashes = 0;
  for (const char c : argument) {
    if (c == '\\') {
      ++backslashes;
      out += c;
      continue;
    }
    if (c == '"') out.append(backslashes + 1, '\\');
    out += c;
    backslashes = 0;
  }
  out.append(backslashes, '\\');  // before the closing quote
  out += '"';
  return out;
}

std::filesystem::path relaunch_program(const std::filesystem::path& executable, std::string_view appimage) {
  if (appimage.empty()) return executable;
  return std::filesystem::path(std::string(appimage));
}

std::string appimage_of(std::string_view variable, const std::filesystem::path& executable) {
  if (variable.empty()) return {};
  // The runtime mounts the image under $TMPDIR/.mount_<name><random> (or unpacks it into
  // appimage_extracted_<hash> for --appimage-extract-and-run): the executable must be inside.
  for (std::filesystem::path folder = executable.parent_path(); folder.has_relative_path();
       folder = folder.parent_path()) {
    const std::string name = core::to_utf8(folder.filename());
    if (name.starts_with(".mount_") || name.starts_with("appimage_extracted_")) return std::string(variable);
  }
  return {};
}

std::string appimage_launcher() {
#if defined(__linux__)
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* image = std::getenv("APPIMAGE");  // env: launcher
  if (image == nullptr) return {};
  // A variable inherited from another AppImage (a player opened by Obsidian's xdg-open, a terminal inside an
  // AppImage) names that application's file: kept only when this executable runs from a mounted image.
  std::error_code error;
  const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
  if (error || !std::filesystem::is_regular_file(std::filesystem::path(image), error)) return {};
  return appimage_of(image, self);
#else
  return {};
#endif
}

void close_on_exec_all() {
#ifndef _WIN32
#if defined(__linux__) && defined(SYS_close_range) && defined(CLOSE_RANGE_CLOEXEC)
  // Linux 5.11 and later: a single call, without a bound on the number of descriptors.
  if (::syscall(SYS_close_range, 3U, ~0U, CLOSE_RANGE_CLOEXEC) == 0) return;
#endif
  const long open_max = ::sysconf(_SC_OPEN_MAX);
  const long last = open_max > 0 && open_max < 65536 ? open_max : 65536;
  for (int fd = 3; fd < last; ++fd) {
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  }
#endif
}

}  // namespace kirari::app::play
