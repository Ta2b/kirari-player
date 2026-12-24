// Launching a child process (curl, tar, xdg-mime, the update self-test): output read line by line,
// cancellation, timeout. A crash of the child becomes a result, never a crash of the player.
//
// vfork and execve under Linux, posix_spawn under macOS (process_posix.cpp), CreateProcessW under Windows
// (process_win.cpp). No PATH search and no shell: the inherited environment passes as is, without being read.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/ansi_path.h"
#include "core/types.h"

namespace kirari::core {

struct ProcessSpec {
  std::filesystem::path program;        // full path of the executable
  std::vector<std::string> args;        // in UTF-8, without argv[0]
  std::chrono::milliseconds timeout{};  // strictly positive
  std::filesystem::path working_dir;    // empty: the player's
};

enum class ExitKind : std::uint8_t {
  Exited,     // normal end, exit code in code
  Crashed,    // killed by a signal (POSIX) or an NTSTATUS exception (Windows), in code
  TimedOut,   // killed by us after the timeout
  Cancelled,  // killed by us on a stop request
};

struct ProcessExit {
  ExitKind kind = ExitKind::Exited;
  std::int64_t code = 0;
  std::chrono::milliseconds elapsed{};
};

using LineSink = std::function<void(std::string_view line)>;

// Launches program, passes on each non-empty line of the merged stdout and stderr, and returns the child's
// end. stdin comes from the null device. BuilderFailed refusal if the executable does not launch,
// FieldOutOfRange if the timeout is not positive.
std::expected<ProcessExit, Refusal> run_process(const ProcessSpec& spec, const LineSink& on_line,
                                                const std::stop_token& stop);

// "code 3 after 1.2 s", "crash (signal 6) after 0.1 s", "timed out after 20.0 s"… for the logs and the
// refusals.
std::string describe(const ProcessExit& exit);

// Cuts a byte stream into lines, on \n as on \r (progress bars). A line that is too long is cut into pieces
// of max_line bytes.
class LineSplitter {
 public:
  explicit LineSplitter(LineSink sink, std::size_t max_line = std::size_t{64} * 1024);
  void feed(std::string_view bytes);
  void finish();  // returns the last line without a line end

 private:
  void emit();

  LineSink sink_;
  std::size_t max_line_;
  std::string pending_;
};

// Windows command line that gives back exactly argv through CommandLineToArgvW.
std::string windows_command_line(const std::vector<std::string>& argv);

}  // namespace kirari::core
