// Crash report. Under Windows, an unhandled exception or an abort (std::terminate, assert) writes a minidump
// kirari-<date>-<pid>.dmp, to attach to a report; elsewhere, a fatal signal leaves a line and the stack in
// kirari.log, then the system's core.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace kirari::app::play {

// The last five dumps kept in dir; to call once, early, from main.
inline constexpr int kKeptCrashDumps = 5;
void install_crash_dumps(const std::filesystem::path& dir);

// The current step ("building the span engine", "playing ep.mkv"), held in a fixed buffer: a hard crash
// writes it at the end of kirari.log, whereas the log's last lines, still in its asynchronous queue, are
// lost. Truncated to 200 bytes. Usable from any thread.
void note_crash_stage(std::string_view stage);
// What note_crash_stage kept (the tests).
std::string crash_stage();

// A minidump of the current process in file, without an exception: false if it is not written, or outside
// Windows.
bool write_crash_dump(const std::filesystem::path& file);

}  // namespace kirari::app::play
