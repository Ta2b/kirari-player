// Crash report. Under Windows, an unhandled exception or an abort (std::terminate, assert) leaves its code in
// kirari.log and writes a minidump kirari-<date>-<pid>.dmp, to attach to a report; elsewhere, a fatal signal
// leaves a line and the stack in kirari.log, then the system's core.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace kirari::app::play {

// The last five dumps kept in dir; to call once, early, from main. log_file: the launch's log, where the
// crash line goes (empty: kirari.log beside dir).
inline constexpr int kKeptCrashDumps = 5;
void install_crash_dumps(const std::filesystem::path& dir, const std::filesystem::path& log_file = {});

// The current step ("building engine SPAN (cuda)", "playing ep.mkv"), held in a fixed buffer: a hard crash
// writes it at the end of kirari.log, whereas the log's last lines, still in its asynchronous queue, are
// lost. Also kept beside the session mark (note_session_step, problem_report.h), so that a freeze ended by
// a kill leaves it too: one write per step, never per frame. Truncated to 200 bytes; a control character
// becomes '?', so that a file name cannot forge a log line. Usable from any thread.
void note_crash_stage(std::string_view stage);
// What note_crash_stage kept (the tests).
std::string crash_stage();

// A minidump of the current process in file, without an exception: false if it is not written, or outside
// Windows.
bool write_crash_dump(const std::filesystem::path& file);

}  // namespace kirari::app::play
