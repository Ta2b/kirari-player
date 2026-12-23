// Crash report: the contract is in crash_dump.h. The handlers allocate nothing and only call what a crash
// handler can call; everything they read is fixed at installation.
#include "app/play/player/crash_dump.h"

#include <algorithm>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/play/player/problem_report.h"
#include "core/log.h"
#include "core/thread_role.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#include <windows.h>
// dbghelp.h after windows.h, which necessarily comes before it.
#include <array>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <dbghelp.h>
#else
#include <array>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#if __has_include(<execinfo.h>)
#include <cstdint>
#include <dlfcn.h>
#include <execinfo.h>
#define KIRARI_HAS_BACKTRACE 1
#endif
#endif

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// --- Current step ---

// The current step, read by the crash handler without a lock or allocation: a final zero byte is always
// there, a concurrent write can only mix two steps, never overflow.
std::array<char, 201> g_stage{};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::mutex g_stage_writers;       // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

std::size_t stage_length() {
  std::size_t length = 0;
  while (length + 1 < g_stage.size() && g_stage[length] != '\0') ++length;
  return length;
}

#ifdef _WIN32
// --- Windows: minidump ---

// The oldest dumps beyond keep - 1: room for the next one.
void prune(const fs::path& dir, int keep) {
  std::error_code error;
  std::vector<std::pair<fs::file_time_type, fs::path>> dumps;
  for (fs::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    if (it->path().extension() == ".dmp") dumps.emplace_back(it->last_write_time(error), it->path());
  }
  if (std::ssize(dumps) < keep) return;
  std::ranges::sort(dumps);
  for (std::size_t i = 0; i + static_cast<std::size_t>(keep) <= dumps.size(); ++i)
    fs::remove(dumps[i].second, error);
}

// The folder (empty: no minidump) and the log, fixed at installation: the handler allocates nothing.
std::array<wchar_t, 1024> g_dir{};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::array<wchar_t, 1100> g_log{};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

// Text appended to kirari.log: the session stops, the log must say so. The file is opened here, without
// waiting for the log's queue, which no longer empties.
void append_to_log(std::string_view text) {
  if (g_log[0] == L'\0') return;
  const HANDLE out = CreateFileW(g_log.data(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (out == INVALID_HANDLE_VALUE) return;
  DWORD written = 0;
  WriteFile(out, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
  CloseHandle(out);
}

void note_crash(unsigned long code) {
  std::array<char, 300> text{};
  const auto stage = static_cast<int>(stage_length());
  const int length =
      stage > 0
          ? std::snprintf(text.data(), text.size(),
                          "[critical] crash: code 0x%08lX\n[critical] last step: %.*s\n",  // i18n-ok: log
                          code, stage, g_stage.data())
          : std::snprintf(text.data(), text.size(), "[critical] crash: code 0x%08lX\n", code);
  if (length > 0) append_to_log({text.data(), std::min(static_cast<std::size_t>(length), text.size() - 1)});
}

bool dump(const wchar_t* file, EXCEPTION_POINTERS* info, DWORD thread) {
  const HANDLE out =
      CreateFileW(file, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (out == INVALID_HANDLE_VALUE) return false;
  MINIDUMP_EXCEPTION_INFORMATION exception{};
  exception.ThreadId = thread;
  exception.ExceptionPointers = info;
  exception.ClientPointers = FALSE;
  // Without MiniDumpWithIndirectlyReferencedMemory: this option takes along the memory the stacks point to
  // (full paths, subtitle text, user name), and the dump is attached to a public issue.
  // MiniDumpFilterModulePaths removes the user name from module paths.
  const auto type = static_cast<MINIDUMP_TYPE>(MiniDumpNormal | MiniDumpWithThreadInfo |
                                               MiniDumpWithUnloadedModules | MiniDumpFilterModulePaths);
  const BOOL written = MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), out, type,
                                         info != nullptr ? &exception : nullptr, nullptr, nullptr);
  CloseHandle(out);
  if (written == FALSE) DeleteFileW(file);  // empty: the report would name it
  return written != FALSE;
}

// The minidump in g_dir; name receives its file name.
bool dump_to_dir(EXCEPTION_POINTERS* info, DWORD thread, std::array<char, 64>& name) {
  if (g_dir[0] == L'\0') return false;
  SYSTEMTIME now{};
  GetLocalTime(&now);
  std::array<wchar_t, 1100> file{};
  const int length = std::swprintf(
      file.data(), file.size(), L"%ls\\kirari-%04u%02u%02u-%02u%02u%02u-%lu.dmp", g_dir.data(),
      static_cast<unsigned>(now.wYear), static_cast<unsigned>(now.wMonth), static_cast<unsigned>(now.wDay),
      static_cast<unsigned>(now.wHour), static_cast<unsigned>(now.wMinute),
      static_cast<unsigned>(now.wSecond), static_cast<unsigned long>(GetCurrentProcessId()));
  if (length <= 0 || !dump(file.data(), info, thread)) return false;
  std::snprintf(name.data(), name.size(), "kirari-%04u%02u%02u-%02u%02u%02u-%lu.dmp",
                static_cast<unsigned>(now.wYear), static_cast<unsigned>(now.wMonth),
                static_cast<unsigned>(now.wDay), static_cast<unsigned>(now.wHour),
                static_cast<unsigned>(now.wMinute), static_cast<unsigned>(now.wSecond),
                static_cast<unsigned long>(GetCurrentProcessId()));
  return true;
}

// The code and the step first: the minidump may fail (folder refused, disk full), or never come back from a
// damaged process.
void leave_traces(EXCEPTION_POINTERS* info, DWORD thread) {
  note_crash(info != nullptr ? info->ExceptionRecord->ExceptionCode : 0);
  std::array<char, 64> name{};
  std::array<char, 100> line{};
  const int length =
      dump_to_dir(info, thread, name)
          ? std::snprintf(line.data(), line.size(), "[critical] minidump %s\n", name.data())
          : std::snprintf(line.data(), line.size(), "[critical] no minidump\n");  // i18n-ok: log
  if (length > 0) append_to_log({line.data(), static_cast<std::size_t>(length)});
}

// A single dump per crash: an invalid parameter followed by its abort does not write two.
std::atomic<bool> g_dumped{false};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

// --- Dump writing thread ---

// MiniDumpWriteDump's documentation asks to call it from a thread other than the faulting one: its stack may
// be exhausted or corrupted, and the dump of the writing thread is the least reliable. This thread, created
// at installation, waits for the request; the handler posts it then waits for the write to finish, at most
// kDumpWaitMs. Without this thread (creation refused), the faulting thread writes itself, as before.
struct DumpRequest {
  EXCEPTION_POINTERS* info = nullptr;
  DWORD thread = 0;
};
DumpRequest g_request{};          // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
HANDLE g_dump_asked = nullptr;    // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
HANDLE g_dump_written = nullptr;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
constexpr DWORD kDumpWaitMs = 60'000;

DWORD WINAPI dump_writer(void* /*unused*/) {
  if (WaitForSingleObject(g_dump_asked, INFINITE) != WAIT_OBJECT_0) return 0;
  leave_traces(g_request.info, g_request.thread);
  SetEvent(g_dump_written);
  return 0;
}

void start_dump_writer() {
  g_dump_asked = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  g_dump_written = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  // Short stack: the thread only calls leave_traces; 256 KiB leave dbghelp some margin.
  const HANDLE writer = g_dump_asked != nullptr && g_dump_written != nullptr
                            ? CreateThread(nullptr, SIZE_T{256} * 1024, dump_writer, nullptr,
                                           STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr)
                            : nullptr;
  if (writer == nullptr) {
    if (g_dump_asked != nullptr) CloseHandle(g_dump_asked);
    if (g_dump_written != nullptr) CloseHandle(g_dump_written);
    g_dump_asked = g_dump_written = nullptr;
    return;
  }
  CloseHandle(writer);  // the thread lives until the end of the process
}

void dump_once(EXCEPTION_POINTERS* info) {
  if (g_dumped.exchange(true)) {
    // A second thread crashing meanwhile: Windows would end the process under the first one's writing.
    if (g_dump_written != nullptr) WaitForSingleObject(g_dump_written, kDumpWaitMs);
    return;
  }
  if (g_dump_asked == nullptr) {
    leave_traces(info, GetCurrentThreadId());
    return;
  }
  g_request = DumpRequest{.info = info, .thread = GetCurrentThreadId()};
  SetEvent(g_dump_asked);
  WaitForSingleObject(g_dump_written, kDumpWaitMs);
}

LONG WINAPI on_unhandled(EXCEPTION_POINTERS* info) {
  dump_once(info);
  return EXCEPTION_CONTINUE_SEARCH;  // Windows error reporting follows
}

// An abort, an invalid parameter or a pure call has no exception record: without one the dump names no
// faulting thread and WinDbg opens it on the writing thread (no .ecxr). One is made here, on the faulting
// thread, from its own context; the exception codes are the ones Windows gives these ends.
constexpr DWORD kFatalAppExit = 0x40000015;         // STATUS_FATAL_APP_EXIT: abort, pure call
constexpr DWORD kInvalidCrtParameter = 0xC0000417;  // STATUS_INVALID_CRUNTIME_PARAMETER
void dump_here(DWORD code) {
  CONTEXT context{};
  RtlCaptureContext(&context);
  EXCEPTION_RECORD record{};
  record.ExceptionCode = code;
  record.ExceptionFlags = EXCEPTION_NONCONTINUABLE;
#if defined(_M_X64)
  record.ExceptionAddress = reinterpret_cast<void*>(context.Rip);  // NOLINT(*-reinterpret-cast,*-int-to-ptr)
#elif defined(_M_ARM64)
  record.ExceptionAddress = reinterpret_cast<void*>(context.Pc);  // NOLINT(*-reinterpret-cast,*-int-to-ptr)
#endif
  EXCEPTION_POINTERS pointers{.ExceptionRecord = &record, .ContextRecord = &context};
  dump_once(&pointers);  // waits for the writer: record and context outlive the write
}

void on_abort(int /*signal*/) {
  dump_here(kFatalAppExit);
}

// An invalid parameter passed to the CRT (printf, strcpy_s…) and a pure virtual call would end in __fastfail,
// which the exception filter never sees: neither a dump nor a log line. These handlers leave a dump, then
// stop the process.
void on_invalid_parameter(const wchar_t* /*expression*/, const wchar_t* /*function*/, const wchar_t* /*file*/,
                          unsigned int /*line*/, std::uintptr_t /*reserved*/) {
  dump_here(kInvalidCrtParameter);
  std::abort();
}

void on_pure_call() {
  dump_here(kFatalAppExit);
  std::abort();
}
#else
// --- POSIX: fatal signal to the log ---

// A fatal signal: a line (and the stack, when libc gives one) in kirari.log, then the signal's normal end, so
// that the system keeps its core (systemd-coredump under CachyOS). Nothing is allocated in the handler: the
// path, the buffer and the alternate stack are fixed at installation, and write(2) is one of those a handler
// may call.
std::array<char, 1100> g_log_path{};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
constexpr std::array<int, 5> kFatalSignals{SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};

void put(int fd, const char* text) {
  const ssize_t ignored = write(fd, text, std::strlen(text));
  static_cast<void>(ignored);
}

void put_number(int fd, long value) {
  std::array<char, 24> digits{};
  std::size_t at = digits.size();
  const bool negative = value < 0;
  unsigned long magnitude =
      negative ? 0UL - static_cast<unsigned long>(value) : static_cast<unsigned long>(value);
  do {
    digits[--at] = static_cast<char>('0' + magnitude % 10);
    magnitude /= 10;
  } while (magnitude != 0 && at > 1);
  if (negative) digits[--at] = '-';
  const ssize_t ignored = write(fd, digits.data() + at, digits.size() - at);
  static_cast<void>(ignored);
}

const char* signal_name(int signo) {
  switch (signo) {
    case SIGSEGV:
      return "SIGSEGV";
    case SIGBUS:
      return "SIGBUS";
    case SIGFPE:
      return "SIGFPE";
    case SIGILL:
      return "SIGILL";
    case SIGABRT:
      return "SIGABRT";
    default:
      return "?";
  }
}

#ifdef KIRARI_HAS_BACKTRACE
// The stack, one line per frame: "module-name(+0xoffset) [address]", without the module's folder, which the
// log must not reveal; backtrace_symbols_fd would write the full path. dladdr is what backtrace_symbols_fd
// calls itself.
void put_hex(int fd, std::uintptr_t value) {
  std::array<char, 2 + 2 * sizeof(value)> digits{};
  std::size_t at = digits.size();
  do {
    digits[--at] = "0123456789abcdef"[value & 0xFU];
    value >>= 4U;
  } while (value != 0 && at > 2);
  digits[--at] = 'x';
  digits[--at] = '0';
  const ssize_t ignored = write(fd, digits.data() + at, digits.size() - at);
  static_cast<void>(ignored);
}

void put_frames(int fd, void* const* frames, int count) {
  for (int i = 0; i < count; ++i) {
    const auto address = reinterpret_cast<std::uintptr_t>(frames[i]);  // NOLINT(*-reinterpret-cast)
    Dl_info info{};
    if (dladdr(frames[i], &info) != 0 && info.dli_fname != nullptr) {
      const char* name = info.dli_fname;
      for (const char* c = info.dli_fname; *c != '\0'; ++c)
        if (*c == '/') name = c + 1;
      put(fd, name);
      put(fd, "(+");
      put_hex(fd, address - reinterpret_cast<std::uintptr_t>(info.dli_fbase));  // NOLINT(*-reinterpret-cast)
      put(fd, ") ");
    }
    put(fd, "[");
    put_hex(fd, address);
    put(fd, "]\n");
  }
}
#endif

void on_fatal_signal(int signo) {
  const int fd = open(g_log_path.data(), O_WRONLY | O_APPEND | O_CLOEXEC);
  if (fd >= 0) {
    put(fd, "[critical] crash: signal ");
    put_number(fd, signo);
    put(fd, " (");
    put(fd, signal_name(signo));
    put(fd, ")\n");
    if (const std::size_t stage = stage_length(); stage > 0) {
      put(fd, "[critical] last step: ");  // i18n-ok: log
      const ssize_t ignored = write(fd, g_stage.data(), stage);
      static_cast<void>(ignored);
      put(fd, "\n");
    }
#ifdef KIRARI_HAS_BACKTRACE
    std::array<void*, 48> frames{};
    const int count = backtrace(frames.data(), static_cast<int>(frames.size()));
    put_frames(fd, frames.data(), count);
#endif
    close(fd);
  }
  // SA_RESETHAND restored the default action: the same signal, and the system does its job.
  raise(signo);
}
#endif

}  // namespace

// --- Installation and public accessors ---

void install_crash_dumps([[maybe_unused]] const fs::path& dir, const fs::path& log_file) {
  // The launch's own log: a scripted run writes kirari-scripted.log, not the open player's kirari.log.
  const fs::path log_path = log_file.empty() ? dir.parent_path() / "kirari.log" : log_file;
#ifdef _WIN32
  std::error_code error;
  fs::create_directories(dir, error);
  const std::wstring wide = dir.wstring();
  if (error || wide.size() >= g_dir.size()) {
    log_channel("app")->warn("minidumps off: {}",  // i18n-ok: log
                             error ? error.message() : std::string("folder path too long"));
  } else {
    prune(dir, kKeptCrashDumps);
    std::ranges::copy(wide, g_dir.begin());
    g_dir[wide.size()] = L'\0';
  }
  const std::wstring log = log_path.wstring();
  if (log.size() < g_log.size()) {
    std::ranges::copy(log, g_log.begin());
    g_log[log.size()] = L'\0';
  }
  start_dump_writer();
  SetUnhandledExceptionFilter(on_unhandled);
  std::signal(SIGABRT, on_abort);
  _set_invalid_parameter_handler(on_invalid_parameter);
  _set_purecall_handler(on_pure_call);
  // A stack overflow on the main thread leaves room for the filter; the module threads reserve it at startup
  // (thread_start, core/thread_role.h). A __fastfail (/GS, std::terminate in some libraries) goes through no
  // handler of the process: only Windows error reporting sees it, and the session left open says so at the
  // next launch (problem_report.h).
  kirari::reserve_crash_stack();
#else
  const std::string log = core::to_utf8(log_path);
  if (log.size() >= g_log_path.size()) return;
  std::ranges::copy(log, g_log_path.begin());
  g_log_path[log.size()] = '\0';
  // An alternate stack: a stack overflow leaves no room for the handler on its own.
  static std::array<char, std::size_t{64} * 1024> spare{};
  stack_t stack{};
  stack.ss_sp = spare.data();
  stack.ss_size = spare.size();
  sigaltstack(&stack, nullptr);
#ifdef KIRARI_HAS_BACKTRACE
  std::array<void*, 1> warm{};
  backtrace(warm.data(), 1);  // the first call loads the stack libc: not in the handler
#endif
  for (const int signo : kFatalSignals) {
    struct sigaction action{};
    action.sa_handler = on_fatal_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = static_cast<int>(SA_RESETHAND | SA_ONSTACK);
    sigaction(signo, &action, nullptr);
  }
#endif
}

void note_crash_stage(std::string_view stage) {
  std::string kept(stage.substr(0, g_stage.size() - 1));
  // The handler writes the step straight into kirari.log, past the log's own escaping: a file name with a
  // line feed would add a forged line to a public report.
  std::ranges::replace_if(
      kept, [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7f; }, '?');
  {
    const std::scoped_lock lock(g_stage_writers);
    std::ranges::copy(kept, g_stage.begin());
    g_stage[kept.size()] = '\0';
  }
  note_session_step(kept);
}

std::string crash_stage() {
  const std::scoped_lock lock(g_stage_writers);
  return {g_stage.data(), stage_length()};
}

bool write_crash_dump([[maybe_unused]] const fs::path& file) {
#ifdef _WIN32
  return dump(file.c_str(), nullptr, GetCurrentThreadId());
#else
  return false;
#endif
}

}  // namespace kirari::app::play
