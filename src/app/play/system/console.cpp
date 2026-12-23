// The player's console and output (console.h).
#include "app/play/system/console.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>

#include "core/utf8_path.h"
#endif

namespace kirari::app::play {

#ifndef _WIN32
namespace {

// The file a desktop session sends its applications' output to, which nobody reads: ~/.xsession-errors
// (Xsession, LightDM; followed by the display's name on some systems) or SDDM's logs. Known by its name on
// Linux alone.
bool session_log(int fd) {
  std::error_code unreadable;
  const std::filesystem::path file =
      std::filesystem::read_symlink(std::format("/proc/self/fd/{}", fd), unreadable);
  return core::to_utf8(file.filename()).starts_with(".xsession-errors") ||
         file.parent_path().filename() == "sddm";
}

}  // namespace
#endif

void leave_lone_console() {
#ifdef _WIN32
  // kirari.exe is a windowed application: a double click does not open a console (a console that appears for
  // a moment then closes would suggest two openings). Launched from a terminal, the player writes into that
  // terminal's console; a redirected output (pipe, file) stays its own.
  const auto missing = [](DWORD which) {
    const HANDLE handle = GetStdHandle(which);
    return handle == nullptr || handle == INVALID_HANDLE_VALUE;
  };
  const bool out = missing(STD_OUTPUT_HANDLE);
  const bool err = missing(STD_ERROR_HANDLE);
  if ((out || err) && AttachConsole(ATTACH_PARENT_PROCESS) != 0) {
    FILE* reopened = nullptr;
    if (out && freopen_s(&reopened, "CONOUT$", "w", stdout) == 0)
      SetStdHandle(STD_OUTPUT_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stdout))));
    if (err && freopen_s(&reopened, "CONOUT$", "w", stderr) == 0)
      SetStdHandle(STD_ERROR_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stderr))));
  }
  // The log is in UTF-8. The code page is the console's, which the parent terminal keeps after us: it is
  // given back to it at exit.
  if (GetConsoleWindow() != nullptr) {
    static UINT previous = GetConsoleOutputCP();
    if (previous != CP_UTF8 && SetConsoleOutputCP(CP_UTF8) != 0)
      std::atexit([] { SetConsoleOutputCP(previous); });
  }
#endif
}

bool output_captured() {
#ifdef _WIN32
  const auto captured = [](DWORD which) {
    const HANDLE handle = GetStdHandle(which);
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return false;
    const DWORD type = GetFileType(handle);
    return type == FILE_TYPE_PIPE || type == FILE_TYPE_DISK;
  };
  return captured(STD_OUTPUT_HANDLE) || captured(STD_ERROR_HANDLE);
#else
  const auto captured = [](int fd) {
    struct stat st{};
    return fstat(fd, &st) == 0 && (S_ISFIFO(st.st_mode) || (S_ISREG(st.st_mode) && !session_log(fd)));
  };
  return captured(STDOUT_FILENO) || captured(STDERR_FILENO);
#endif
}

}  // namespace kirari::app::play
