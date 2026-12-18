// Windows's display configuration (QueryDisplayConfig, DisplayConfigGetDeviceInfo), shared by the screen
// facts (host_facts.cpp) and the HDR toggle (windows_hdr.cpp). Windows only.
#pragma once

#if defined(_WIN32)
#include <optional>
#include <vector>
#include <windows.h>

#include <SDL3/SDL_video.h>

namespace kirari::app::play {

// Does this path lead to the screen with this GDI name? Without a name, any path will do.
bool path_on(const DISPLAYCONFIG_PATH_INFO& path, const wchar_t* device);

// Windows's active display paths and their modes: the player's only enumeration (QueryDisplayConfig). The
// configuration can change between asking for the sizes and reading (screen plugged, HDR toggled): Windows
// then answers ERROR_INSUFFICIENT_BUFFER, and the read is redone, three times at most.
struct ActivePaths {
  std::vector<DISPLAYCONFIG_PATH_INFO> paths;
  std::vector<DISPLAYCONFIG_MODE_INFO> modes;
};
std::optional<ActivePaths> active_paths();

// The advanced colour (HDR) facts of a path's target, or nothing if Windows does not say.
std::optional<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO> advanced_color(const DISPLAYCONFIG_PATH_INFO& path);

// The window's screen: its monitor and its GDI name ("\\.\DISPLAY2"), so as to read only its path in the
// display configuration, not the first or the brightest.
struct WindowMonitor {
  HMONITOR handle = nullptr;
  MONITORINFOEXW info{};
};
std::optional<WindowMonitor> window_monitor(SDL_Window* window);

}  // namespace kirari::app::play
#endif
