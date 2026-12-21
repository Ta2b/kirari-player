// Windows's display configuration (QueryDisplayConfig, DisplayConfigGetDeviceInfo), shared by the screen
// facts (host_facts.cpp) and the HDR toggle (windows_hdr.cpp). Windows only, except the HDR rule, which a
// test holds anywhere.
#pragma once

#include <cstdint>
#include <optional>

namespace kirari::app::play {

// --- The HDR rule ---

// What Windows says about the colour of a screen: GET_ADVANCED_COLOR_INFO_2 (Windows 11 24H2) when it
// answers, and the older GET_ADVANCED_COLOR_INFO.
struct AdvancedColorFacts {
  std::optional<std::uint32_t> info2;  // bit 4: highDynamicRangeSupported, bit 5: highDynamicRangeUserEnabled
  bool supported = false;              // advancedColorSupported
  bool enabled = false;                // advancedColorEnabled
  bool wide_enforced = false;          // wideColorEnforced
};
struct HdrState {
  bool supported = false;
  bool active = false;  // "Use HDR" is on
};
// Windows 11 also sets advancedColorEnabled on an SDR screen under automatic colour management (ACM, wide
// colour enforced): that is not HDR. 24H2's bits when they answer, otherwise advanced colour without ACM. The
// screen facts and the HDR toggle both go through this rule.
HdrState hdr_of(const AdvancedColorFacts& facts);

}  // namespace kirari::app::play

#if defined(_WIN32)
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

// The colour facts of a path's target (hdr_of), or nothing if Windows says nothing.
std::optional<AdvancedColorFacts> advanced_color(const DISPLAYCONFIG_PATH_INFO& path);

// The window's screen: its monitor and its GDI name ("\\.\DISPLAY2"), so as to read only its path in the
// display configuration, not the first or the brightest.
struct WindowMonitor {
  HMONITOR handle = nullptr;
  MONITORINFOEXW info{};
};
std::optional<WindowMonitor> window_monitor(SDL_Window* window);

}  // namespace kirari::app::play
#endif
