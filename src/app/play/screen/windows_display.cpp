// La configuration d'affichage de Windows (windows_display.h).
#include "app/play/screen/windows_display.h"

#if defined(_WIN32)
#include <cwchar>

#include <SDL3/SDL_properties.h>

namespace kirari::app::play {

bool path_on(const DISPLAYCONFIG_PATH_INFO& path, const wchar_t* device) {
  if (device == nullptr) return true;
  DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
  source.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(source), path.sourceInfo.adapterId,
                   path.sourceInfo.id};
  return DisplayConfigGetDeviceInfo(&source.header) == ERROR_SUCCESS &&
         std::wcscmp(source.viewGdiDeviceName, device) == 0;
}

std::optional<ActivePaths> active_paths() {
  for (int attempt = 0; attempt < 3; ++attempt) {
    UINT32 paths = 0;
    UINT32 modes = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &paths, &modes) != ERROR_SUCCESS)
      return std::nullopt;
    ActivePaths out{.paths = std::vector<DISPLAYCONFIG_PATH_INFO>(paths),
                    .modes = std::vector<DISPLAYCONFIG_MODE_INFO>(modes)};
    const LONG status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &paths, out.paths.data(), &modes,
                                           out.modes.data(), nullptr);
    if (status == ERROR_INSUFFICIENT_BUFFER) continue;
    if (status != ERROR_SUCCESS) return std::nullopt;
    out.paths.resize(paths);  // Windows peut en rendre moins que la taille annoncée
    out.modes.resize(modes);
    return out;
  }
  return std::nullopt;
}

std::optional<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO> advanced_color(const DISPLAYCONFIG_PATH_INFO& path) {
  DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO color{};
  color.header = {DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, sizeof(color), path.targetInfo.adapterId,
                  path.targetInfo.id};
  if (DisplayConfigGetDeviceInfo(&color.header) != ERROR_SUCCESS) return std::nullopt;
  return color;
}

std::optional<WindowMonitor> window_monitor(SDL_Window* window) {
  auto* hwnd = static_cast<HWND>(
      SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd == nullptr) return std::nullopt;
  WindowMonitor monitor{.handle = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)};
  monitor.info.cbSize = sizeof(monitor.info);
  if (GetMonitorInfoW(monitor.handle, &monitor.info) == 0) return std::nullopt;
  return monitor;
}

}  // namespace kirari::app::play
#endif
