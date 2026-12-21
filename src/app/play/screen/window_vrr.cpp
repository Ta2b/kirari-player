// VRR armed on the window's screen (host_facts.h). Under Windows, no public DXGI API says whether G-SYNC or
// FreeSync is engaged: NVAPI says it on an NVIDIA card (nvapi64.dll, shipped with the driver, loaded at run
// time through nvapi_QueryInterface, without any NVIDIA header or file in our sources). AMD's ADLX
// (IADLXDisplayFreeSync::IsEnabled) and Intel's IGCL (ctl_adaptivesync_getset_t) only give the driver's
// setting, not whether this window is served at a variable rate: on those cards arming stays unknown, and
// timed presentation (VrrWatch::observe_sure) says it where the driver offers it.
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>

#include <SDL3/SDL_properties.h>

#include "app/play/screen/host_facts.h"
#include "app/play/screen/vrr_watch.h"
#include "core/log.h"

#if defined(_WIN32)
#include <map>
#include <utility>
#include <windows.h>
#endif

namespace kirari::app::play {

#if defined(_WIN32)
namespace {

// The public identifiers of nvapi_QueryInterface (the SDK's nvapi_interface.h).
constexpr std::uint32_t kNvInitialize = 0x0150E828U;
constexpr std::uint32_t kNvDisplayIdByName = 0xAE457190U;
constexpr std::uint32_t kNvGetVrrInfo = 0xDF8FDA57U;

// NV_GET_VRR_INFO_V1: version, then the flags (bit 0 bIsVRREnabled, bit 4 bIsDisplayInVRRMode, nv_vrr_armed),
// then four reserved words. The version is sizeof | (1 << 16) (MAKE_NVAPI_VERSION).
struct NvVrrInfo {
  std::uint32_t version = sizeof(NvVrrInfo) | (1U << 16U);
  std::uint32_t flags = 0;
  std::uint32_t reserved[4] = {};
};

using QueryInterface = void* (*)(std::uint32_t);
using Initialize = int (*)();
using DisplayIdByName = int (*)(const char*, std::uint32_t*);
using GetVrrInfo = int (*)(std::uint32_t, NvVrrInfo*);

struct Nvapi {
  DisplayIdByName display_id = nullptr;
  GetVrrInfo vrr_info = nullptr;
};

// Loaded once per process; nothing without an NVIDIA driver (AMD or Intel card) or if initialization fails.
const Nvapi* nvapi() {
  static const Nvapi* loaded = []() -> const Nvapi* {
    // System32 only: a DLL with the same name elsewhere is never loaded.
    HMODULE module = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) return nullptr;
    const auto query = reinterpret_cast<QueryInterface>(
        reinterpret_cast<void*>(GetProcAddress(module, "nvapi_QueryInterface")));
    if (query == nullptr) return nullptr;
    const auto init = reinterpret_cast<Initialize>(query(kNvInitialize));
    static Nvapi api{.display_id = reinterpret_cast<DisplayIdByName>(query(kNvDisplayIdByName)),
                     .vrr_info = reinterpret_cast<GetVrrInfo>(query(kNvGetVrrInfo))};
    if (init == nullptr || init() != 0 || api.display_id == nullptr || api.vrr_info == nullptr)
      return nullptr;
    return &api;
  }();
  return loaded;
}

// The GDI name of the window's screen ("\\.\DISPLAY1"), the one NVAPI knows.
std::string gdi_name(SDL_Window* window) {
  auto* hwnd = static_cast<HWND>(
      SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd == nullptr) return {};
  MONITORINFOEXA monitor{};
  monitor.cbSize = sizeof(monitor);
  if (GetMonitorInfoA(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &monitor) == 0) return {};
  return monitor.szDevice;
}

// What NVAPI says about the window's screen; nothing if it does not know it.
struct NvVrr {
  bool enabled = false;       // G-SYNC allowed on this screen: capable
  std::optional<bool> armed;  // engaged right now (nv_vrr_armed); nothing: unknown
};
std::optional<NvVrr> nvapi_vrr(SDL_Window* window) {
  const Nvapi* api = nvapi();
  if (api == nullptr) return std::nullopt;
  // The sampling and the main thread both call it: NVAPI promises nothing across two threads.
  static std::mutex nvapi_guard;
  const std::scoped_lock lock(nvapi_guard);
  const std::string name = gdi_name(window);
  std::uint32_t id = 0;
  if (name.empty() || api->display_id(name.c_str(), &id) != 0) return std::nullopt;
  NvVrrInfo info;
  if (api->vrr_info(id, &info) != 0) return std::nullopt;
  // The structure is written by hand; the raw flags go to the log at each change, to check on the real screen
  // that bit 4 does follow G-SYNC engagement. Per screen (GDI name), under NVAPI's lock. Bit 4 seen on the
  // G-SYNC screen does not make the fixed screen read as "not armed", nor the reverse.
  struct Seen {
    bool in_mode = false;
    std::uint32_t last_flags = UINT32_MAX;
  };
  static std::map<std::string, Seen> seen;
  Seen& here = seen[name];
  if ((info.flags & kNvVrrInMode) != 0) here.in_mode = true;
  if (std::exchange(here.last_flags, info.flags) != info.flags)
    log_channel("app")->info("NVAPI VRR {}: flags {:#x}, reserved {:#x} {:#x} {:#x} {:#x}", name, info.flags,
                             info.reserved[0], info.reserved[1], info.reserved[2], info.reserved[3]);
  return NvVrr{.enabled = (info.flags & kNvVrrEnabled) != 0, .armed = nv_vrr_armed(info.flags, here.in_mode)};
}

}  // namespace
#endif

#if defined(_WIN32)
// The interface path of the monitor carrying the window ("\\?\DISPLAY#GSM5B08#…#{e6f07b5f-…}"), which
// pick_display matches against SetupAPI's instance identifier; empty if it does not read.
std::string monitor_interface(SDL_Window* window) {
  const std::string adapter = gdi_name(window);
  if (adapter.empty()) return {};
  DISPLAY_DEVICEA device{};
  device.cb = sizeof(device);
  for (DWORD i = 0; EnumDisplayDevicesA(adapter.c_str(), i, &device, EDD_GET_DEVICE_INTERFACE_NAME) != FALSE;
       ++i) {
    if ((device.StateFlags & DISPLAY_DEVICE_ACTIVE) != 0 && device.DeviceID[0] != '\0')
      return device.DeviceID;
    device = DISPLAY_DEVICEA{};
    device.cb = sizeof(device);
  }
  return {};
}

#else
std::string monitor_interface(SDL_Window*) {
  return {};
}
#endif

std::optional<DisplayFacts> window_display(SDL_Window* window) {
  return window_display(window, DisplaySdl{.name = display_name(window)});
}

std::optional<DisplayFacts> window_display(SDL_Window* window, const DisplaySdl& sdl) {
#if defined(_WIN32)
  std::optional<DisplayFacts> display = read_display(sdl.name, monitor_interface(window));
  if (display) {
    if (const auto nv = nvapi_vrr(window)) {
      if (!display->vrr_armed) display->vrr_armed = nv->armed;
      // A G-SYNC screen with a module often announces no range in its EDID.
      if (nv->enabled) display->vrr = true;
    }
  }
#else
  (void)window;
  std::optional<DisplayFacts> display = read_display(sdl.name);
#endif
  // Armed implies capable, whatever the source.
  if (display && display->vrr_armed.value_or(false)) display->vrr = true;
  return display;
}

std::optional<bool> window_vrr_armed([[maybe_unused]] SDL_Window* window, std::string_view connector) {
#if defined(_WIN32)
  // A driver call at each loop round would be too much: the read is kept for 250 ms, for this screen only:
  // the window moved to another screen reads it again at once.
  constexpr auto kReread = std::chrono::milliseconds(250);
  static std::mutex guard;
  static std::chrono::steady_clock::time_point read_at;
  static std::string read_for;
  static std::optional<bool> last;
  const std::string name = gdi_name(window);
  const std::scoped_lock lock(guard);
  if (const auto now = std::chrono::steady_clock::now(); now - read_at >= kReread || name != read_for) {
    read_at = now;
    read_for = name;
    const auto nv = nvapi_vrr(window);
    last = nv ? nv->armed : std::nullopt;
  }
  (void)connector;
  return last;
#else
  return vrr_armed_now(connector);
#endif
}

}  // namespace kirari::app::play
