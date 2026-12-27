// The HDR switch of Windows (windows_hdr.h).
#include "app/play/screen/windows_hdr.h"

#if defined(_WIN32)
#include <filesystem>
#include <string>

#include "app/play/screen/windows_display.h"
#include "core/utf8_path.h"
#endif

namespace kirari::app::play {

bool hdr_state_unknown(long refused) {
  constexpr long kInvalidParameter = 87;  // ERROR_INVALID_PARAMETER
  constexpr long kNotSupported = 50;      // ERROR_NOT_SUPPORTED
  return refused == kInvalidParameter || refused == kNotSupported;
}

#if defined(_WIN32)

namespace {

// The Windows 11 24H2 HDR toggle (wingdi.h, SDK 10.0.26100), restated here: an older SDK does not have it,
// and the player tries it before the old toggle.
constexpr auto kSetHdrState = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(16);
struct SetHdrState {
  DISPLAYCONFIG_DEVICE_INFO_HEADER header;
  UINT32 value;  // bit 0: enableHdr
};

std::string monitor_of(const DISPLAYCONFIG_PATH_INFO& path) {
  DISPLAYCONFIG_TARGET_DEVICE_NAME target{};
  target.header = {DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME, sizeof(target), path.targetInfo.adapterId,
                   path.targetInfo.id};
  if (DisplayConfigGetDeviceInfo(&target.header) != ERROR_SUCCESS) return {};
  return core::to_utf8(std::filesystem::path(std::wstring(target.monitorDevicePath)));
}

// The target's HDR, by the rule the screen facts share (hdr_of).
HdrScreen screen_of(const DISPLAYCONFIG_PATH_INFO& path) {
  HdrScreen out{.monitor = monitor_of(path)};
  if (const auto color = advanced_color(path)) {
    const HdrState hdr = hdr_of(*color);
    out.supported = hdr.supported;
    out.active = hdr.active;
  }
  return out;
}

std::optional<HdrScreen> window_screen(SDL_Window* window) {
  const auto monitor = window_monitor(window);
  const auto active = active_paths();
  if (!monitor || !active) return std::nullopt;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (path_on(path, monitor->info.szDevice)) return screen_of(path);
  }
  return std::nullopt;
}

// 24H2's HDR toggle first; the advanced colour toggle only when Windows does not know the first (older
// system): under 24H2 it turns on automatic colour management, not HDR, and a passing refusal of the first
// must not leave it on. `only`: the API that turned the screen on, to give it back with the same one.
std::optional<HdrApi> set_hdr(const std::string& monitor, bool on,
                              std::optional<HdrApi> only = std::nullopt) {
  const auto active = active_paths();
  if (!active) return std::nullopt;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (monitor_of(path) != monitor) continue;
    LONG refused = ERROR_NOT_SUPPORTED;
    if (only != HdrApi::AdvancedColor) {
      SetHdrState state{};
      state.header = {kSetHdrState, sizeof(state), path.targetInfo.adapterId, path.targetInfo.id};
      state.value = on ? 1U : 0U;
      refused = DisplayConfigSetDeviceInfo(&state.header);
      if (refused == ERROR_SUCCESS) return HdrApi::HdrState;
    }
    if (only == HdrApi::HdrState || !hdr_state_unknown(refused)) return std::nullopt;
    DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE color{};
    color.header = {DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE, sizeof(color),
                    path.targetInfo.adapterId, path.targetInfo.id};
    color.enableAdvancedColor = on ? 1U : 0U;
    if (DisplayConfigSetDeviceInfo(&color.header) != ERROR_SUCCESS) return std::nullopt;
    return HdrApi::AdvancedColor;
  }
  return std::nullopt;
}

}  // namespace

HdrSystem windows_hdr_system() {
  return {.screen = [](SDL_Window* window, const std::string&) { return window_screen(window); },
          .set = [](const HdrScreen& screen, bool on,
                    std::optional<HdrApi> only) { return set_hdr(screen.monitor, on, only); }};
}

#endif

}  // namespace kirari::app::play
