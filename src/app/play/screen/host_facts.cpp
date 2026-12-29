// The machine's and the screen's facts; the contract is in host_facts.h. Under Windows, the display
// configuration (QueryDisplayConfig) gives the screen's exact mode and the HDR that SDL does not always see.
#include "app/play/screen/host_facts.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cwchar>
#include <filesystem>
#include <format>
#include <system_error>
#include <vector>

#include <SDL3/SDL_power.h>
#include <SDL3/SDL_properties.h>

#include "app/play/i18n/i18n.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/system_peak.h"
#include "app/play/screen/wayland_output.h"
#include "app/play/screen/windows_display.h"
#include "app/play/ui/ui_scale.h"
#include "core/utf8_path.h"
#include "render/display_model.h"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Windows display configuration ---

#if defined(_WIN32)
namespace {

struct WindowsMode {
  int width = 0;
  int height = 0;
  double hz = 0.0;
};

// The mode of the window's screen according to Windows's display configuration (QueryDisplayConfig), for the
// screen the window is really on (MonitorFromWindow, not the first screen): the desktop resolution in real
// pixels, which scaling and DPI virtualization do not touch, and the signal's exact refresh rate as a
// fraction (59.94 Hz = 60000/1001; 143.86 Hz), where SDL's mode comes from dmDisplayFrequency, an integer.
std::optional<WindowsMode> windows_mode(SDL_Window* window) {
  auto* hwnd = static_cast<HWND>(
      SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd == nullptr) return std::nullopt;
  MONITORINFOEXW monitor{};
  monitor.cbSize = sizeof(monitor);
  if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &monitor) == 0) return std::nullopt;
  const std::optional<ActivePaths> active = active_paths();
  if (!active) return std::nullopt;
  const std::vector<DISPLAYCONFIG_MODE_INFO>& mode_info = active->modes;
  const std::size_t modes = mode_info.size();
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (!path_on(path, monitor.szDevice)) continue;
    WindowsMode out{};
    if (const UINT32 at = path.sourceInfo.modeInfoIdx;
        at < modes && mode_info[at].infoType == DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE) {
      out.width = static_cast<int>(mode_info[at].sourceMode.width);
      out.height = static_cast<int>(mode_info[at].sourceMode.height);
    }
    // The signal sent to the screen (vSyncFreq), otherwise the path's refresh rate; in VRR, the maximum
    // refresh rate.
    DISPLAYCONFIG_RATIONAL rate = path.targetInfo.refreshRate;
    if (const UINT32 at = path.targetInfo.modeInfoIdx;
        at < modes && mode_info[at].infoType == DISPLAYCONFIG_MODE_INFO_TYPE_TARGET) {
      const DISPLAYCONFIG_RATIONAL signal = mode_info[at].targetMode.targetVideoSignalInfo.vSyncFreq;
      if (signal.Numerator > 0 && signal.Denominator > 0) rate = signal;
    }
    if (rate.Numerator > 0 && rate.Denominator > 0)
      out.hz = static_cast<double>(rate.Numerator) / static_cast<double>(rate.Denominator);
    return out;
  }
  return std::nullopt;
}

}  // namespace
#endif

// --- Screen mode and refresh rate ---

// Refresh period of the window's screen, according to Windows (exact) or SDL; 0 if unknown (the session then
// measures it on the presentations).
std::int64_t display_period_us(SDL_Window* window) {
  if (const double hz = display_refresh_hz(window); hz > 1.0) return std::llround(1e6 / hz);
  const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window));
  if (mode == nullptr || mode->refresh_rate <= 0.0F) return 0;
  return static_cast<std::int64_t>(1e6 / static_cast<double>(mode->refresh_rate));
}

DisplaySdl display_sdl(SDL_Window* window) {
  DisplaySdl out;
  const SDL_DisplayID display = SDL_GetDisplayForWindow(window);
  if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(display); mode != nullptr) {
    if (mode->refresh_rate_numerator > 0 && mode->refresh_rate_denominator > 0)
      out.hz = static_cast<double>(mode->refresh_rate_numerator) /
               static_cast<double>(mode->refresh_rate_denominator);
    else if (mode->refresh_rate > 0.0F)
      out.hz = static_cast<double>(mode->refresh_rate);
  }
  // Under Wayland, the connector follows the name: two screens of the same model are told apart.
  if (const char* name = SDL_GetDisplayName(display); name != nullptr)
    out.name = with_connector(name, wayland_connector(display));
  return out;
}

namespace {
std::atomic<double>& simulated_hz() {
  static std::atomic<double> hz{0.0};
  return hz;
}
std::atomic<double>& simulated_peak() {
  static std::atomic<double> nits{0.0};
  return nits;
}
}  // namespace

void simulate_display(double hz, double peak_nits) {
  simulated_hz().store(hz, std::memory_order_relaxed);
  simulated_peak().store(peak_nits, std::memory_order_relaxed);
}

double display_refresh_hz([[maybe_unused]] SDL_Window* window, const DisplaySdl& sdl) {
  if (const double simulated = simulated_hz().load(std::memory_order_relaxed); simulated > 0.0)
    return simulated;
#if defined(_WIN32)
  if (const auto windows = windows_mode(window); windows && windows->hz > 1.0) return windows->hz;
#endif
  return sdl.hz;
}

double display_refresh_hz(SDL_Window* window) {
  return display_refresh_hz(window, display_sdl(window));
}

namespace {

// The screen's resolution in real pixels. SDL3 gives the mode in points when the desktop is scaled (a 4K
// screen at 200 %: 1920 × 1080, density 2); Windows can also virtualize it: its current mode
// (EnumDisplaySettings) has the last word when it is larger.
OutputSize display_pixels(SDL_Window* window) {
#if defined(_WIN32)
  if (const auto windows = windows_mode(window); windows && windows->width > 0 && windows->height > 0)
    return {windows->width, windows->height};
#endif
  OutputSize out{};
  if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window));
      mode != nullptr && mode->w > 0 && mode->h > 0) {
    const float density = mode->pixel_density > 0.0F ? mode->pixel_density : 1.0F;
    out = {static_cast<int>(std::lround(static_cast<float>(mode->w) * density)),
           static_cast<int>(std::lround(static_cast<float>(mode->h) * density))};
  }
#if defined(_WIN32)
  auto* hwnd = static_cast<HWND>(
      SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
  if (hwnd != nullptr) {
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    DEVMODEW mode{};
    mode.dmSize = sizeof(mode);
    if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &info) != 0 &&
        EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) != 0 &&
        static_cast<int>(mode.dmPelsHeight) > out.height)
      out = {static_cast<int>(mode.dmPelsWidth), static_cast<int>(mode.dmPelsHeight)};
  }
#endif
  return out;
}

}  // namespace

int display_width(SDL_Window* window) {
  return display_pixels(window).width;
}

int display_height(SDL_Window* window) {
  return display_pixels(window).height;
}

float interface_scale(SDL_Window* window, int percent) {
#if defined(_WIN32) || defined(__APPLE__)
  constexpr bool kTrustSystem = true;  // the scale the system recommends for the screen
#else
  constexpr bool kTrustSystem = false;
#endif
  // Asked at each step of a window being resized: under Windows, the height queries the display
  // configuration, which takes milliseconds (display_probe.h).
  const float system = SDL_GetWindowDisplayScale(window);
  const int height = scale_reads_height(percent, system, kTrustSystem) ? display_height(window) : 0;
  return ui_scale(percent, system, height, kTrustSystem);
}

// --- HDR peak ---

#if defined(_WIN32)
namespace {

// The SDR white level set in Windows ("SDR content brightness"), in nits, for the screen with this GDI name;
// 203 if Windows does not say. SDL expresses the HDR headroom relative to this white: the real peak is the
// headroom × this level.
double windows_sdr_white_nits(const wchar_t* device) {
  constexpr double kDefault = 203.0;
  const std::optional<ActivePaths> active = active_paths();
  if (!active) return kDefault;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (!path_on(path, device)) continue;
    const auto color = advanced_color(path);
    if (!color || !hdr_of(*color).active) continue;
    DISPLAYCONFIG_SDR_WHITE_LEVEL white{};
    white.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(white), path.targetInfo.adapterId,
                    path.targetInfo.id};
    if (DisplayConfigGetDeviceInfo(&white.header) != ERROR_SUCCESS || white.SDRWhiteLevel == 0) continue;
    return static_cast<double>(white.SDRWhiteLevel) / 1000.0 * 80.0;  // 1000 = 80 nits
  }
  return kDefault;
}

// Does Windows have HDR active ("Use HDR") on the screen with this GDI name? SDL does not always see it with
// Vulkan: it returns a headroom of 1.00 on a screen Windows says is in HDR. The HDR toggle's rule (hdr_of):
// an SDR screen under automatic colour management is not HDR.
bool windows_hdr_active(const wchar_t* device) {
  const std::optional<ActivePaths> active = active_paths();
  if (!active) return false;
  return std::ranges::any_of(active->paths, [&](const DISPLAYCONFIG_PATH_INFO& path) {
    if (!path_on(path, device)) return false;
    const auto color = advanced_color(path);
    return color && hdr_of(*color).active;
  });
}

}  // namespace
#endif

namespace {

// The system goes before SDL, when it says.
bool hdr_active(const PeakFacts& facts) {
  return facts.system_hdr_active.value_or(facts.sdl_hdr);
}

}  // namespace

// Windows: SDL's headroom depends on the "SDR content brightness" slider (800-nit screen, SDR white at 400:
// headroom 2); the peak the EDID announces bounds it from below, otherwise the mid grey (capped at half the
// peak) no longer has an effect. When SDL does not see HDR (enabled=false or a headroom of 1.00 with Vulkan)
// but the system says it is active (Windows, or KWin under Linux): the EDID's peak, otherwise 600 nits (a
// common HDR10 screen, cautious: too high lights too much). Under KWin these are displayed nits: the content
// peak divides them by reference / 203, as the screen contract does (render/display_model.h). Elsewhere,
// with SDL's HDR: the headroom × 203 nits, unless it is PQ's own range (pq_ceiling_peak, in peak_of).
std::optional<double> uncalibrated_peak_nits(const PeakFacts& facts) {
  if (!hdr_active(facts)) return std::nullopt;
  if (!facts.windows && facts.sdl_hdr) return facts.headroom * 203.0;
  if (facts.sdl_hdr) return std::max(facts.headroom * facts.sdr_white_nits, facts.edid_peak.value_or(0.0));
  const double panel = facts.edid_peak.value_or(kUnknownPeakNits);
  if (facts.windows || !facts.reference_nits) return panel;
  return render::DisplayModel{.panel_peak_nits = panel, .reference_nits = *facts.reference_nits}
      .content_peak_nits();
}

double headroom_step(double headroom) {
  constexpr double kStepsPerStop = 8.0;
  if (!(headroom > 1.0)) return headroom;
  // A set value (2, 4, 16) falls on a step: the margin keeps it there after the logarithm's rounding. The
  // first step above SDR white stays above it, HDR does not go off on the way.
  const double step = std::floor((std::log2(headroom) * kStepsPerStop) + 1e-6);
  return step < 1.0 ? headroom : std::exp2(step / kStepsPerStop);
}

std::optional<bool> kwin_hdr(const std::optional<KwinOutput>& kwin, bool sdl_hdr) {
  if (!kwin) return std::nullopt;
  if (kwin->this_screen) return kwin->hdr;
  return kwin->hdr && !sdl_hdr ? std::optional(true) : std::nullopt;
}

std::optional<ContentPeak> peak_of(const PeakFacts& facts) {
  using Source = ContentPeak::Source;
  if (!hdr_active(facts)) return std::nullopt;
  if (facts.system_peak && *facts.system_peak > 0.0)
    return ContentPeak{
        .nits = *facts.system_peak, .source = Source::Compositor, .full_frame_nits = facts.system_full_frame};
  if (!facts.windows && facts.sdl_hdr) {
    if (const auto peak = pq_ceiling_peak(facts.headroom, facts.sdr_white_nits, facts.edid_peak)) return peak;
  }
  const std::optional<double> estimated = uncalibrated_peak_nits(facts);
  if (!estimated) return std::nullopt;
  // The estimate's source, for the log: SDL's headroom, or the EDID's peak when it wins.
  Source source = facts.sdl_hdr ? Source::Headroom : Source::Default;
  if (facts.edid_peak && (facts.windows ? *estimated == *facts.edid_peak : !facts.sdl_hdr))
    source = Source::Edid;
  return ContentPeak{.nits = *estimated, .source = source};
}

// Peak seen by content on the window's screen: the peak the system calibrated (system_peak.h), otherwise what
// uncalibrated_peak_nits deduces from SDL3's HDR headroom; nothing if the screen is not in HDR.
std::optional<double> content_peak_nits(SDL_Window* window) {
  return content_peak_nits(window, display_sdl(window));
}

std::optional<double> content_peak_nits(SDL_Window* window, const DisplaySdl& sdl) {
  const std::optional<ContentPeak> peak = content_peak(window, sdl);
  return peak ? std::optional(peak->nits) : std::nullopt;
}

std::optional<ContentPeak> content_peak(SDL_Window* window, const DisplaySdl& sdl) {
  if (const double simulated = simulated_peak().load(std::memory_order_relaxed); simulated > 0.0)
    return ContentPeak{.nits = simulated, .source = ContentPeak::Source::Compositor};
  const SDL_PropertiesID props = SDL_GetWindowProperties(window);
  const float headroom = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 0.0F);
  PeakFacts facts{
      .sdl_hdr = SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false) && headroom > 1.0F,
      .headroom = kSlidingHeadroom ? headroom_step(headroom) : static_cast<double>(headroom)};
#if defined(_WIN32)
  facts.windows = true;
  const std::optional<WindowMonitor> monitor = window_monitor(window);
  const wchar_t* device = monitor ? monitor->info.szDevice : nullptr;
  if (!facts.sdl_hdr) {
    facts.system_hdr_active = windows_hdr_active(device);
    if (!*facts.system_hdr_active) return std::nullopt;
  }
  // The peak Windows calibrated ("HDR Calibration" app): MaxLuminance of the DXGI output of the window's
  // screen, whether SDL sees HDR or not. Under Windows the connector is not used: requested even without an
  // EDID in the registry (dock, virtual screen).
  double full_frame = 0.0;
  facts.system_peak = system_peak_nits({}, headroom, monitor ? monitor->handle : nullptr, {}, &full_frame);
  if (full_frame > 0.0) facts.system_full_frame = full_frame;
  if (!facts.system_peak) {
    if (facts.sdl_hdr) facts.sdr_white_nits = windows_sdr_white_nits(device);
    // The EDID of the window's screen, by its instance, not the first screen with the same name.
    if (const auto display = read_display(sdl.name, monitor_interface(window)))
      facts.edid_peak = display->peak_nits;
  }
#else
  if (const float white = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0F);
      white > 0.0F)
    facts.sdr_white_nits = static_cast<double>(white) * kNitsPerSdlWhite;
  const std::optional<DisplayFacts> display = read_display(sdl.name);
  // The KWin entry of this screen, not that of an old screen on the same port.
  const std::string edid = display ? kwin_edid_key(display->manufacturer, display->product) : std::string();
  const std::optional<KwinOutput> kwin = display ? read_kwin_output(display->connector, edid) : std::nullopt;
  facts.system_hdr_active = kwin_hdr(kwin, facts.sdl_hdr);
  if (!hdr_active(facts)) return std::nullopt;
  if (display) facts.edid_peak = display->peak_nits;
  if (!facts.sdl_hdr && kwin) facts.reference_nits = kwin->reference;
  // SDL's headroom is relative to the compositor's reference white (KDE: the "SDR brightness"), not to 203
  // nits: the peak the system calibrated is read from it (system_peak.h).
  if (display) facts.system_peak = system_peak_nits(display->connector, headroom, nullptr, edid);
#endif
  return peak_of(facts);
}

std::string describe_hdr(SDL_Window* window) {
  const SDL_PropertiesID props = SDL_GetWindowProperties(window);
  std::string text =
      std::format("screen HDR according to SDL: enabled={} headroom={:.2f} SDR white={:.2f}",  // i18n-ok: log
                  SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false),
                  SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 0.0F),
                  SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0F));
#if defined(_WIN32)
  if (const std::optional<ActivePaths> active = active_paths()) {
    for (std::size_t i = 0; i < active->paths.size(); ++i) {
      const auto color = advanced_color(active->paths[i]);
      if (!color) continue;
      const HdrState hdr = hdr_of(*color);
      text += std::format(
          "; Windows screen {}: HDR supported={} enabled={} (advanced colour {}, ACM {}, 24H2 {})",  // i18n-ok:
                                                                                                     // log
          i, hdr.supported, hdr.active, color->enabled, color->wide_enforced, color->info2.has_value());
    }
  }
#endif
  return text;
}

// --- Other machine facts ---

bool cuda_backend_present(const PlayerPaths& paths) {
  std::error_code error;
  return std::ranges::any_of(paths.backends, [&](const std::filesystem::path& backend) {
    return core::to_utf8(backend.filename()).contains("cuda") && std::filesystem::exists(backend, error);
  });
}

EnginesHere engines_here(const PlayerPaths& paths) {
  return EnginesHere{.on_cuda = cuda_backend_present(paths)};
}

std::string display_name(SDL_Window* window) {
  const SDL_DisplayID display = SDL_GetDisplayForWindow(window);
  const char* name = SDL_GetDisplayName(display);
  return name != nullptr ? with_connector(name, wayland_connector(display)) : std::string();
}

GpuFacts gpu_facts(const PlaceboScreen& screen) {
  const PlaceboScreen::DeviceFacts facts = screen.device_facts();
  const GpuVendor vendor = vendor_from_pci(facts.pci_vendor);
  const bool nvk = vendor == GpuVendor::Nvidia && facts.mesa_nvk;
  const MatrixUnits units = matrix_units_of(vendor, facts.name, facts.matrix_tile16, nvk);
  return GpuFacts{.name = facts.name,
                  .driver = facts.driver,
                  .vendor = vendor,
                  .vram_bytes = facts.vram_bytes,
                  .host_visible_vram_bytes = facts.host_visible_vram_bytes,
                  .tensor_cores = units.tensor_cores,
                  .wmma = units.wmma,
                  .mesa_nvk = nvk,
                  .xmx = units.xmx,
                  .integrated = facts.integrated};
}

bool on_battery() {
  return SDL_GetPowerInfo(nullptr, nullptr) == SDL_POWERSTATE_ON_BATTERY;
}

bool no_battery() {
  return SDL_GetPowerInfo(nullptr, nullptr) == SDL_POWERSTATE_NO_BATTERY;
}

}  // namespace kirari::app::play
