// What the machine and the window's screen say about themselves: refresh rate and HDR headroom according to
// SDL, the screen's name (for its EDID), GPU according to Vulkan, engines present for the wizard.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <SDL3/SDL_video.h>

#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/system_peak.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/hdr_output.h"

namespace kirari::app::play {

// Refresh period of the window's screen; 0 if unknown (the session then measures it on the presentations).
std::int64_t display_period_us(SDL_Window* window);
// The same refresh rate, exact when SDL gives it as a fraction (59.94 Hz = 60000/1001); 0 if unknown.
double display_refresh_hz(SDL_Window* window);
// The height in pixels of the window's screen mode; 0 if unknown.
int display_height(SDL_Window* window);
// Its width, in the same units; 0: unknown.
int display_width(SDL_Window* window);
// The scale the interface is drawn at in this window (ui_scale.h); percent: PlaySettings::ui_scale.
float interface_scale(SDL_Window* window, int percent);
// Peak seen by content (content_peak below); nothing if the screen is not in HDR.
std::optional<double> content_peak_nits(SDL_Window* window);
// What only SDL's video calls say (only the main thread makes them): the mode and the name of the window's
// screen. The two samplings that follow, with it, make no SDL video call (window properties can be read from
// any thread): under Windows, QueryDisplayConfig, DXGI, the registry, which cost milliseconds, happen off the
// presenting thread (display_probe.h).
struct DisplaySdl {
  double hz = 0.0;   // SDL's mode; 0: unknown
  std::string name;  // the screen's name according to SDL, for its EDID
};
DisplaySdl display_sdl(SDL_Window* window);
double display_refresh_hz(SDL_Window* window, const DisplaySdl& sdl);
// A hidden benchmark run simulates the calibrated screen, whatever screen its hidden window lands on:
// display_refresh_hz then returns this refresh rate (--display-hz), and content_peak this HDR peak in nits
// (--display-peak). 0: the window's screen. Set once at launch.
void simulate_display(double hz, double peak_nits);
std::optional<double> content_peak_nits(SDL_Window* window, const DisplaySdl& sdl);
// The same peak with its source and, under Windows, DXGI's full field. Off the presenting thread
// (display_probe.h): DXGI, the registry and the EDID are read there.
std::optional<ContentPeak> content_peak(SDL_Window* window, const DisplaySdl& sdl);
// What the system says about the screen, and the peak deduced from it: content_peak's rule, without a window
// or a system, so that a test can hold it.
struct PeakFacts {
  bool windows = false;
  bool sdl_hdr = false;           // SDL says HDR is active, with a headroom above 1
  double headroom = 1.0;          // SDL's HDR headroom
  double sdr_white_nits = 203.0;  // Windows: the "SDR content brightness" slider; Wayland: reference white
  // What the system says of HDR on this screen: "Use HDR" under Windows, the output's "highDynamicRange" in
  // KWin's file under Linux. It goes before SDL, which does not always see an active HDR, and whose headroom
  // also passes 1 on an SDR screen KWin dims by software. Nothing: the system does not say.
  std::optional<bool> system_hdr_active;
  std::optional<double> edid_peak;  // the peak the EDID announces
  // Linux: the compositor's reference white (KWin's "SDR brightness"). KWin shows content × reference / 203,
  // so a peak in displayed nits (the EDID's) is brought back to content units with it.
  std::optional<double> reference_nits;
  std::optional<double> system_peak;        // the system's calibrated peak (system_peak_nits)
  std::optional<double> system_full_frame;  // Windows: its full field (DXGI)
};
// macOS: the headroom follows the brightness slider and slides over a second or two when the picture first
// asks for more than SDR white (NSScreen's maximumExtendedDynamicRangeColorComponentValue); each new peak
// computes the grade again and measures its true black. Rounded down to an eighth of a stop, 8 % at most
// under the real one: a slide costs a few of them, not one per value. The other systems announce a set value,
// kept as is. Pure.
double headroom_step(double headroom);
#if defined(__APPLE__)
inline constexpr bool kSlidingHeadroom = true;
#else
inline constexpr bool kSlidingHeadroom = false;
#endif
// The calibrated peak first, as soon as HDR is active according to SDL or Windows (otherwise, when SDL does
// not see HDR, Windows's "HDR Calibration" would be ignored); otherwise uncalibrated_peak_nits's estimate.
std::optional<ContentPeak> peak_of(const PeakFacts& facts);
std::optional<double> uncalibrated_peak_nits(const PeakFacts& facts);
// What KWin's entry says of HDR on the window's screen (PeakFacts::system_hdr_active): its own entry decides;
// that of another screen seen on the same port only adds the HDR SDL does not see. Pure.
std::optional<bool> kwin_hdr(const std::optional<KwinOutput>& kwin, bool sdl_hdr);
// The HDR output and the grade's peak deduced from these samples: chain/plan/hdr_output.h.

// An unplugged laptop (SDL_GetPowerInfo): the card is throttled there, the benchmark notes it. Auto is not
// capped there: its ceiling stays the screen's maximum.
bool on_battery();
// A machine without a battery: a desktop.
bool no_battery();
// What SDL (and, under Windows, the display configuration) says about the HDR of the window's screen, for the
// log: enough to understand why an HDR screen is seen as SDR.
std::string describe_hdr(SDL_Window* window);
// The name of the window's screen according to SDL, to choose its EDID.
std::string display_name(SDL_Window* window);
// Under Windows, the interface path of the window's monitor (pick_display); empty elsewhere or if it does not
// read. Without an SDL video call: from any thread.
std::string monitor_interface(SDL_Window* window);
// The window's screen according to its EDID, with its armed VRR: DRM under Linux, NVAPI under Windows on an
// NVIDIA card (window_vrr_armed). Nothing if no EDID reads.
std::optional<DisplayFacts> window_display(SDL_Window* window);
// The same, with the screen's name already read on the main thread (display_sdl): from any thread.
std::optional<DisplayFacts> window_display(SDL_Window* window, const DisplaySdl& sdl);
// VRR armed right now on the window's screen: the connector's DRM CRTC under Linux; under Windows,
// NvAPI_Disp_GetVRRInfo (G-SYNC or G-SYNC Compatible engaged on this screen), read again at most 4 times per
// second. Nothing: the system does not say (AMD or Intel card under Windows, macOS), the presentation
// feedback remains.
std::optional<bool> window_vrr_armed(SDL_Window* window, std::string_view connector);
GpuFacts gpu_facts(const PlaceboScreen& screen);
// Is the CUDA backend next to the player?
bool cuda_backend_present(const PlayerPaths& paths);
// The backends present.
EnginesHere engines_here(const PlayerPaths& paths);

}  // namespace kirari::app::play
