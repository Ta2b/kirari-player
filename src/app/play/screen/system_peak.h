// The peak the system calibrated for the screen, read where the system keeps it: KDE Plasma
// (~/.config/kwinoutputconfig.json, display settings > HDR: "peak brightness" and "SDR brightness"); Windows
// (DXGI_OUTPUT_DESC1::MaxLuminance, which Windows's "HDR Calibration" app sets). SDL3's HDR headroom is
// relative to the compositor's reference white, not to 203 nits: without this white, the peak deduced from it
// is wrong as soon as the SDR brightness is not 203.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

// What KWin keeps for an output: the peak set by hand ("maxPeakBrightnessOverride") and the reference white
// it shows in HDR, in nits: "sdrBrightness" (or "referenceLuminance" depending on the version) under the
// brightness slider ("brightness", 0 to 1), which brings it down to 5 nits.
struct KwinOutput {
  std::optional<double> peak_override;
  std::optional<double> reference;
  bool hdr = false;          // "highDynamicRange": KWin sends HDR to this output
  bool this_screen = false;  // the entry of the connected screen (edid), not of another one seen on this port
  bool other_screen = false;  // the entry names another screen than the connected one
};
// The peak seen by content on the window's screen (content_peak, host_facts.h) and where it comes from:
// Compositor only for the peak the system calibrated (DXGI, KDE), Headroom for SDL's headroom (× white), Edid
// for the EDID's peak, Default for Windows's cautious value with nothing else.
struct ContentPeak {
  enum class Source : std::uint8_t { Default, Compositor, Headroom, Edid };
  double nits = 0.0;
  Source source = Source::Default;
  std::optional<double> full_frame_nits;  // Windows: DXGI's MaxFullFrameLuminance, with the calibrated peak
  friend bool operator==(const ContentPeak&, const ContentPeak&) = default;
};

// SDL's SDR white property: 1.0 = 80 nits (scRGB), under Windows and Wayland.
inline constexpr double kNitsPerSdlWhite = 80.0;

// Mutter publishes PQ's own range as the screen's, 10,000 nits over its reference white, whatever the EDID
// says; Hyprland does it for a screen whose EDID gives no peak. headroom × white (SDL's headroom and the
// compositor's white, in nits; 0: not said) is then a limit of the signal, not a peak: the EDID's peak
// replaces it, otherwise kUnknownPeakNits, in the units of a PQ shown as is (output_announcement.cpp).
// Nothing when the headroom describes a screen. Pure.
std::optional<ContentPeak> pq_ceiling_peak(double headroom, double white_nits,
                                           std::optional<double> edid_peak);
// The peak of an HDR screen that says none: a common HDR10 screen, cautious (too high lights too much).
inline constexpr double kUnknownPeakNits = 600.0;

// connector: "DP-1" (DRM's "card1-" prefix is removed). Nothing if the output is not there. edid: the start
// of the connected screen's "edidIdentifier" (kwin_edid_key), empty if unknown. KWin keeps one entry per
// screen ever seen on this port: this screen's wins; without it, the one where HDR is active, otherwise the
// first.
std::optional<KwinOutput> parse_kwin_output(std::string_view json, std::string_view connector,
                                            std::string_view edid = {});
// "MSI 15066": the PNP vendor and the product id in decimal, as KWin starts "edidIdentifier". Empty without a
// vendor.
std::string kwin_edid_key(std::string_view manufacturer, std::uint16_t product);
// Is KDE among the desktops of this session ($XDG_CURRENT_DESKTOP, a list separated by ":")? Only there is a
// PQ picture brightened by the desktop's SDR brightness.
bool kde_session();
// The same for GNOME ("ubuntu:GNOME").
bool gnome_session();
// The output of this DRM connector ("card1-DP-1") read from ~/.config/kwinoutputconfig.json; nothing outside
// Linux, outside a KDE session ($XDG_CURRENT_DESKTOP), without the file or without the output. Another
// screen's entry (just replaced on the port, KWin has not written its own yet) only keeps `hdr`: its peak and
// its white are not this screen's.
std::optional<KwinOutput> read_kwin_output(std::string_view connector, std::string_view edid = {});
// This file's modification time (ns), to read it again when KDE rewrites it; nothing without it.
std::optional<std::int64_t> kwin_config_stamp();

// The peak calibrated by the system for the screen of this DRM connector ("card1-DP-1"), in PQ content units
// (render/display_model.h); headroom: SDL3's HDR headroom. Linux: KWin's peak, otherwise headroom × KWin's
// reference white, brought back to the content's white of 203; Windows: MaxLuminance of the DXGI output in
// HDR. Nothing if the system does not say. monitor: under Windows, the window's HMONITOR; only its output
// counts. Without it, the brightest of the outputs in HDR. edid: under Linux, the connected screen's
// kwin_edid_key, like the screen contract: the KWin entry of an old screen on the same port does not count.
// Outside KDE (GNOME, Hyprland, Sway), nothing: the log says so once, and the peak stays SDL's headroom ×
// 203, or what pq_ceiling_peak puts in its place. KDE's file is looked for in config_home ($XDG_CONFIG_HOME,
// otherwise ~/.config).
std::optional<double> system_peak_nits(std::string_view connector, double headroom,
                                       const void* monitor = nullptr, std::string_view edid = {},
                                       double* full_frame_nits = nullptr);

}  // namespace kirari::app::play
