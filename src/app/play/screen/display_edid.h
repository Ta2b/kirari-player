// The screen as its EDID describes it (Linux: /sys/class/drm/<output>/edid; Windows: the registry of present
// screens, through SetupAPI; both readable without privileges): name, CTA-861 static HDR block (PQ,
// luminances), and whether it is OLED, in this order:
// 1. DisplayID 2.0, block 0x21 (display parameters), byte 0x1E, bits 6:4 = 010b: definitive;
// 2. table of known models, by vendor and EDID product id or by name;
// 3. EDID heuristic: black ≤ 0.001 nit or code ≤ 2, and full screen ≤ 0.5 × peak, all three announced (a
//    mini-LED can announce an almost null black; the menu's "true black" setting stays in charge);
// 4. otherwise, unknown.
// The peak comes from CTA, otherwise from DisplayID; the black, from the same block as the peak when it gives
// one. No dependency: libdisplay-info is not in the dependency prefix.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "render/display_model.h"

#if defined(__linux__)
struct drm_mode_get_connector;  // <drm/drm_mode.h>
struct drm_mode_modeinfo;
#endif

namespace kirari::app::play {

enum class OledSource : std::uint8_t { DisplayId, KnownModel, Heuristic, Unknown };

struct DisplayFacts {
  std::string connector;                     // "card1-DP-1"
  std::string name;                          // 0xFC descriptor: "MAG 272U E16"
  std::string manufacturer;                  // PNP identifier: "CND"
  std::uint16_t product = 0;                 // EDID product id: 0x8CD7
  std::string panel;                         // known technology: "QD-OLED", empty otherwise
  bool pq = false;                           // EOTF ST 2084 announced
  std::optional<double> peak_nits;           // desired max content (CTA) or DisplayID peak
  std::optional<double> frame_average_nits;  // max frame average (CTA)
  std::optional<double> min_nits;            // announced black, from the block that gives the peak
  std::optional<double> full_frame_nits;     // sustained full-field luminance (DisplayID 2.0, block 0x21)
  std::optional<int> min_code;               // black byte in the CTA block (0: perfect black)
  // What each block announces, before the choice above: the log shows them side by side when both blocks
  // speak, to settle on a single source per quantity on a real screen.
  std::optional<double> cta_peak_nits;
  std::optional<double> cta_min_nits;
  std::optional<double> displayid_peak_nits;
  std::optional<double> displayid_min_nits;
  std::optional<bool> displayid_oled;  // block 0x21: AMOLED or LCD; unspecified: nothing
  bool oled = false;
  // Usable variable refresh rate (VRR): DRM property vrr_capable under Linux (the compositor arms it as it
  // pleases, KDE in full screen); under Windows, the EDID's VRR range (vrr_range), never presentation without
  // vsync (DXGI_FEATURE_PRESENT_ALLOW_TEARING), which every Windows 10 offers even on a fixed 60 Hz screen.
  // Nothing: unknown.
  std::optional<bool> vrr;
  // VRR armed now by the compositor (the CRTC's VRR_ENABLED under Linux) or the driver (NVAPI under Windows,
  // filled in by window_display in host_facts.h). Nothing: unknown (AMD or Intel under Windows: the
  // presentation feedback says it).
  std::optional<bool> vrr_armed;
  // Minimal vertical frequency of the EDID's 0xFD range descriptor (Hz), whether or not it announces a
  // variable frequency: the VRR floor when vrr_range is missing.
  std::optional<int> vrr_min_hz;
  // The variable frequency range the screen announces, in order: DisplayID 2.0 block 0x2B (Adaptive-Sync),
  // CTA-861's AMD FreeSync block, HDMI 2.1 HF-VSDB (VRRmin, VRRmax), then the 0xFD descriptor of an EDID 1.4
  // that says it is continuous-frequency (byte 0x18, bit 0). A range of 10 Hz or less is not one. Nothing:
  // the screen announces no VRR.
  struct VrrRange {
    int min_hz = 0;
    int max_hz = 0;
    friend bool operator==(const VrrRange&, const VrrRange&) = default;
  };
  std::optional<VrrRange> vrr_range;
  // The VRR floor (Hz): that of vrr_range, otherwise vrr_min_hz, otherwise 0.
  int vrr_floor_hz() const { return vrr_range ? vrr_range->min_hz : vrr_min_hz.value_or(0); }
  // Primaries and white from bytes 0x19 to 0x22 of the base block (10 bits: (high << 2 | low) / 1024), only
  // kept if the white is within ±0.01 of D65.
  std::optional<render::Chromaticities> primaries;
  OledSource source = OledSource::Unknown;
};

// What an EDID says (128 bytes per block, extensions included); an unreadable block is ignored.
DisplayFacts parse_edid(std::span<const std::uint8_t> edid);
// A luminance a screen can announce: finite and positive, 10,000 nits at most (the PQ ceiling). A half float
// 0x7C00 (infinity) or a NaN from a damaged EDID is not kept, nor is such a value from DXGI.
bool plausible_nits(double nits);
// "MAG 272U E16 · HDR10, peak 1037 nits, average 265, black 0.00064 nit · OLED: no (EDID)"
std::string describe(const DisplayFacts& display);
// For the log, after describe: empty as long as a single EDID block announces the peak or the black;
// otherwise what each one says, what is kept (CTA's peak and the black from the same block), and what
// DisplayID first would give (as for OLED).
std::string luminance_sources(const DisplayFacts& display);
// The log line: describe, then luminance_sources.
std::string describe_for_log(const DisplayFacts& display);
// VRR armed right now for this connector ("card1-DP-1"), without reading the EDID again: connector_id in
// sysfs, then /dev/dri/cardN, GETCONNECTOR, GETENCODER and the CRTC's VRR_ENABLED property. Nothing outside
// Linux or if the system does not say.
std::optional<bool> vrr_armed_now(std::string_view connector);

#if defined(__linux__)
// The GETCONNECTOR request that reads the connector's current state without asking the kernel for a probe
// (count_modes != 0, mode written to `mode`), as libdrm's drmModeGetConnectorCurrent. Pure, for the tests.
void prepare_current_connector_read(::drm_mode_get_connector& connector, ::drm_mode_modeinfo& mode,
                                    std::uint32_t connector_id);
#endif

// The armed state read in DRM, pure. Without a CRTC (output off), nothing is armed; VRR_ENABLED missing
// (descriptor without DRM_CLIENT_CAP_ATOMIC, driver without VRR) is an unknown state, never "not armed".
constexpr std::optional<bool> vrr_armed_from(std::uint32_t crtc, std::optional<std::uint64_t> vrr_enabled) {
  if (crtc == 0) return false;
  if (!vrr_enabled) return std::nullopt;
  return *vrr_enabled != 0;
}

// The screen of `found` that `wanted` names (the name SDL gives the window's screen). Pure. In order: the
// connector named in full ("DP-2" for "card1-DP-2"), then the EDID's name. Two screens of the same model
// carry the same name: if the first won, its connector would pass for the window's (VRR armed and KWin
// settings of the other screen). The common EDID is returned, without a connector or a state specific to an
// output: unknown rather than wrong. Several screens without any recognized name: nothing, for the same
// reason; likewise for an output or a device that is not in `found`, its EDID did not read (KVM, adapter,
// virtual screen). A name that says neither is that of the only screen, if there is one.
//
// instance (Windows): the interface path of the window's monitor (EnumDisplayDevices,
// EDD_GET_DEVICE_INTERFACE_NAME), or its instance identifier. The screen whose connector (SetupAPI's instance
// identifier) matches it goes before the names: two screens of the same model, a generic SDL name ("Generic
// PnP Monitor") or an EDID without a name do not make another screen's EDID be read.
std::optional<DisplayFacts> pick_display(const std::vector<DisplayFacts>& found, std::string_view wanted,
                                         std::string_view instance = {});
// The connected screen (Linux: /sys/class/drm/*-*/status = connected; Windows: present) that pick_display
// chooses among all. Nothing if no EDID reads, and always nothing on macOS.
std::optional<DisplayFacts> read_display(std::string_view wanted, std::string_view instance = {});

// "\\?\DISPLAY#GSM5B08#5&2a0b3e4c&0&UID4352#{e6f07b5f-…}" (interface path) or
// "DISPLAY\GSM5B08\5&2A0B3E4C&0&UID4352" (instance identifier): both return the second, in capitals, to
// compare them. Pure.
std::string monitor_instance_from_interface(std::string_view path);

}  // namespace kirari::app::play
