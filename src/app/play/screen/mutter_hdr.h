// The HDR switch of GNOME (48 and later), for the duration of playback (playback_hdr.h), through
// org.gnome.Mutter.DisplayConfig on the session bus, the interface of GNOME's display settings and of gdctl:
// GetCurrentState reads the monitors, ApplyMonitorsConfig takes the whole layout back with one monitor's
// color mode changed (Mutter has no call for a single monitor).
//
// The configuration is applied as "temporary": GNOME neither writes it in its file nor asks to keep it, and a
// new session starts in SDR.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/screen/playback_hdr.h"

namespace kirari::app::play {

inline constexpr std::uint32_t kMutterBt2100 = 1;  // the HDR color mode; 0: default, 2: SDR native

struct MutterMonitor {
  std::string connector;
  std::string vendor;
  std::string product;
  std::string serial;
  std::string mode;  // the id of the current mode; empty: the monitor is off
  std::optional<std::uint32_t> color_mode;
  std::vector<std::uint32_t> color_modes;  // supported; empty before GNOME 48
  std::optional<std::uint32_t> rgb_range;
  bool underscanning = false;
  bool for_lease = false;
};

struct MutterLogicalMonitor {
  std::int32_t x = 0;
  std::int32_t y = 0;
  double scale = 1.0;
  std::uint32_t transform = 0;
  bool primary = false;
  std::vector<std::string> connectors;
};

struct MutterState {
  std::uint32_t serial = 0;
  std::vector<MutterMonitor> monitors;
  std::vector<MutterLogicalMonitor> logical;
  std::optional<std::uint32_t> layout_mode;  // only when Mutter lets it be set
};

// This connector's monitor; `before` keeps its color mode in SDR. Nothing without the monitor. Pure.
std::optional<HdrScreen> mutter_hdr_screen(const MutterState& state, std::string_view connector);

// The state with this screen in HDR or back in its color mode of before; nothing if it is not one of Mutter's
// or cannot take that mode. Pure.
std::optional<MutterState> mutter_with_hdr(MutterState state, const HdrScreen& screen, bool on);

// The two calls, a double in the tests.
struct MutterDisplays {
  std::function<std::optional<MutterState>()> read;
  std::function<bool(const MutterState&)> apply;
};
HdrSystem mutter_hdr_system(const MutterDisplays& displays);
HdrSystem mutter_hdr_system();

}  // namespace kirari::app::play
