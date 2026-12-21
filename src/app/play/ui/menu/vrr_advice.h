// Which VRR advice the motion tab gives above the Auto ×1 (settings_motion_tab.cpp), pure so that a test
// holds it. Arming is unknown under Windows without NVAPI (AMD, Intel: no driver or DXGI call says whether
// FreeSync is engaged right now) until timed presentation says it: unknown is never shown as "turned off".
#pragma once

#include <cstdint>
#include <optional>

namespace kirari::app::play {

enum class VrrAdvice : std::uint8_t {
  None,
  Unavailable,     // the screen announces no VRR
  TurnedOff,       // full screen, and the system says VRR is not armed
  FullScreenOnly,  // in a window, VRR is not armed (KDE never arms it there)
};

// armed: nothing when the system does not say. windows: under KDE, a window without a known armed state is
// not armed (KDE only arms full screen); under Windows, only a read "not armed" counts.
constexpr VrrAdvice vrr_advice(bool capable, std::optional<bool> armed, bool fullscreen, bool windows) {
  if (!capable) return VrrAdvice::Unavailable;
  if (fullscreen) return armed == false ? VrrAdvice::TurnedOff : VrrAdvice::None;
  if (armed == true) return VrrAdvice::None;
  return windows && !armed.has_value() ? VrrAdvice::None : VrrAdvice::FullScreenOnly;
}

}  // namespace kirari::app::play
