// VRR read again during playback: KDE arms or disarms the variable refresh rate according to the active
// window ("Automatic" policy). An isolated read can fall during a switch: a change is only kept after two
// equal reads in a row.
#pragma once

#include <cstdint>
#include <optional>

namespace kirari::app::play {

// NvAPI_Disp_GetVRRInfo (Windows): bit 0 bIsVRREnabled (G-SYNC allowed on this screen), bit 4
// bIsDisplayInVRRMode (engaged right now), an assumption: the public SDK only knows bit 0. Allowed does not
// mean engaged (G-SYNC "full screen only", window): without bit 4 seen set once in this process, arming is
// unknown, and timed presentation (VrrWatch::observe_sure) says it. Pure.
inline constexpr std::uint32_t kNvVrrEnabled = 1U << 0U;
inline constexpr std::uint32_t kNvVrrInMode = 1U << 4U;
constexpr std::optional<bool> nv_vrr_armed(std::uint32_t flags, bool in_mode_seen) {
  if ((flags & kNvVrrEnabled) == 0) return false;
  if ((flags & kNvVrrInMode) != 0) return true;
  return in_mode_seen ? std::optional<bool>(false) : std::nullopt;
}

class VrrWatch {
 public:
  // known: the system said the starting state; otherwise (Windows without NVAPI) armed is only the state the
  // pacing assumes, and known_armed() stays empty until a read says it.
  explicit VrrWatch(bool armed, bool known = true) : armed_(armed), known_(known) {}

  // A read (nothing: the system does not say, ignored). Returns the new state when it changes.
  std::optional<bool> observe(std::optional<bool> reading) {
    if (!reading) return std::nullopt;
    if (*reading == armed_) {
      pending_ = false;
      known_ = true;
      return std::nullopt;
    }
    if (!pending_) {
      pending_ = true;  // first different read: waiting for confirmation
      return std::nullopt;
    }
    armed_ = *reading;
    pending_ = false;
    known_ = true;
    return armed_;
  }

  // A sure read (present timing): kept at once, without confirmation; nothing, ignored.
  std::optional<bool> observe_sure(std::optional<bool> reading) {
    pending_ = false;
    if (reading) known_ = true;
    if (!reading || *reading == armed_) return std::nullopt;
    armed_ = *reading;
    return armed_;
  }
  // The present timing read if it is there (sure), otherwise the system's (to confirm).
  std::optional<bool> observe(std::optional<bool> sure, std::optional<bool> reading) {
    return sure ? observe_sure(sure) : observe(reading);
  }

  // The screen no longer reads: nothing is armed, and the reads of the next one start over.
  void forget() { armed_ = pending_ = known_ = false; }

  bool armed() const { return armed_; }
  // The armed state as a read gave it; nothing as long as no read said it.
  std::optional<bool> known_armed() const { return known_ ? std::optional<bool>(armed_) : std::nullopt; }

 private:
  bool armed_;
  // A read different from armed_ waits for its confirmation. A boolean is enough: the only value different
  // from armed_ is !armed_. An optional<bool> would make gcc 13 report an uninitialized read (Release).
  bool pending_ = false;
  bool known_ = true;
};

}  // namespace kirari::app::play
