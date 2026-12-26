// What opening the chain draws from the settings and that is not redone live: the depth of the ring and the
// order of the warp and SPAN (which also decides the motion variant of DistilDRBA). A setting that changes
// them reopens the chain (change_between, settings.h), otherwise interpolation would run in a ring that is
// too short or with one SPAN per created frame.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "chain/plan/chain_settings.h"
#include "chain/plan/factor.h"
#include "core/types.h"

namespace kirari::app::play {

// The highest interpolation factor playback can take: the one chosen by hand, or in Auto the highest whole
// step the display shows (core/auto_ceiling; rife_factor only serves as a switch there); 1 without
// interpolation or with an unknown display in Auto. It is the cap the menu shows ("Auto goes up to ×N").
int top_factor(const ChainSettings& settings, double display_hz, double source_fps);
// The factor that decides the order of the warp and SPAN: the one chosen by hand, or in Auto the highest it
// can take on this display (top_factor, without the chosen cap, which changes during playback without
// reopening the chain). The order therefore does not move with the load. Against the true frame, both orders
// are within 0.1 dB of each other (tools/bench/quality/order.py); a factor of 0 in Auto would send every
// created frame through SPAN, six more times per source on a 1080p display at 144 or 165 Hz. Unknown display
// or frame rate in Auto: 1, only the height decides.
int order_factor(const ChainSettings& settings, double display_hz, double source_fps);
// Ring slots: 4 frames, 6 from ×3 to ×4, 8 beyond, then as many as it takes to stay as far ahead as at ×10
// (33 ms at 240 Hz), up to kMaxRingSlots: a source frame's own work (SPAN, TemporalFix, the motion) comes
// before its first output, and eight frames only cover 11 ms at 720 Hz. In Fast mode, the factor follows the
// display: the ring is sized on top_factor of the display at opening (4 on 60 Hz instead of 8, half the video
// memory of a 4K output), 8 when the display is unknown. factor: Factor{} without interpolation loaded. With
// GMFSS, at least kGmfssRingSlots.
inline constexpr std::uint32_t kGmfssRingSlots = 10;
// Ring slots at most: the bound of RingFrame in main's inbox (player/links.h).
inline constexpr std::size_t kMaxRingSlots = 16;
std::uint32_t ring_depth(const ChainSettings& settings, Factor factor, double display_hz, double source_fps);

struct ChainShape {
  std::uint32_t ring = 4;
  bool warp_after_span = false;
  bool operator==(const ChainShape&) const = default;
};

// An open chain: its shape, and what it was drawn from (the display and the source at opening, so that a
// setting is compared against the same measurement).
struct OpenedChain {
  // What the interpolation engine was loaded for: the settings at opening. Turned off, interpolation lets
  // these settings change live (nothing reloads, live_part), but the loaded engine stays this one:
  // change_between compares the choice to it when interpolation comes back.
  struct Loaded {
    MotionEngine motion_engine = MotionEngine::Rife;
    std::string rife_model;
    GmfssVersion gmfss_version = GmfssVersion::FortunaUnion;
    SpanOrder span_order = SpanOrder::Auto;
    bool rife_fused = true;
    bool drba_fused = true;
    bool smooth_drawings = false;
    bool cubic_warp = false;
    bool operator==(const Loaded&) const = default;
  };

  ChainShape shape;
  double display_hz = 0.0;  // 0: unknown
  double source_fps = 0.0;
  int output_height = 0;     // lines after SPAN
  bool span = false;         // SPAN loaded: without it, the warp order changes nothing
  bool rife_loaded = false;  // without an interpolation engine, the ring stays at 4
  bool gmfss = false;        // GMFSS is the loaded motion engine: refused, RIFE plays under the same choice
  // DistilDRBA as the chain took it: the panel says so, instead of letting one believe the "fused" checkbox
  // decides alone.
  bool drba = false;                // DistilDRBA is the loaded motion engine
  bool drba_fused = false;          // its four fused engines run
  bool drba_motion = false;         // the motion variant (one SPAN per source frame)
  bool drba_fused_capable = false;  // the backend can fuse it
  // A fused engine asked for, tried, then refused: the whole network runs in its place, slower. The refusal
  // code, to say it on screen and in the panel; the detail is in the log.
  std::optional<RefusalCode> drba_fused_refused;
  std::optional<RefusalCode> rife_fused_refused;
  std::optional<Loaded> loaded;  // nothing: compare with the current setting
};

// The settings at opening that the interpolation engine loaded (OpenedChain::loaded).
OpenedChain::Loaded loaded_by(const ChainSettings& settings);

// The shape these settings ask for, for the display and the source of at.
ChainShape chain_shape(const ChainSettings& settings, const OpenedChain& at);
// Do these settings run in the open chain? Without interpolation asked for or loaded, always: the ring stays
// at 4 and nothing is warped (change_between announces the engine to load). A deeper ring than asked fits;
// the warp order must be the same, in both directions (before SPAN is the quality choice under ×3, keeping it
// after would be a quality drop without measurement).
bool fits(const OpenedChain& opened, const ChainSettings& wanted);

}  // namespace kirari::app::play
