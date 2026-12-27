// The chain settings (src/chain): what play.toml and the command line ask of upscaling, TemporalFix,
// interpolation and HDR output, with nothing from the interface. The plan (chain/plan) only reads this;
// PlaySettings (app/play/settings/settings.h) inherits from it and adds sound, languages, grade, interface
// and updates. The names and labels of these choices stay in settings.h, next to play.toml and the menu.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chain/plan/factor.h"
#include "chain/plan/precision.h"
#include "chain/plan/temporal_fix.h"
#include "chain/plan/work_size.h"
#include "core/profile.h"

namespace kirari::app::play {

// --- Choices ---

// Downscaling filter before SPAN (merged at ingestion, in source codes): the one of the profiles
// (core/profile.h), same names in play.toml and user.toml.
using Downscale = core::DownscaleFilter;

// What makes the intermediate frames: RIFE (network, 4.25 or 4.22 lite, with or without keeping the poses),
// DistilDRBA (kernels/spec/distil_drba.h: a three-frame RIFE trained to imitate DRBA, the poses kept by the
// network itself, one frame of delay) or GMFSS Fortuna Union alone (upscale_gmfss.cpp, under CUDA as under
// Vulkan; RIFE replaces it without its graphs or on an engine that does not run it, for the whole session).
// The names of the old GMFSS (0.10.0): "gmfss" reads as RIFE, "gmfss_union" as GMFSS alone. The numeric value
// is written nowhere: play.toml carries the name.
enum class MotionEngine : std::uint8_t { Rife, DistilDrba, Apple, Gmfss };
inline constexpr int kMotionEngineCount = 4;
// Apple is only kept to read old play.toml files (interp_retired.h).
constexpr bool offered(MotionEngine engine) {
  return engine != MotionEngine::Apple;
}

// What GMFSS plays with. Fortuna Union, or AnimeRun, the "new union model" its author trained afterwards: one
// network, one cost. NeuFlow: NeuFlow v2 estimates the motion instead of GMFlow, on its CUDA kernels alone
// (neuflow_fits). Each has its two graphs (engines/gmfss_model.h); a version whose graphs are missing gives
// way to Fortuna Union or to AnimeRun. As for MotionEngine, play.toml carries the name.
enum class GmfssVersion : std::uint8_t { FortunaUnion, AnimeRun, NeuFlow };
inline constexpr int kGmfssVersionCount = 3;

// The interpolation models the menu shows (docs/interpolation.md), by name: DistilDRBA v2 lite, RIFE 4.22
// lite, RIFE 4.25 and GMFSS alone, whose version is a choice of its own (GmfssVersion).
enum class InterpLevel : std::uint8_t { DistilDrba, Rife422Lite, Rife425, GmfssUnion };
inline constexpr std::string_view kRife422LiteFile = "rife_v4.22_lite.onnx";
inline constexpr std::string_view kRife425File = "rife_v4.25.onnx";
struct InterpChoice {
  InterpLevel level;
  MotionEngine engine;
  std::string_view rife_model;  // empty outside RIFE
};
inline constexpr std::array<InterpChoice, 4> kInterpLevels{{
    {.level = InterpLevel::DistilDrba, .engine = MotionEngine::DistilDrba, .rife_model = {}},
    {.level = InterpLevel::Rife422Lite, .engine = MotionEngine::Rife, .rife_model = kRife422LiteFile},
    {.level = InterpLevel::Rife425, .engine = MotionEngine::Rife, .rife_model = kRife425File},
    {.level = InterpLevel::GmfssUnion, .engine = MotionEngine::Gmfss, .rife_model = {}},
}};
// The choice of an engine and of the RIFE model it loads (the empty name of play.toml already resolved);
// nullopt for another RIFE model alone, or an unplugged engine.
constexpr std::optional<InterpLevel> interp_level(MotionEngine engine, std::string_view rife_model) {
  for (const InterpChoice& choice : kInterpLevels) {
    if (choice.engine != engine) continue;
    if (engine == MotionEngine::Rife && choice.rife_model != rife_model) continue;
    return choice.level;
  }
  return std::nullopt;
}

// The interpolation warp relative to SPAN (motion variant of RIFE or DistilDRBA, with SPAN). Before: SPAN
// upscales each output, intermediate frames included (×3: three passes per source frame), and cleans the
// warp's defects. After: SPAN upscales each source frame once, and the warp deforms the upscaled frames at
// the output size. Auto: after as soon as the output exceeds kWarpAfterSpanAbove lines, where SPAN costs the
// most (1080p → 4K on an RTX 4070 Ti: 8.3 ms per pass under CUDA before the resident Winograd, 15.4 ms under
// Vulkan, docs/engines.md, against 0.4 ms for the warp), or as soon as the factor reaches ×3 (two frames
// created per pair, two more SPAN passes against two warps): chosen by hand, or in Auto the highest that the
// display allows it (order_factor, chain_shape.h).
// Quality of both orders measured on the bench (tools/bench/quality/order.py): as close to the true frame as
// each other (0.1 dB), the frame created after SPAN 0.5 to 1.3 % less sharp and less "SPAN" (2 to 3 dB more
// distance from SPAN of the true frame); gain: one SPAN pass per source instead of one per shown frame.
enum class SpanOrder : std::uint8_t { Auto, Before, After };
inline constexpr int kWarpAfterSpanAbove = 1080;

inline constexpr int kWarpAfterSpanFactor = 3;
// Does the warp go after SPAN for an output of output_height lines, at the chain's highest factor
// (max_factor, rounded down, order_factor; 0: unknown)?
constexpr bool warp_after_span(SpanOrder order, int output_height, int max_factor = 0) {
  return order == SpanOrder::After || (order == SpanOrder::Auto && (output_height > kWarpAfterSpanAbove ||
                                                                    max_factor >= kWarpAfterSpanFactor));
}

// HDR output (Video > General): Auto follows the system (HDR10 as soon as the display receives enough of it,
// chain/plan/hdr_output.h: system_hdr), On takes it as soon as the system is in HDR, even under the
// brightness threshold, Off keeps graded SDR, like --sdr. hdr_output in [video] of play.toml.
enum class HdrMode : std::uint8_t { Auto, On, Off };

// The chain preset (auto_config.h): Auto takes the machine's tier, Custom leaves the settings made by hand.
enum class Preset : std::uint8_t { Auto, Economy, Fast, Normal, Quality, Ultra, Custom };
inline constexpr int kPresetCount = 7;

// The bounds of auto_cap (fps): from the rate of a film to that of the fastest displays; 0 takes the
// display.
inline constexpr int kAutoCapMin = 24;
inline constexpr int kAutoCapMax = 1000;

// The trials of the [experimental] section; a command-line option turns one on for one playback only
// (settings_options.cpp).
struct ExperimentalSettings {
  bool sharp1_winograd = true;
  bool operator==(const ExperimentalSettings&) const = default;
};

namespace limits {
// The bottom of the range is the HDR threshold (kMinHdrPeakNits, chain/plan/hdr_output.h; held by a
// static_assert in hdr_output.cpp): an adjustable peak always makes an HDR output. The top follows HDR
// televisions of 3000 to 4000 nits; the grade accepts up to 10,000 (render::grade_limits::kPeakNits).
inline constexpr core::Range<int> kTrueHdrPeak{350, 4000};  // or 0: automatic
}  // namespace limits

// --- ChainSettings ---

struct ChainSettings {
  ExperimentalSettings experimental;
  // Auto-configuration: Auto by default, including when the first launch's wizard is skipped and after "Reset
  // all". A play.toml from before the [auto] section reads as Custom: its settings do
  // not move. Outside Custom, the chain is rebuilt for each video.
  Preset preset = Preset::Auto;
  // The stages Auto plays and measures (the assistant's tastes, Video > General): an unticked one stays off,
  // calibrated or not. The other presets and Custom ignore them.
  bool auto_sharper = true;   // SPAN
  bool auto_smoother = true;  // RIFE
  bool upscale = true;
  // "Restore line art": a source taller than work_height is downscaled then upscaled back by SPAN, which
  // fixes the blur of the lines for four times less computation. Off: such a source keeps all its detail and
  // SPAN does not touch it.
  bool restore_lines = true;
  // The AnimeJaNai line art that the presets take: Sharp1 (sharp, the default) or as trained (natural).
  // Custom follows model as is.
  bool natural_lines = false;
  std::string model;  // SPAN ONNX file (name only); empty: the current player's
  // Temporal stabilization before SPAN (temporal_fix.h); off by default. Auto does not touch it. Reloads the
  // chain.
  TemporalFix temporal_fix = TemporalFix::Off;
  bool temporal_fix_full = false;  // at full working size; otherwise at half size, detail kept
  int work_height = 720;
  // The same without upscaling, when the card does not hold the other stages at the size of the source; 0:
  // the source as it is. A setting of its own: whoever turned upscaling off keeps their work_height, which
  // would take the detail of their videos.
  int work_height_off = 0;
  Downscale downscale = Downscale::Hermite;
  int rife_factor = kDefaultRifeFactor;  // 0: no interpolation
  int rife_factor_den = 1;               // 2: ×rife_factor / 2 (×1.5: 3 and 2)
  // Auto mode: each frame is computed for the instant it will be seen (core/free_grid.h), at the rate the GPU
  // holds; live. rife_factor caps nothing: the factor follows the display refresh rate (top_factor,
  // chain_shape.cpp) and only auto_cap bounds it. Auto is the default; a fixed multiplier (command line,
  // export) turns it off.
  bool rife_auto = true;
  // Cap of the output rate in auto mode, in fps (60, 120…); 0: the display's, the maximum.
  int auto_cap = 0;
  // "Turn off interpolation if the card cannot keep up" (motion_cut.h): in Fast mode, RIFE that no longer
  // produces one interpolated frame per source pair for about ten seconds is turned off for the current
  // video, and the card given back to SPAN. Unchecked: RIFE continues whatever happens. Live.
  bool auto_off = true;
  MotionEngine motion_engine = MotionEngine::Rife;
  std::string rife_model;  // RIFE ONNX file (name only); empty: the card's default
  GmfssVersion gmfss_version = GmfssVersion::FortunaUnion;  // read by GMFSS alone
  // Keep the poses (DRBA, kernels/spec/poses.h): a character animated on twos keeps its rhythm while the
  // background is interpolated; live.
  bool keep_poses = true;
  // Pacing of Instant mode on a fixed-rate display (core/free_grid.h, FreeInputs::steady): Steady, a whole
  // number of periods between two frames when the card cannot hold every refresh; false: Highest rate, the
  // highest throughput, at the cost of an irregular rhythm. Highest rate by default: on an RX 6500 and a 60
  // Hz display, 50 irregular fps against 30 regular ones (measured), preferred in use. Live; no effect with
  // VRR.
  bool steady_pacing = false;
  // "Smooth held drawings" (upscale_smooth.cpp): a drawing held for two to six frames, followed by a new
  // drawing, blends into a single motion instead of staying frozen and then jumping; a longer hold keeps the
  // copy, a cut stays a cut. RIFE and GMFSS only; takes precedence over keep_poses (poses_kept), of which it
  // is the opposite. Off by default; reloads the chain (the stage reads five frames ahead).
  bool smooth_drawings = false;
  // Fewer RIFE passes on pairs that move a lot (rife_plan.h, middle_reaches): instants near the middle are
  // derived from it as on a calm pair, and RIFE only runs again at the instants that the extended middle no
  // longer serves. With the poses (the default); live. Trial, off by default: to be judged by eye
  // (docs/interpolation.md).
  bool strong_middle = false;
  // Fused RIFE (kernels/spec/rife_fused.h): the network cut into small pieces linked by glue kernels, instead
  // of the whole network. Only decides under Vulkan (fused_choice.h), for a RIFE whose structure is
  // recognized (4.25, 4.22 lite), the whole RIFE taking over otherwise or on a failure; under CUDA, RIFE is
  // always native and the setting has no effect (live/chain_rife.cpp). Outside play.toml.
  bool rife_fused = true;
  // The final interpolation warp in Catmull-Rom (kernels::RifeWarp: 4 × 4 points, a = −0.5) instead of the
  // network's bilinear: sharper thin lines in the intermediate frames, for a few more reads. RIFE only (the
  // end of fused RIFE, and the warp of the motion variant). On by default; reloads the chain.
  bool cubic_warp = true;
  // Fused DistilDRBA (kernels/spec/drba_fused.h): the network cut into four pieces linked by glue kernels,
  // instead of the whole network. Only decides under Vulkan (fused_choice.h), for a DistilDRBA v2 lite whose
  // structure is recognized, the whole network taking over otherwise or on a failure; under CUDA, DistilDRBA
  // is always native and the setting has no effect (live/chain_setup.cpp). Outside play.toml.
  bool drba_fused = true;
  // The precision levels (precision.h): SPAN sums in f16 at Balance, in f32 at Quality (span_variants.h).
  // Reloads the chain.
  PrecisionTier span_precision = PrecisionTier::Balanced;
  // The warp before or after SPAN (SpanOrder); Auto by default, outside play.toml.
  SpanOrder span_order = SpanOrder::Auto;
  // The peak the HDR grade aims at, in nits (hdr section of play.toml); 0: the peak the display announces.
  int true_hdr_peak = 0;
  // The wanted HDR output (HdrMode); hdr_native follows from it at each opening and follows the system in
  // Auto and On. Live.
  HdrMode hdr_mode = HdrMode::Auto;
  // The current output: HDR (SDR goes to PQ through libplacebo, then the guided anime grade) or graded SDR.
  // Not a setting: decided at each opening according to hdr_mode and the system (chain/plan/hdr_output.h,
  // hdr_wanted), followed if HDR is turned on or off during playback, never written to play.toml.
  bool hdr_native = false;
  friend bool operator==(const ChainSettings&, const ChainSettings&) = default;
};

// --- Derived readings ---

// The engines that leave the choice of how to treat held drawings: DistilDRBA always keeps the poses.
constexpr bool treats_held_drawings(MotionEngine engine) {
  return engine == MotionEngine::Rife || engine == MotionEngine::Gmfss;
}

// The choice stays recorded when another engine is selected.
inline bool smooth_drawings_requested(const ChainSettings& s) {
  return treats_held_drawings(s.motion_engine) && s.smooth_drawings;
}

inline bool poses_kept(const ChainSettings& s) {
  return s.keep_poses && !smooth_drawings_requested(s);
}

// The interpolation factor of the settings.
inline Factor factor_of(const ChainSettings& s) {
  return {.num = s.rife_factor, .den = s.rife_factor_den};
}

// The working height that applies, with upscaling or without.
inline int work_height_of(const ChainSettings& s) {
  return s.upscale ? s.work_height : s.work_height_off;
}

// Does SPAN run, and at what size does the chain work, for a source of this size? The only two readings of
// the working height for the chain: chain_setup, the ring, the stage and the export.
inline bool span_runs(const ChainSettings& s, int source_height) {
  return span_runs(s.upscale, s.restore_lines, source_height, s.work_height);
}
inline WorkSize chain_work_size(const ChainSettings& s, int width, int height) {
  return chain_work_size(s.upscale, s.restore_lines, width, height, work_height_of(s));
}

}  // namespace kirari::app::play
