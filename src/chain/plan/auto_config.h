// The automatic configuration (docs/ARCHITECTURE.md): a preset (Auto, Economy, Fast, Normal, Quality, Ultra,
// Custom) gives the chain (downscale, SPAN, interpolation) according to the card's tier (gpu_tier.h), the
// display and the video. "Custom" touches nothing: it is the state of hand-made settings, never overwritten.
// Only the chain is written; HDR, colors, sound and languages stay with the user.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chain/plan/calibrated_chain.h"
#include "chain/plan/chain_settings.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/model_choice.h"
#include "core/source_info.h"

namespace kirari::app::play {

// DistilDRBA in Auto (Quality and Ultra tiers): false until its quality gate is passed. The gate: on the
// quality bench, over windows of a real episode, DistilDRBA must do at least as well as RIFE 4.25 against the
// true frame, and hold its time on the card. Until then these tiers take RIFE 4.25 (level_rife_model).
// Choosing DistilDRBA by hand stays open.
inline constexpr bool kDistilDrbaInAuto = false;

// ArtCNN in the Economy and Light tiers: false until the small-card bench (tools/bench/light_bench.sh,
// docs/engines.md) has shown a better image than Economy (without upscaling) at the same cost. True, Economy
// upscales with ArtCNN C4F16 instead of playing the source as is, and Light takes ArtCNN C4F32 instead of
// SPAN (kEconomySpanModel and kLightTierSpanModel, auto_config.cpp). Choosing it by hand in the model list
// stays open.
inline constexpr bool kLightSpanInAuto = false;

// Anime4K Fast (anime4k_choice.h) in the Economy tier, preset and Auto: false until the small-card bench
// (tools/bench/small_gpus.py, docs/anime4k.md) has shown, on an iGPU, a better image than Economy without
// upscaling, held without a lost frame. True, Economy upscales with it from half the display; it takes
// precedence over ArtCNN (no network engine to build). Choosing it by hand in the model list stays open.
inline constexpr bool kAnime4kInAuto = false;

std::string_view key(Preset preset);  // "auto", "economy", "fast", "normal", "quality", "ultra", "custom"
// The English menu label, translation key (ui/chain_labels.h: label).
std::string_view label_key(Preset preset);
std::optional<Preset> preset_from_key(std::string_view text);

// The models of a level, in FP16: SPAN Balanced Sharp (b8f64) and RIFE 4.25 at the Quality and Ultra levels
// (Tier::Quality and Tier::Ultra), the default SPAN (Performance Sharp, b5f48; returned empty) and RIFE 4.22
// lite below. Calibration plays these same models (machine_calibration.h), then those of Quality when the
// chain holds at the highest step: calibrating never lowers the model and can raise it. A source frame lasts
// 41.7 ms at 24 fps and takes a single SPAN, whose times on an RTX 4070 Ti are in docs/engines.md; this
// card's calibration holds the Quality chain at 1080p under CUDA, stabilization included
// (docs/interpolation.md).
inline constexpr std::string_view kQualitySpanModel = kSpanCatalogue[2];  // Sharp1 Balanced, b8f64
inline constexpr std::string_view kQualityRifeModel = kRife425File;
inline constexpr std::string_view kLightRifeModel = kRife422LiteFile;
std::string_view level_span_model(Tier level);  // empty: the player's default model
std::string_view level_rife_model(Tier level);

// The machine: its detected tier and the display. display_height and display_hz at 0: unknown (1080p, 60 Hz).
struct Machine {
  Tier tier = Tier::Normal;
  int display_height = 0;
  double display_hz = 0.0;
  // What the benchmark's exploration found better than the level's chain (bench.toml); 0 or empty: the
  // level's chain as is. Only valid for the Auto preset.
  int explored_work_height = 0;
  std::string explored_rife_model;
  std::optional<CalibratedChain> calibrated;  // calibrated Auto: takes precedence over exploration and the
                                              // level
  int display_width = 0;  // 0: unknown, the image then takes the whole height of the display
  // Matrix units that the networks use (gpu_facts.h: matrix_units). Without them, the Auto preset takes
  // ArtCNN C4F16 instead of SPAN (auto_config.cpp: set_span), at the same working height, and keeps RIFE.
  // Calibration and the benchmark measure ArtCNN there too (machine_calibration.h: calibration_models):
  // calibrated Auto replays what they measured. The other presets and the menu keep SPAN.
  bool matrices = true;
  // CUDA plays SPAN (CalibrationHost::on_cuda), otherwise Vulkan: the SPAN-only budget of a source that is
  // not interpolated follows the engine's measured time (auto_config.cpp: span_alone_height).
  bool on_cuda = false;
  // The card is ranked by its CUDA throughput (TierEstimate::cuda_ranked): under Vulkan its tier is already
  // one lower (estimate_for_engine), so span_alone_height does not count the Vulkan time a second time.
  bool cuda_ranked = false;
};

// The working height of a level on this display, before exploration and the source (0: unknown display,
// 1080p): the one the Auto preset sets, and that the tooltip recommends (card_advice.h).
int level_work_height(Tier level, int display_height);

// The chain level of a preset: Auto takes the machine's tier; Economy, Fast, Normal, Quality and Ultra give
// levels 0 to 4. Custom: nothing.
std::optional<Tier> chain_level(Preset preset, Tier detected);

// settings with the preset's chain for this machine and this source; settings.preset == Custom: unchanged.
// Idempotent.
ChainSettings apply_preset(const ChainSettings& settings, const Machine& machine,
                           const core::SourceInfo& source);

// The source assumed when none is open, the most common: a 1080p episode at 23.976 frames per second.
inline constexpr core::SourceInfo kTypicalSource{.width = 1920, .height = 1080, .fps = 24000.0 / 1001.0};

// What a preset's chain was derived for: apply_preset's arguments, the preset apart from the settings.
struct PresetFit {
  Preset preset = Preset::Auto;
  Machine machine;
  core::SourceInfo source;
};
// The chain to keep for the videos to come. A preset fits its chain to the open source (a height brought down
// to it, no interpolation outside the anime rates): right for this video, wrong for the next one as soon as
// an edit switches to Custom, which nothing derives again. These values become those of a typical source; a
// value that is not the preset's any more (edited, a session shortcut, an option) stays. settings: the chain
// in use, under a preset, or Custom since an edit under fit.preset.
ChainSettings without_source_fit(const ChainSettings& settings, const PresetFit& fit);

// Does this calibration give the chain wanted, having measured every stage wanted? apply_preset follows it
// then, and otherwise plays an estimate it bounds.
bool covers(const CalibratedChain& calibration, const ChainSettings& wanted);

// The display shows frames in between for a source of this frame rate: Auto interpolates from a refresh rate
// twice the source's. display_hz ≤ 0: unknown, nothing speaks against it.
bool display_shows_motion(double display_hz, double fps);

// Auto plays the source as it is on this machine, whatever its tastes (auto_sharper, auto_smoother): the
// Economy level, until a calibration holds SPAN or RIFE. The tastes then only say what a calibration
// measures.
bool auto_plays_source(const Machine& machine);

// Does the chain (the one apply_preset writes) differ between a and b? A chain setting changed by hand while
// a preset is chosen switches the settings to Custom.
bool preset_chain_differs(const ChainSettings& a, const ChainSettings& b);
// The preset after an edit in the menu (before: the settings at the start of the frame, after: as edited):
// Custom when a chain setting changed by hand under the same preset. The Auto tastes (auto_sharper,
// auto_smoother) are Auto's own: the chain they rebuild keeps Auto.
Preset preset_after_edit(const ChainSettings& before, const ChainSettings& after);

// The window moved to a display of another height reopens a preset's chain (the working height follows the
// current display); Custom keeps its own. A display of another refresh rate too, when interpolation turns on
// or off (refresh rate / source frame rate goes from ×1 to ×2 or more); beyond that, Auto follows the display
// during playback. Unknown refresh rates or frame rate (0): only the height counts.
struct DisplayMove {
  int opened_height = 0;  // the display at opening
  double opened_hz = 0.0;
  double source_fps = 0.0;
  int now_height = 0;  // the current display
  double now_hz = 0.0;
  Tier level = Tier::Normal;  // the card's detected level, which Auto follows
  int source_height = 0;      // 0: unknown, the working height is not bounded by the source
  // The widths, for the height the image takes on the display (a portrait display, a 21:9 one); 0: unknown,
  // the image takes the whole height.
  int opened_width = 0;
  int now_width = 0;
  int source_width = 0;
  // The same opening, seen on the current display.
  DisplayMove now(int height, double hz, int width = 0) const {
    DisplayMove out = *this;
    out.now_height = height;
    out.now_hz = hz;
    out.now_width = width;
    return out;
  }
};
bool display_moves_chain(Preset preset, const DisplayMove& move);
// The same for calibrated Auto: each display has its own profile, which can hold another chain where the
// level's stays the same. opened: what the chain in use was derived for; now: the card on the current
// display, with the profile Auto follows there (none: it plays the estimate).
bool calibration_moves_chain(const ChainSettings& settings, const PresetFit& opened, const Machine& now);

}  // namespace kirari::app::play
