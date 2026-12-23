// The automatic configuration: the contract is in auto_config.h; here the tier tables (working steps, caps,
// multipliers) and the chain that each preset writes.
#include "chain/plan/auto_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include "chain/plan/anime4k_choice.h"
#include "chain/plan/interp_retired.h"
#include "chain/plan/model_choice.h"
#include "chain/plan/source_fit.h"
#include "core/auto_limits.h"

namespace kirari::app::play {
namespace {

// --- Preset names ---

// In the order of Preset.
struct PresetName {
  std::string_view key;
  std::string_view label;
};
constexpr std::array<PresetName, kPresetCount> kPresets{{
    {"auto", "Auto"},
    {"economy", "Economy"},
    {"fast", "Fast"},
    {"normal", "Normal"},
    {"quality", "Quality"},
    {"ultra", "Ultra"},
    {"custom", "Custom"},
}};

// --- Tier tables ---

// The working resolutions offered by the menu, from the smallest to the largest.
constexpr std::array<int, 5> kWorkHeights{480, 540, 720, 900, 1080};

int step_of(int height) {
  const auto at = std::ranges::lower_bound(kWorkHeights, height);
  return static_cast<int>(at - kWorkHeights.begin());
}

// The step at most equal to height (the smallest if height is below): calibration rounds down, and so does
// the estimated Auto.
int step_below(int height) {
  const auto at = std::ranges::upper_bound(kWorkHeights, height);
  return std::max(0, static_cast<int>(at - kWorkHeights.begin()) - 1);
}

// The height of the image on the display, not that of the display: a 16:9 video on a 1920 × 1200 display only
// takes 1080 of its lines. Unknown width or source: the whole height.
int image_height(int display_height, int display_width, const core::SourceInfo& source) {
  if (display_height <= 0 || display_width <= 0 || source.width <= 0 || source.height <= 0)
    return display_height;
  const auto fitted =
      static_cast<int>(static_cast<std::int64_t>(display_width) * source.height / source.width);
  return std::min(display_height, fitted);
}

// The largest working resolution the tier holds. Quality and Ultra hold 1080p: the FP16 b8f64 takes 8.3 ms
// there on an RTX 4070 Ti with native CUDA, for 41.7 ms per source frame, and its calibration holds SPAN and
// RIFE 4.25 there (docs/interpolation.md).
constexpr std::array<int, kTierCount> kWorkCap{720, 540, 720, 1080, 1080};
// Resolution step relative to the display's ideal (half its height), for Light and Normal: each level works
// higher than the previous one (480p, 540p on a 1080p display). Quality and Ultra do not follow the display:
// see keeps_source.
constexpr std::array<int, kTierCount> kWorkOffset{0, -1, 0, 0, 0};
// Quality and Ultra keep the source up to 1080p on any display: downscaling a 1080p source to half the
// display throws away more than half its pixels before the network, with no measurement to justify it. On a
// display smaller than SPAN's output, libplacebo downscales.
constexpr bool keeps_source(Tier level) {
  return level == Tier::Quality || level == Tier::Ultra;
}
// Does the tier interpolate? In Auto, rife_factor is only a switch: Instant mode follows the display refresh
// rate (top_factor) and adapts to the GPU's throughput; a cap per tier (×2, ×3, ×4) bounded nothing there.
// Economy does not interpolate.
constexpr std::array<bool, kTierCount> kInterpolates{false, true, true, true, true};

// --- Chain of a tier ---

// The level's model (RIFE 4.22 lite, or 4.25 for Quality and Ultra), or in Auto the finer model that the
// machine explored when it also fits.
void use_rife(ChainSettings& out, const ChainSettings& settings, const Machine& machine,
              std::string_view model) {
  out.motion_engine = MotionEngine::Rife;
  out.rife_model = model;
  if (settings.preset == Preset::Auto && !machine.explored_rife_model.empty())
    out.rife_model = std::string(nearest_rife_model(machine.explored_rife_model));
}

// AnimeJaNai as trained instead of its Sharp1 variant, same cost; empty (the player's default model, Sharp1
// Performance): Performance. The other models stay.
std::string_view natural_variant(std::string_view model) {
  if (model.empty() || model == kDefaultSpanModel) return kSpanCatalogue[1];
  if (model == kSpanCatalogue[2]) return kSpanCatalogue[0];
  return model;
}

// The light models of the two bottom tiers, once admitted (kLightSpanInAuto): the lightest (C4F16, 16
// channels) for the weakest, C4F32 above. The bench can swap them or make them equal if it measures
// otherwise.
constexpr std::string_view kEconomySpanModel = kLightestSpanModel;
constexpr std::string_view kLightTierSpanModel = kLightSpanModel;

// The admissions that would make Economy upscale.
constexpr bool kEconomyUpscales = kLightSpanInAuto || kAnime4kInAuto;

// SPAN of the tier: nothing in Economy (except Anime4K or the light model if they are admitted), the model of
// the level above (level_span_model); the light models, if admitted, in the two bottom tiers; Anime4K, if
// admitted, in Economy before them. span_fits false (Auto without matrix units, Machine::matrices): ArtCNN
// C4F16 instead of SPAN above Economy; with DistilDRBA, it holds 50 fps on an RX 6500 (measured), where SPAN
// Balanced takes 118.9 ms per frame at 720p.
void set_span(ChainSettings& out, Tier level, int work, bool span_fits) {
  const bool economy = level == Tier::Economy;
  out.upscale = !economy || kEconomyUpscales;
  out.work_height = economy && !kEconomyUpscales ? 0 : work;
  out.model = std::string(level_span_model(level));
  // if constexpr: MSVC 14.44 refuses a constant condition under /W4 /WX (C4127).
  if constexpr (kLightSpanInAuto) {
    if (economy) out.model = std::string(kEconomySpanModel);
    if (level == Tier::Fast) out.model = std::string(kLightTierSpanModel);
  }
  if constexpr (kAnime4kInAuto) {
    if (economy) out.model = std::string(kAnime4kFast);
  }
  if (!economy && !span_fits) out.model = std::string(kLightestSpanModel);
  if (out.natural_lines) out.model = std::string(natural_variant(out.model));
}

}  // namespace

// The level's working resolution, before exploration and the source. Quality and Ultra: the source as is up
// to 1080p, on any display (keeps_source). Light and Normal: SPAN doubles, the output aims at the display
// (1080p display: 540p; 1440p and 4K: 720p), never more than the tier holds; calibration, which measures,
// goes higher when the card holds. Unknown display (0): 1080p.
int level_work_height(Tier level, int display_height) {
  const auto at = static_cast<std::size_t>(level);
  if (keeps_source(level)) return kWorkCap[at];
  const int ideal =
      std::clamp((display_height > 0 ? display_height : 1080) / 2, kWorkHeights.front(), kWorkHeights.back());
  int step = std::clamp(step_below(ideal) + kWorkOffset[at], 0, step_of(kWorkCap[at]));
  return kWorkHeights[static_cast<std::size_t>(step)];
}

namespace {

// Never above the source, which SPAN does not enlarge first; a tiny one still counts for the lowest step.
int within_source(int height, const core::SourceInfo& source) {
  return source.height > 0 ? std::min(height, std::max(source.height, kWorkHeights.front())) : height;
}

// wanted when it fits the budget itself, a source between two steps being kept whole; otherwise the highest
// step of heights that does.
template <typename Fits>
int highest_fitting(int wanted, std::span<const int> heights, const Fits& fits) {
  if (fits(wanted)) return wanted;
  int kept = heights.front();
  for (const int step : heights) {
    if (step <= wanted && fits(step)) kept = step;
  }
  return std::min(kept, wanted);
}

// The per-frame budget: SPAN runs once per source frame, and its cost follows the number of pixels (the
// height squared, at equal aspect ratio). A height held at kCalibrationFps (calibration, or the level's
// chain) no longer holds at 60 fps, where a frame only has 16.7 ms: the height goes down until its pixel rate
// stays under that of the measurement, with kRateMargin of margin. The budget is that of the height held, not
// of a lower source: it would lose lines a taller source keeps. 30 fps (NTSC 29.97) thus keeps the measured
// height: 25 % more pixels per second, which the trials' margin covers (not measured at 30 fps). This bound
// counts the whole chain held at 24 fps as SPAN's: safe, but it ignores the budget RIFE leaves when the
// source is not interpolated (span_alone_height). Unknown frame rate (0): 24 fps, nothing changes.
constexpr double kRateMargin = 1.25;
bool keeps_held_height(double fps) {
  return !(fps > kCalibrationFps * kRateMargin);
}
int height_for_rate(int held, const core::SourceInfo& source, std::span<const int> heights) {
  const int wanted = within_source(held, source);
  if (keeps_held_height(source.fps) || held <= 0) return wanted;
  const double budget = static_cast<double>(held) * static_cast<double>(held) * kCalibrationFps * kRateMargin;
  return highest_fitting(wanted, heights, [&](int height) {
    return static_cast<double>(height) * static_cast<double>(height) * source.fps <= budget;
  });
}

// --- SPAN alone, on a source that is not interpolated ---

// SPAN b8f64 (kQualitySpanModel, the heaviest of the levels) at 1088 × 1920 on the RTX 4070 Ti, during
// playback, driver 620.85.02 (docs/engines.md). The default model of the Fast and Normal levels (b5f48) is
// lighter: these times bound it from above.
constexpr double kReferenceSpanMsCuda = 8.3;
constexpr double kReferenceSpanMsVulkan = 15.4;
constexpr double kReferenceSpanHeight = 1088.0;
// The smallest throughput of each level against the RTX 4070 Ti (data/gpu_tiers.toml: Fast from 0.2 times,
// Normal 0.4, Quality 0.7, Ultra 1.2). Economy runs no SPAN.
constexpr std::array<double, kTierCount> kLevelSpeed{0.0, 0.2, 0.4, 0.7, 1.2};

// The height of a source that the chain does not interpolate (source_fit.h: not an anime frame rate): SPAN
// is then the whole network cost, and the level's budget at 24 fps (SPAN and RIFE) no longer applies. A
// height is held when SPAN's deduced time, the reference card's on this engine scaled by the pixels and
// divided by the level's smallest throughput, fits the frame with kRateMargin. A card ranked by its CUDA
// throughput that plays under Vulkan already has its tier lowered for Vulkan (estimate_for_engine): its level
// is divided into the CUDA time, the Vulkan penalty counted once. Deduced, not measured at 50 or 60 fps: nsys
// on the RTX 4070 Ti settles it, SPAN's time per frame against 16.7 ms on a 1080p59.94 clip. `kirari
// --data-dir=FOLDER` plays the chain FOLDER asks for: `[video] preset = "quality"` in its play.toml, then
// "cuda" and "vulkan" in turn as `upscale` of `[engines.preferred]` in its settings.toml. Without matrix
// units (ArtCNN in Auto) nothing is measured: height_for_rate.
int span_alone_height(int held, const core::SourceInfo& source, Tier level, const Machine& machine,
                      std::span<const int> heights) {
  const int wanted = within_source(held, source);
  const double speed = kLevelSpeed[static_cast<std::size_t>(level)];
  if (keeps_held_height(source.fps) || held <= 0 || speed <= 0.0) return wanted;
  const double reference_ms =
      machine.on_cuda || machine.cuda_ranked ? kReferenceSpanMsCuda : kReferenceSpanMsVulkan;
  const double frame_ms = 1000.0 / source.fps;
  const int alone = highest_fitting(wanted, heights, [&](int height) {
    const double scale = static_cast<double>(height) / kReferenceSpanHeight;
    return reference_ms * scale * scale / speed * kRateMargin <= frame_ms;
  });
  return std::max(alone, height_for_rate(held, source, heights));
}

// The multiplier the refresh rate asks for, rounded with 1 % tolerance: 59.94 Hz on a 30 fps source counts as
// ×2, not ×1. Bounded to ×10 (core::kAutoMaxStep, the bound of validate): in Auto it is only a switch
// (top_factor takes auto_ceiling), but ×11 and more, from a 264 Hz display (280, 360, 500 Hz) or for a source
// at 15 fps or less, made the settings be refused at opening and the player quit.
int wanted_factor(double display_hz, double fps) {
  return std::min(static_cast<int>(std::floor((display_hz / fps) + 0.01)), core::kAutoMaxStep);
}

// The height a calibration held at kCalibrationFps, for this source: a source the chain interpolates goes
// down with its frame rate (height_for_rate); one it does not interpolate only pays SPAN, under the same rule
// as the estimate (span_alone_height), never above the measured height nor the source. One rule, calibrated
// or not: a calibration no longer lowers a 59.94 fps source below the estimate.
int calibrated_height(int height, const core::SourceInfo& source, Tier level, const Machine& machine) {
  if (!anime_rate(source.fps) && machine.matrices)
    return span_alone_height(height, source, level, machine, kCalibrationHeights);
  return height_for_rate(height, source, kCalibrationHeights);
}

// --- Calibrated Auto ---

// Calibrated Auto: the measured chain (SPAN, its height, its model in FP16; RIFE in Instant mode or nothing,
// with the measured model), adapted to the source like the rest of Auto. SPAN in FP16.
void follow_calibration(ChainSettings& out, const CalibratedChain& cal, const core::SourceInfo& source,
                        Tier level, const Machine& machine) {
  out.upscale = cal.span;
  // Without SPAN, calibration measured the chain at the size of the source (candidate_settings): the level's
  // height would downscale the source without upscaling it back, an image loss neither measured nor
  // announced.
  if (!cal.span) out.work_height = 0;
  // The measurement holds at kCalibrationFps: a faster source goes down accordingly.
  if (cal.span && cal.height > 0) out.work_height = calibrated_height(cal.height, source, level, machine);
  out.model = cal.span_model;
  // The natural line art applies here too: the AnimeJaNai variant as trained has the same cost as the
  // measured Sharp1.
  if (out.natural_lines) out.model = std::string(natural_variant(out.model));
  out.span_precision = PrecisionTier::Balanced;
  out.motion_engine = MotionEngine::Rife;
  // An old calibration can name a retired model: the closest one in the menu.
  out.rife_model =
      cal.rife_model.empty() ? std::string(kLightRifeModel) : std::string(nearest_rife_model(cal.rife_model));
  if (!cal.rife) {
    out.rife_auto = false;
    out.rife_factor = 0;
  }
}

}  // namespace

// A calibration gives the chain the user wants now only if it measured every stage wanted: a stage ticked
// again since plays the estimate until the user calibrates again (bounded_estimate). A calibration that
// wanted RIFE and did not hold it still measured it: followed, without RIFE. SPAN wanted alone under a
// calibration that kept RIFE alone was never measured alone (RIFE alone ranks first): the estimate too.
// Stabilization turned on since is no reason to leave it: its bounds can only be too high, and the
// Calibration section says the profile was measured with other choices.
bool covers(const CalibratedChain& cal, const ChainSettings& wanted) {
  if ((wanted.auto_sharper && !cal.tried_span) || (wanted.auto_smoother && !cal.tried_rife)) return false;
  return !(wanted.auto_sharper && !wanted.auto_smoother && !cal.span && cal.rife);
}

namespace {

// The estimate under a calibration that does not give the chain wanted: never above what it proved. SPAN no
// taller than the height it held (adding RIFE can only lower it), off when it was measured and nothing held,
// not even SPAN alone (the search's last resort); RIFE off when it was measured and held nowhere.
void bounded_estimate(ChainSettings& out, const CalibratedChain& cal, const core::SourceInfo& source,
                      Tier level, const Machine& machine) {
  if (cal.tried_span && !cal.span && !cal.rife) {
    out.upscale = false;
    out.work_height = 0;
  }
  if (cal.span && cal.height > 0 && out.work_height > 0)
    out.work_height = std::min(out.work_height, calibrated_height(cal.height, source, level, machine));
  if (cal.tried_rife && !cal.rife) {
    out.rife_auto = false;
    out.rife_factor = 0;
  }
}

// The stages the user unticked stay off in Auto, before a calibration as after one (a calibration bounded by
// the same tastes already leaves them off). Without SPAN the source plays at its own size, as calibration
// measures it.
void keep_wished(ChainSettings& out) {
  if (!out.auto_sharper) {
    out.upscale = false;
    out.work_height = 0;
  }
  if (!out.auto_smoother) {
    out.rife_auto = false;
    out.rife_factor = 0;
  }
}

}  // namespace

// --- Level models and names ---

std::string_view level_span_model(Tier level) {
  return keeps_source(level) ? kQualitySpanModel : std::string_view{};
}
std::string_view level_rife_model(Tier level) {
  return keeps_source(level) ? kQualityRifeModel : kLightRifeModel;
}

std::string_view key(Preset preset) {
  return kPresets[static_cast<std::size_t>(preset)].key;
}
std::string_view label_key(Preset preset) {
  return kPresets[static_cast<std::size_t>(preset)].label;
}

// --- Applied preset ---

std::optional<Tier> chain_level(Preset preset, Tier detected) {
  switch (preset) {
    case Preset::Auto:
      return detected;
    case Preset::Economy:
      return Tier::Economy;
    case Preset::Fast:
      return Tier::Fast;
    case Preset::Normal:
      return Tier::Normal;
    case Preset::Quality:
      return Tier::Quality;
    case Preset::Ultra:
      return Tier::Ultra;
    case Preset::Custom:
      return std::nullopt;
  }
  return std::nullopt;
}

namespace {

// The level's work height for this display and this source, raised to what exploration found the machine
// holds. The level's budget holds at 24 fps: a faster source goes down accordingly; a source the chain does
// not interpolate only pays SPAN (span_alone_height).
int preset_work_height(const ChainSettings& settings, const Machine& machine, const core::SourceInfo& source,
                       Tier level, bool matrix_span) {
  int work = level_work_height(level, image_height(machine.display_height, machine.display_width, source));
  if (settings.preset == Preset::Auto && machine.explored_work_height > 0)
    work = std::max(work, machine.explored_work_height);
  return !anime_rate(source.fps) && matrix_span
             ? span_alone_height(work, source, level, machine, kWorkHeights)
             : height_for_rate(work, source, kWorkHeights);
}

}  // namespace

ChainSettings apply_preset(const ChainSettings& settings, const Machine& machine,
                           const core::SourceInfo& source) {
  std::optional<Tier> level = chain_level(settings.preset, machine.tier);
  if (!level) return settings;
  // A card estimated as Economy that calibration saw holding SPAN, or RIFE in the chain wanted, follows the
  // measurement, not the estimate: Economy would turn off the interpolation follow_calibration keeps.
  if (settings.preset == Preset::Auto && machine.calibrated && *level == Tier::Economy &&
      (machine.calibrated->span || (machine.calibrated->rife && covers(*machine.calibrated, settings))))
    level = Tier::Fast;
  const auto at = static_cast<std::size_t>(*level);
  ChainSettings out = settings;
  const double display_hz = machine.display_hz > 0.0 ? machine.display_hz : 60.0;

  const bool matrix_span = settings.preset != Preset::Auto || machine.matrices;
  const int work = preset_work_height(settings, machine, source, *level, matrix_span);

  // Economy tier: neither downscale nor upscale, the chain is the source as is (a 4K source stays 4K, 0
  // downscales nothing).
  set_span(out, *level, work, matrix_span);
  // SPAN downscales then upscales back: calibration measures this way (candidate_settings), and without this
  // setting a source taller than the step would pass as is, without SPAN, under a preset that announces it.
  out.restore_lines = true;
  out.downscale = Downscale::Hermite;  // sharp on lines, without ringing, four points like Mitchell
  out.span_order = SpanOrder::Auto;

  // Interpolation: multiplier in Auto; a source already at the display rate is not interpolated, nor one
  // outside the anime frame rates (source_fit.h): the plan follows the source, without asking for an
  // interpolation the chain would turn off with a notice at each opening.
  const double fps = source.fps > 0.0 ? source.fps : 24.0;
  const int factor = kInterpolates[at] && anime_rate(source.fps) ? wanted_factor(display_hz, fps) : 0;
  out.rife_auto = factor >= 2;
  out.rife_factor = factor >= 2 ? factor : 0;
  out.rife_factor_den = 1;
  out.keep_poses = true;  // measured A/B (4070 Ti, ×3): holds better, equivalent quality
  out.span_precision = PrecisionTier::Balanced;
  out.rife_model.clear();
  switch (*level) {
    case Tier::Economy:
      out.rife_factor = 0;
      out.rife_auto = false;
      break;
    case Tier::Fast:
    case Tier::Normal:
      use_rife(out, settings, machine, level_rife_model(*level));
      break;
    case Tier::Quality:
    case Tier::Ultra:
      // DistilDRBA enters when its quality gate is passed (kDistilDrbaInAuto).
      if constexpr (kDistilDrbaInAuto) {
        out.motion_engine = MotionEngine::DistilDrba;
      } else {
        use_rife(out, settings, machine, level_rife_model(*level));
      }
      break;
  }
  // Calibrated Auto: the measured chain, adapted to the source and frame rate of this video
  // (follow_calibration).
  if (settings.preset == Preset::Auto && machine.calibrated) {
    if (covers(*machine.calibrated, settings))
      follow_calibration(out, *machine.calibrated, source, *level, machine);
    else
      bounded_estimate(out, *machine.calibrated, source, *level, machine);
  }
  if (settings.preset == Preset::Auto) keep_wished(out);
  return out;
}

bool display_shows_motion(double display_hz, double fps) {
  return display_hz <= 0.0 || fps <= 0.0 || wanted_factor(display_hz, fps) >= 2;
}

bool auto_plays_source(const Machine& machine) {
  const bool held = machine.calibrated && (machine.calibrated->span || machine.calibrated->rife);
  return machine.tier == Tier::Economy && !kEconomyUpscales && !held;
}

ChainSettings without_source_fit(const ChainSettings& settings, const PresetFit& fit) {
  ChainSettings asked = settings;
  if (asked.preset == Preset::Custom) asked.preset = fit.preset;
  const ChainSettings fitted = apply_preset(asked, fit.machine, fit.source);
  const ChainSettings typical = apply_preset(asked, fit.machine, kTypicalSource);
  ChainSettings out = settings;
  if (out.work_height == fitted.work_height) out.work_height = typical.work_height;
  if (out.rife_auto == fitted.rife_auto && factor_of(out) == factor_of(fitted)) {
    out.rife_auto = typical.rife_auto;
    out.rife_factor = typical.rife_factor;
    out.rife_factor_den = typical.rife_factor_den;
  }
  return out;
}

// --- Switch to Custom and display change ---

namespace {

// The advanced motion settings that the Custom tooltip promises to follow.
bool motion_options_differ(const ChainSettings& a, const ChainSettings& b) {
  return a.keep_poses != b.keep_poses || a.rife_model != b.rife_model || a.motion_engine != b.motion_engine ||
         a.rife_fused != b.rife_fused || a.drba_fused != b.drba_fused ||
         a.smooth_drawings != b.smooth_drawings || a.cubic_warp != b.cubic_warp ||
         a.strong_middle != b.strong_middle;
}

}  // namespace

// The FPS limit (auto_cap) is not compared: apply_preset keeps it, so lowering it on a laptop leaves Auto
// adapting the chain to each video instead of freezing it in Custom.
bool preset_chain_differs(const ChainSettings& a, const ChainSettings& b) {
  return a.upscale != b.upscale || a.work_height != b.work_height || a.downscale != b.downscale ||
         a.model != b.model || a.span_order != b.span_order || a.rife_auto != b.rife_auto ||
         a.rife_factor != b.rife_factor || a.rife_factor_den != b.rife_factor_den ||
         a.span_precision != b.span_precision || a.restore_lines != b.restore_lines ||
         motion_options_differ(a, b);
}

Preset preset_after_edit(const ChainSettings& before, const ChainSettings& after) {
  if (after.preset == Preset::Custom || after.preset != before.preset) return after.preset;
  const bool tastes =
      after.auto_sharper != before.auto_sharper || after.auto_smoother != before.auto_smoother;
  if (after.preset == Preset::Auto && tastes) return after.preset;
  return preset_chain_differs(before, after) ? Preset::Custom : after.preset;
}

bool display_moves_chain(Preset preset, const DisplayMove& move) {
  if (preset == Preset::Custom) return false;
  // Another display only reopens if the level's working height changes, computed like apply_preset from the
  // height the image takes there (its width and the source's shape, when known). Without the exploration,
  // the comparison stays cautious: it can reopen for nothing.
  if (move.opened_height > 0 && move.now_height > 0 &&
      (move.opened_height != move.now_height || move.opened_width != move.now_width)) {
    const std::optional<Tier> level = chain_level(preset, move.level);
    if (!level) return false;
    const core::SourceInfo source{.width = move.source_width, .height = move.source_height};
    const auto work = [&](int display_height, int display_width) {
      const int height = level_work_height(*level, image_height(display_height, display_width, source));
      return move.source_height > 0 ? std::min(height, std::max(move.source_height, kWorkHeights.front()))
                                    : height;
    };
    if (work(move.opened_height, move.opened_width) != work(move.now_height, move.now_width)) return true;
  }
  if (move.opened_hz <= 0.0 || move.now_hz <= 0.0 || move.source_fps <= 0.0) return false;
  // Only the move from ×1 to ×2 or more changes the chain: beyond that, Auto follows the display without
  // reopening. A level that does not interpolate, or a source outside the anime frame rates, never
  // interpolates: apply_preset gives the same chain on both displays.
  const std::optional<Tier> level = chain_level(preset, move.level);
  if (!level || !kInterpolates[static_cast<std::size_t>(*level)] || !anime_rate(move.source_fps))
    return false;
  return (wanted_factor(move.opened_hz, move.source_fps) >= 2) !=
         (wanted_factor(move.now_hz, move.source_fps) >= 2);
}

bool calibration_moves_chain(const ChainSettings& settings, const PresetFit& opened, const Machine& now) {
  if (settings.preset != Preset::Auto || opened.machine.calibrated == now.calibrated) return false;
  if (now.display_height <= 0 || now.display_hz <= 0.0) return false;
  ChainSettings before = apply_preset(settings, opened.machine, opened.source);
  const ChainSettings after = apply_preset(settings, now, opened.source);
  // From ×2 up, Auto follows the refresh rate without reopening (display_moves_chain).
  if (before.rife_auto && after.rife_auto) before.rife_factor = after.rife_factor;
  return preset_chain_differs(before, after);
}

}  // namespace kirari::app::play
