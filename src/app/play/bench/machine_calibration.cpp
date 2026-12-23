// The machine's calibration: search, verdict, file and runs; the contract is in machine_calibration.h.
#include "app/play/bench/machine_calibration.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <sstream>
#include <system_error>
#include <utility>
#include <vector>

#include <SDL3/SDL_power.h>

#include "app/play/i18n/i18n.h"
#include "app/play/screen/host_facts.h"
#include "app/play/settings/data_dirs.h"
#include "chain/plan/model_choice.h"
#include "core/log.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "media/bench_clip.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

namespace kirari::app::play {

// --- Search helpers ---

namespace {

const CandidateTrial* find(const std::vector<CandidateTrial>& tried, const ChainCandidate& chain) {
  const auto it = std::ranges::find(tried, chain, &CandidateTrial::chain);
  return it == tried.end() ? nullptr : &*it;
}

// A SPAN family (alone or with RIFE) from the step at most equal to start_height (the lowest if 0): up as
// long as it holds, down as long as it does not. The next step to play, or nothing once the family's highest
// step that holds is known (top: that step, 0 if none holds).
std::optional<int> climb(const std::vector<CandidateTrial>& tried, ChainCandidate family, int start_height,
                         int& top) {
  const std::vector<int> heavy_first = calibration_heights();
  const std::vector<int> light_first(heavy_first.rbegin(), heavy_first.rend());
  std::size_t start = 0;
  for (std::size_t i = 0; i < light_first.size(); ++i)
    if (light_first[i] <= start_height) start = i;
  top = 0;
  const auto at = [&](std::size_t i) {
    family.height = light_first[i];
    return find(tried, family);
  };
  const CandidateTrial* first = at(start);
  if (first == nullptr) return light_first[start];
  if (first->holds) {
    top = light_first[start];
    for (std::size_t i = start + 1; i < light_first.size(); ++i) {
      const CandidateTrial* trial = at(i);
      if (trial == nullptr) return light_first[i];
      if (!trial->holds) break;
      top = light_first[i];
    }
    return std::nullopt;
  }
  for (std::size_t i = start; i-- > 0;) {
    const CandidateTrial* trial = at(i);
    if (trial == nullptr) return light_first[i];
    if (trial->holds) {
      top = light_first[i];
      break;
    }
  }
  return std::nullopt;
}

constexpr ChainCandidate kRifeOnly{.span = false, .rife = true, .height = 0};
constexpr ChainCandidate kFinerRifeOnly{.span = false, .rife = true, .height = 0, .finer = true};

bool holds_in(const std::vector<CandidateTrial>& tried, const ChainCandidate& chain) {
  const CandidateTrial* trial = find(tried, chain);
  return trial != nullptr && trial->holds;
}

// A family that holds at the highest step (top) tries the Quality models there, once.
std::optional<ChainCandidate> finer_step(const std::vector<CandidateTrial>& tried, ChainCandidate family,
                                         int top) {
  if (top != calibration_heights().front()) return std::nullopt;
  family.height = top;
  family.finer = true;
  return find(tried, family) == nullptr ? std::optional(family) : std::nullopt;
}

// The measured heights hold at the sequence's frame rate (auto_config.cpp, height_for_rate).
static_assert(media::BenchClipSpec{}.fps == kCalibrationFps);

}  // namespace

// --- Bar, duration and rerun ---

bool needs_second_run(const CandidateTrial& trial) {
  if (!trial.holds) return true;
  // Barely: more than half the allowed losses, or a mean frame rate under 97 % of the target. The losses are
  // counted at the verdict's scale, per target frame: per presentation, the threshold (1 %) would exceed the
  // verdict's (0.5 % of the frames, 0.2 % of the presentations at 24 fps on 60 Hz) and the rerun would never
  // happen.
  const bool lossy = trial.lost_per_image >= 0.0 ? trial.lost_per_image > 0.5 * kMaxLossPerImage
                                                 : trial.lost_percent > 50.0 * kMaxLossRate;
  const bool slow = trial.target_fps > 0.0 && trial.fps > 0.0 && trial.fps < 0.97 * trial.target_fps;
  return lossy || slow;
}

bool clearly_short(const BenchReading& reading, double target_fps) {
  // A cold start's stall lengthens the mean interval, hardly the median: the faster of the two decides, so
  // that a run held back only by its start keeps its replay.
  BenchReading steady = reading;
  steady.interval_mean_us = reading.interval_median_us > 0
                                ? std::min(reading.interval_mean_us, reading.interval_median_us)
                                : reading.interval_mean_us;
  if (steady.interval_mean_us <= 0) steady.interval_mean_us = reading.interval_median_us;
  const double fps = credited_fps(steady);
  return fps > 0.0 && target_fps > 0.0 && fps < kClearMissShare * target_fps;
}

// --- Verdict of a run ---

double credited_fps(const BenchReading& reading) {
  if (reading.interval_mean_us <= 0) return 0.0;
  const double fps = 1e6 / static_cast<double>(reading.interval_mean_us);
  if (reading.new_frames <= 0) return fps;
  return fps * static_cast<double>(reading.new_frames + reading.uninterpolated) /
         static_cast<double>(reading.new_frames);
}

double trial_target_fps(const ChainCandidate& chain, std::int64_t period_us) {
  const auto source = static_cast<double>(media::BenchClipSpec{}.fps);
  if (!chain.rife) return source;
  if (period_us <= 0) return 2.0 * source;
  return std::clamp(1e6 / static_cast<double>(period_us), source, 2.0 * source);
}

namespace {

// The frames lost or missed per target frame during the run: its duration at target_fps. The player presents
// on demand (session.cpp: nothing new, no presentation), so presentations × period is only the duration when
// it presents at each vsync; the new frames × their mean interval is the duration otherwise. The longer of
// the two is the run's.
double loss_per_image(const BenchReading& reading, double target_fps) {
  const std::int64_t period = reading.run.period_us > 0 ? reading.run.period_us : 16'667;
  const double presented_us = static_cast<double>(reading.run.presents) * static_cast<double>(period);
  const double framed_us = static_cast<double>(reading.new_frames) *
                           static_cast<double>(std::max<std::int64_t>(reading.interval_mean_us, 0));
  const double images = std::max(presented_us, framed_us) * 1e-6 * std::max(target_fps, 1.0);
  const auto lost = static_cast<double>(lost_frames(reading.run));
  return images > 0.0 ? lost / images : 1.0;
}

}  // namespace

bool trial_holds(const ChainCandidate& chain, const BenchReading& reading, double target_fps) {
  if (!holds(reading.run)) return false;
  if (loss_per_image(reading, target_fps) > kMaxLossPerImage) return false;
  return !chain.rife || credited_fps(reading) >= kMinRifeShare * target_fps;
}

// --- Searching the chains ---

std::vector<int> calibration_heights() {
  return {kCalibrationHeights.rbegin(), kCalibrationHeights.rend()};
}

CalibrationModels calibration_models(Tier tier, bool matrices) {
  return {.span = std::string(matrices ? level_span_model(tier) : kLightestSpanModel),
          .rife = std::string(level_rife_model(tier))};
}

CalibrationModels finer_models(bool matrices) {
  return calibration_models(Tier::Quality, matrices);
}

bool moves_up(const CalibrationModels& models, const CalibrationModels& finer, const CalibrationWish& wish) {
  return (wish.span && models.span != finer.span) || (wish.rife && models.rife != finer.rife);
}

int calibration_start_height(Tier tier, int display_height) {
  // The height that the estimated Auto of this level plays on this screen (auto_config.cpp), on the
  // calibration's steps; Economy, which plays no SPAN, from the lowest step.
  if (tier == Tier::Economy) return kCalibrationHeights[0];
  const int level = level_work_height(tier, display_height);
  int start = kCalibrationHeights.front();
  for (const int step : kCalibrationHeights)
    if (step <= level) start = step;
  return start;
}

std::optional<ChainCandidate> next_candidate(const std::vector<CandidateTrial>& tried, int start_height,
                                             bool try_finer) {
  // 1. The chain the user wants, SPAN + RIFE, from the estimated level's step.
  int both_top = 0;
  if (const auto height = climb(tried, ChainCandidate{.span = true, .rife = true}, start_height, both_top))
    return ChainCandidate{.span = true, .rife = true, .height = *height};
  // 2. It holds at the highest step: the Quality models are tried there.
  if (both_top > 0)
    return try_finer ? finer_step(tried, ChainCandidate{.span = true, .rife = true}, both_top) : std::nullopt;
  // 3. SPAN + RIFE holds nowhere: RIFE alone (SPAN off), the smoothness fallback; SPAN alone only if RIFE
  //    alone does not hold either (best_candidate prefers RIFE alone).
  const CandidateTrial* rife = find(tried, kRifeOnly);
  if (rife == nullptr) return kRifeOnly;
  if (rife->holds) return std::nullopt;
  int span_top = 0;
  if (const auto height = climb(tried, ChainCandidate{.span = true, .rife = false}, start_height, span_top))
    return ChainCandidate{.span = true, .rife = false, .height = *height};
  return std::nullopt;
}

ChainCandidate best_candidate(const std::vector<CandidateTrial>& tried) {
  // Smoothness first: the highest step where SPAN and RIFE hold together, even lower than a SPAN alone;
  // otherwise RIFE alone if it holds; SPAN alone last. A whole rank (step, then RIFE) rather than a
  // std::optional compared field by field: MSVC 14.51 at /O2 loses the tie-break by RIFE at equal step
  // (calibration test, under Windows).
  const bool rife_holds = holds_in(tried, kRifeOnly);
  const CandidateTrial* best = nullptr;
  int best_rank = -1;
  for (const CandidateTrial& trial : tried) {
    if (!trial.holds || !trial.chain.span) continue;
    if (!trial.chain.rife && rife_holds) continue;
    // At equal step, the Quality models come before the level's.
    const int rank =
        (trial.chain.height * 2) + (trial.chain.finer ? 1 : 0) + (trial.chain.rife ? 100'000 : 0);
    if (rank > best_rank) {
      best_rank = rank;
      best = &trial;
    }
  }
  if (best != nullptr) return best->chain;
  if (rife_holds) return holds_in(tried, kFinerRifeOnly) ? kFinerRifeOnly : kRifeOnly;
  return ChainCandidate{.span = false, .rife = false, .height = 0};
}

std::optional<ChainCandidate> next_wished(const std::vector<CandidateTrial>& tried, int start_height,
                                          bool try_finer, const CalibrationWish& wish) {
  if (!wish.span) {
    if (!wish.rife) return std::nullopt;
    if (find(tried, kRifeOnly) == nullptr) return kRifeOnly;
    if (try_finer && holds_in(tried, kRifeOnly) && find(tried, kFinerRifeOnly) == nullptr)
      return kFinerRifeOnly;
    return std::nullopt;
  }
  if (!wish.rife) {
    constexpr ChainCandidate kSpanOnly{.span = true, .rife = false};
    int top = 0;
    if (const auto height = climb(tried, kSpanOnly, start_height, top))
      return ChainCandidate{.span = true, .rife = false, .height = *height};
    return try_finer ? finer_step(tried, kSpanOnly, top) : std::nullopt;
  }
  return next_candidate(tried, start_height, try_finer);
}

ChainCandidate best_wished(const std::vector<CandidateTrial>& tried, const CalibrationWish& wish) {
  std::vector<CandidateTrial> kept;
  for (const CandidateTrial& trial : tried)
    if ((wish.span || !trial.chain.span) && (wish.rife || !trial.chain.rife)) kept.push_back(trial);
  return best_candidate(kept);
}

// --- A chain's label and settings ---

namespace {

// A chain's weight, in the order best_candidate prefers it: the step, RIFE counting more than anything.
int weight(const ChainCandidate& chain) {
  // The Quality models (finer) just above the same step.
  return (chain.span ? chain.height * 2 : 0) + (chain.finer ? 1 : 0) + (chain.rife ? 100'000 : 0);
}

}  // namespace

namespace {

// What the kept chain gives up against the full chain: SPAN, its height, interpolation, and the lighter
// models it plays: ArtCNN C4F16 in place of SPAN on a card without matrix units, or the level's lighter
// models kept because the Quality ones did not hold (or were not tried), a trade-off for speed said as such.
// A stage the user did not want (absent from every trial, tried_stages) was not given up for speed.
std::vector<std::string> lowered_parts(const MachineCalibration& calibration) {
  const ChainCandidate& chain = calibration.chosen;
  const CalibrationWish wanted = tried_stages(calibration);
  const int top = calibration_heights().front();
  std::vector<std::string> lowered;
  if (!chain.span && wanted.span)
    lowered.emplace_back(i18n::tr("SPAN off"));
  else if (chain.span && chain.height < top)
    lowered.push_back(i18n::tr_format("working resolution {}p instead of {}p", chain.height, top));
  if (!chain.rife && wanted.rife && !calibration.motion_unseen)
    lowered.emplace_back(i18n::tr("no interpolation"));
  const bool artcnn = chain.span && calibration.models.span == kLightestSpanModel;
  if (artcnn) lowered.emplace_back(i18n::tr("ArtCNN C4F16 instead of SPAN (no matrix units)"));
  if (chain.finer) return lowered;
  // The default SPAN, Performance (b5f48).
  const bool light_span = chain.span && calibration.models.span.empty();
  const bool light_rife = chain.rife && calibration.models.rife != kQualityRifeModel;
  if (light_span && light_rife)
    lowered.emplace_back(i18n::tr("lighter models (SPAN Performance, RIFE 4.22 lite)"));
  else if (light_span)
    lowered.emplace_back(i18n::tr("lighter SPAN model (Performance)"));
  else if (light_rife)
    lowered.emplace_back(i18n::tr("lighter interpolation model (RIFE 4.22 lite)"));
  return lowered;
}

// The real reason the next heavier chain failed, on the verdict's scale: its losses per target frame, a
// frame rate short of its target (Fast mode lowered RIFE's factor for lack of time, without losing a frame),
// or neither: its frames came too late on screen. A file without lost_per_image: the losses per
// presentation, the closest figure it has.
std::string heavier_reason(const CandidateTrial& heavier) {
  if (!heavier.unplayed.empty())
    return i18n::tr("The next heavier setting could not run in full in this test.");
  const double lost = heavier.lost_per_image >= 0.0 ? heavier.lost_per_image : heavier.lost_percent / 100.0;
  if (lost > kMaxLossPerImage)
    return i18n::tr_format("The next heavier setting lost {:.1f} % of its frames in this test.",
                           100.0 * lost);
  if (heavier.chain.rife && heavier.target_fps > 0.0 && heavier.fps < kMinRifeShare * heavier.target_fps)
    return i18n::tr_format(
        "The next heavier setting reached {:.1f} of {:.0f} frames per second in this test.", heavier.fps,
        heavier.target_fps);
  return i18n::tr("The next heavier setting showed its frames too late in this test.");
}

}  // namespace

std::string calibration_notice(const MachineCalibration& calibration) {
  const ChainCandidate& chain = calibration.chosen;
  const CandidateTrial* kept = nullptr;
  const CandidateTrial* heavier = nullptr;  // the lightest of the heavier runs that did not hold
  for (const CandidateTrial& trial : calibration.tried) {
    if (trial.chain == chain && trial.holds) kept = &trial;
    if (!trial.holds && trial.lost_percent >= 0.0 && weight(trial.chain) > weight(chain) &&
        (heavier == nullptr || weight(trial.chain) < weight(heavier->chain)))
      heavier = &trial;
  }
  if (kept == nullptr)
    return i18n::tr_format("Calibration done: no setting held the target, the lightest is kept ({}).",
                           describe(chain));
  const std::vector<std::string> lowered = lowered_parts(calibration);
  std::string out;
  if (lowered.empty()) {
    out = i18n::tr_format("Calibration done: full quality kept, {:.1f} of {:.0f} frames per second measured.",
                          kept->fps, kept->target_fps);
  } else {
    std::string what;
    for (const std::string& part : lowered) what += (what.empty() ? "" : ", ") + part;
    out = i18n::tr_format("Calibration done: {} to hold {:.1f} of {:.0f} frames per second.", what, kept->fps,
                          kept->target_fps);
  }
  if (heavier != nullptr) out += " " + heavier_reason(*heavier);
  return out;
}

PlaySettings candidate_settings(const ChainCandidate& chain, PlaySettings base,
                                const CalibrationModels& models) {
  base.preset = Preset::Custom;
  base.upscale = chain.span;
  base.restore_lines = true;
  base.model = models.span;
  base.span_precision = PrecisionTier::Balanced;  // what Auto will play (auto_config.cpp)
  base.span_order = SpanOrder::Auto;
  base.work_height = chain.span ? chain.height : 0;
  base.downscale = Downscale::Hermite;
  base.motion_engine = MotionEngine::Rife;
  base.rife_model = models.rife.empty() ? std::string(kLightRifeModel) : models.rife;
  base.rife_auto = chain.rife;
  base.rife_factor = chain.rife ? 2 : 0;
  base.rife_factor_den = 1;
  base.keep_poses = true;
  return base;
}

PlaySettings trial_settings(const ChainCandidate& chain, PlaySettings base, const CalibrationModels& models) {
  base.auto_cap = 0;
  return candidate_settings(chain, std::move(base), models);
}

std::string describe(const ChainCandidate& chain) {
  std::string out = chain.span ? std::format("{}p · SPAN", chain.height) : std::string(i18n::tr("SPAN off"));
  out += chain.rife ? i18n::tr(" · RIFE (auto Instant)") : i18n::tr(" · no interpolation");
  if (chain.finer) out += i18n::tr(" · Quality models");
  return out;
}

// --- calibration.toml ---

std::string format_calibration(const MachineCalibration& c) {
  toml::table root;
  root.insert("version", static_cast<std::int64_t>(c.version));
  root.insert("gpu", c.gpu);
  root.insert("date", c.date);
  root.insert("display_height", static_cast<std::int64_t>(c.display_height));
  root.insert("span_model", c.models.span);
  root.insert("rife_model", c.models.rife);
  root.insert("engine", c.engine);
  if (!c.requested_engine.empty()) root.insert("requested_engine", c.requested_engine);
  root.insert("driver", c.driver);
  root.insert("on_battery", c.on_battery);
  if (c.display_hz > 0.0) root.insert("display_hz", c.display_hz);
  if (c.steady) root.insert("temporal_fix", *c.steady);
  if (c.steady.value_or(false)) root.insert("temporal_fix_full", c.steady_full);
  root.insert("kernel_check", c.kernel_check);
  root.insert("speed_before_precision", c.fast_precision);  // the name play.toml gives it
  if (c.motion_unseen) root.insert("motion_unseen", true);
  const auto chain_table = [](const ChainCandidate& chain) {
    toml::table t;
    t.insert("span", chain.span);
    t.insert("rife", chain.rife);
    t.insert("height", static_cast<std::int64_t>(chain.height));
    if (chain.finer) t.insert("finer", true);
    return t;
  };
  root.insert("chosen", chain_table(c.chosen));
  toml::array trials;
  for (const CandidateTrial& trial : c.tried) {
    toml::table t = chain_table(trial.chain);
    t.insert("holds", trial.holds);
    t.insert("lost_percent", trial.lost_percent);
    t.insert("fps", trial.fps);
    t.insert("low_fps", trial.low_fps);
    t.insert("target_fps", trial.target_fps);
    if (trial.lost_per_image >= 0.0) t.insert("lost_per_image", trial.lost_per_image);
    if (!trial.engine.empty()) t.insert("engine", trial.engine);
    if (!trial.unplayed.empty()) t.insert("unplayed", trial.unplayed);
    trials.push_back(std::move(t));
  }
  root.insert("trials", std::move(trials));
  std::ostringstream out;
  out << root << '\n';
  return out.str();
}

std::expected<MachineCalibration, Refusal> parse_calibration(std::string_view text) {
  toml::parse_result parsed = toml::parse(text);
  if (!parsed)
    return std::unexpected(Refusal{RefusalCode::ProfileUnreadable,
                                   std::format("calibration.toml: {}", parsed.error().description())});
  const toml::table& root = parsed.table();
  const auto chain_of = [](const toml::table& t) {
    const auto height = t["height"].value_or(std::int64_t{0});
    return ChainCandidate{.span = t["span"].value_or(false),
                          .rife = t["rife"].value_or(false),
                          .height = static_cast<int>(std::clamp<std::int64_t>(height, 0, 4320)),
                          .finer = t["finer"].value_or(false)};
  };
  MachineCalibration out;
  out.gpu = root["gpu"].value_or(std::string());
  out.date = root["date"].value_or(std::string());
  const std::int64_t display_height = root["display_height"].value_or(std::int64_t{0});
  if (display_height < 0 || display_height > 4320)
    return std::unexpected(
        Refusal{RefusalCode::ProfileUnreadable, "calibration.toml: display_height outside 0 to 4320"});
  out.display_height = static_cast<int>(display_height);
  // Without a version: a file from before it (1). "span_fp8" from version-1 files is ignored.
  out.version =
      static_cast<int>(std::clamp<std::int64_t>(root["version"].value_or(std::int64_t{1}), 1, 1000));
  out.models = {.span = root["span_model"].value_or(std::string()),
                .rife = root["rife_model"].value_or(std::string())};
  out.engine = root["engine"].value_or(std::string());
  out.requested_engine = root["requested_engine"].value_or(std::string());  // absent from older files
  out.driver = root["driver"].value_or(std::string());
  out.on_battery = root["on_battery"].value_or(false);
  out.display_hz = std::max(0.0, root["display_hz"].value_or(0.0));  // absent from older files
  out.steady = root["temporal_fix"].value<bool>();                   // likewise
  out.steady_full = root["temporal_fix_full"].value_or(false);
  out.kernel_check = root["kernel_check"].value_or(true);              // absent from older files: the default
  out.fast_precision = root["speed_before_precision"].value_or(true);  // likewise
  out.motion_unseen = root["motion_unseen"].value_or(false);
  if (const toml::table* chosen = root["chosen"].as_table()) out.chosen = chain_of(*chosen);
  if (const toml::array* trials = root["trials"].as_array()) {
    for (const toml::node& node : *trials) {
      const toml::table* t = node.as_table();
      if (t == nullptr) continue;
      out.tried.push_back({.chain = chain_of(*t),
                           .holds = (*t)["holds"].value_or(false),
                           .lost_percent = (*t)["lost_percent"].value_or(-1.0),
                           .fps = (*t)["fps"].value_or(0.0),
                           .low_fps = (*t)["low_fps"].value_or(0.0),
                           .target_fps = (*t)["target_fps"].value_or(0.0),
                           .lost_per_image = (*t)["lost_per_image"].value_or(-1.0),
                           .engine = (*t)["engine"].value_or(std::string()),
                           .unplayed = (*t)["unplayed"].value_or(std::string())});
    }
  }
  if (out.tried.empty())
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "calibration.toml: no trial"});
  return out;
}

std::string display_key(int display_height, double display_hz) {
  if (display_hz <= 0.0) return std::format("{}p", display_height);
  return std::format("{}p-{}hz", display_height, std::lround(display_hz));
}

std::filesystem::path calibration_file(const std::filesystem::path& data_dir, int display_height,
                                       double display_hz) {
  if (display_height <= 0) return data_dir / "calibration.toml";
  return data_dir / std::format("calibration-{}.toml", display_key(display_height, display_hz));
}

std::filesystem::path calibration_work_dir(const std::filesystem::path& data_dir) {
  if (data_dir.empty()) return {};
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  return data_dir / std::format("{}{:x}", kCalibrationTrialsPrefix, static_cast<unsigned long long>(stamp));
}

std::expected<MachineCalibration, Refusal> load_calibration(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return std::unexpected(Refusal{RefusalCode::FileUnreadable, core::to_utf8(file)});
  std::ostringstream text;
  text << in.rdbuf();
  return parse_calibration(text.str());
}

std::expected<MachineCalibration, Refusal> load_calibration_at(const std::filesystem::path& data_dir,
                                                               int display_height, double display_hz) {
  // The most specific file that reads; a damaged or refused one (cut short, no trial) does not hide the
  // valid profile behind it. Without any, the refusal of the most specific file present.
  std::optional<Refusal> refused;
  const auto attempt = [&](const std::filesystem::path& file) -> std::optional<MachineCalibration> {
    auto here = load_calibration(file);
    if (here) return std::move(*here);
    if (!refused || refused->code == RefusalCode::FileUnreadable) refused = std::move(here.error());
    return std::nullopt;
  };
  if (display_height > 0 && display_hz > 0.0)
    if (auto here = attempt(calibration_file(data_dir, display_height, display_hz))) return std::move(*here);
  if (display_height > 0)
    if (auto here = attempt(calibration_file(data_dir, display_height))) return std::move(*here);
  if (auto here = attempt(calibration_file(data_dir))) return std::move(*here);
  return std::unexpected(refused.value_or(Refusal{RefusalCode::FileUnreadable, "no calibration file"}));
}

std::vector<MachineCalibration> load_calibrations(const std::filesystem::path& data_dir) {
  std::vector<MachineCalibration> out;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(data_dir, error)) {
    const std::string name = core::to_utf8(entry.path().filename());
    if (!name.starts_with("calibration") || !name.ends_with(".toml")) continue;
    if (auto calibration = load_calibration(entry.path())) out.push_back(std::move(*calibration));
  }
  // The newest first (YYYY-MM-DD sorts as a date).
  std::ranges::stable_sort(out, std::ranges::greater{}, &MachineCalibration::date);
  return out;
}

// --- Use by Auto ---

CalibrationUse calibration_use(const MachineCalibration& calibration, const CalibrationHost& host) {
  // From an older version: its bounds (half the screen, RIFE 4.22 lite, RIFE cut by Fast counted as holding)
  // are below or beside what the estimated Auto gives.
  const int wanted = calibration.engine == "cuda" ? kCudaCalibrationVersion : kCalibrationVersion;
  // From a newer version too (an update undone): its bounds may mean something else here.
  if (calibration.version != wanted) return CalibrationUse::OldVersion;
  // On battery: the estimated Auto is better than the bounds of a throttled card.
  if (calibration.on_battery) return CalibrationUse::OnBattery;
  if (calibration.gpu != host.gpu ||
      (host.display_height > 0 && calibration.display_height != host.display_height))
    return CalibrationUse::OtherMachine;
  // Measured at 60 Hz, played at 240: four times more frames to interpolate per pair, the bounds no longer
  // hold. 59.94 against 60 stays the same screen.
  if (calibration.display_hz > 0.0 && host.display_hz > 0.0 &&
      std::abs(calibration.display_hz - host.display_hz) > 0.05 * host.display_hz)
    return CalibrationUse::OtherMachine;
  // Vulkan's bounds under CUDA throttle the card, CUDA's under Vulkan overflow it.
  // The engine asked for counts, not the one that played: a CUDA chain that the kernel verdict sent to
  // Vulkan during the runs goes there again in playback, and the Vulkan bounds are the right ones.
  // Measured under CUDA, played under Vulkan: CUDA's bounds overflow Vulkan, whatever was asked.
  if (calibration.engine == "cuda" && !host.on_cuda) return CalibrationUse::OtherEngine;
  if (calibration.requested_engine.empty()) {
    if ((calibration.engine == "cuda") != host.on_cuda) return CalibrationUse::OtherEngine;
  } else if ((calibration.requested_engine == "cuda") != host.asks_cuda.value_or(host.on_cuda)) {
    return CalibrationUse::OtherEngine;
  }
  if (host.kernel_check && kernel_check_differs(calibration, *host.kernel_check, host.on_cuda))
    return CalibrationUse::OtherChecks;
  if (host.fast_precision && precision_differs(calibration, *host.fast_precision, host.on_cuda))
    return CalibrationUse::OtherPrecision;
  return CalibrationUse::Followed;
}

std::optional<CalibratedChain> calibrated_chain(const std::filesystem::path& data_dir,
                                                const CalibrationHost& host) {
  auto calibration = load_calibration_at(data_dir, host.display_height, host.display_hz);
  if (!calibration) return std::nullopt;
  return followed_chain(*calibration, host);
}

std::optional<CalibratedChain> followed_chain(const MachineCalibration& calibration,
                                              const CalibrationHost& host) {
  if (calibration_use(calibration, host) != CalibrationUse::Followed) return std::nullopt;
  const ChainCandidate& chosen = calibration.chosen;
  const CalibrationWish tried = tried_stages(calibration);
  return CalibratedChain{.span = chosen.span,
                         .rife = chosen.rife,
                         .height = chosen.height,
                         .span_model = chosen.span ? calibration.models.span : std::string(),
                         .rife_model = calibration.models.rife,
                         .tried_span = tried.span,
                         .tried_rife = tried.rife};
}

bool stability_differs(const MachineCalibration& calibration, bool steady, bool full) {
  if (!calibration.steady) return false;
  return *calibration.steady != steady || (steady && calibration.steady_full != full);
}

bool kernel_check_differs(const MachineCalibration& calibration, bool kernel_check, bool on_cuda) {
  return !on_cuda && calibration.kernel_check != kernel_check;
}

bool precision_differs(const MachineCalibration& calibration, bool fast_precision, bool on_cuda) {
  return !on_cuda && calibration.fast_precision != fast_precision;
}

CalibrationWish tried_stages(const MachineCalibration& calibration) {
  if (calibration.tried.empty()) return {};
  return CalibrationWish{
      .span = std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.span; }),
      .rife = calibration.motion_unseen ||
              std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.rife; })};
}

std::expected<void, Refusal> save_calibration(const std::filesystem::path& file,
                                              const MachineCalibration& calibration) {
  return core::write_text_atomically(file, format_calibration(calibration));
}

// --- Trials ---

std::string unplayed_part(const ChainCandidate& chain, const BenchReading& reading,
                          const SearchStart& asked) {
  if (!reading.played) return {};
  const PlayedStages& played = *reading.played;
  if (chain.span && !played.span) return "SPAN";
  if (chain.rife && !played.rife) return std::string(kUnplayedMotion);
  // Stabilization runs before SPAN: without SPAN there is none to play.
  if (chain.span && asked.steady && played.temporal_fix_refused) return std::string(kUnplayedSteady);
  const CalibrationModels& models = chain.finer ? asked.finer : asked.models;
  // A missing model plays the default one (model_lookup.h): a lighter chain than the one measured.
  if (chain.span && !models.span.empty() && !played.span_model.empty() && played.span_model != models.span)
    return played.span_model;
  if (chain.rife && !models.rife.empty() && !played.rife_model.empty() && played.rife_model != models.rife)
    return played.rife_model;
  return {};
}

std::string unplayed_words(const CandidateTrial& trial) {
  if (trial.unplayed == kUnplayedSteady) return i18n::tr("stabilization");
  if (trial.unplayed == kUnplayedMotion) return i18n::tr("interpolation");
  return trial.unplayed;  // SPAN, or the model played in place of the one asked for
}

std::string unplayed_parts(const MachineCalibration& calibration) {
  std::string parts;
  for (const CandidateTrial& trial : calibration.tried) {
    const std::string part = unplayed_words(trial);
    if (!part.empty() && !parts.contains(part)) parts += (parts.empty() ? "" : ", ") + part;
  }
  return parts;
}

namespace {

// Rerun both ways: a run that does not hold (the first of a size builds its engine cold and loses a few
// frames at startup), and a run that barely holds (a lucky measurement); the second pass decides. A run far
// short of its target is not rerun: the second pass would not change the verdict.
bool replay_wanted(const CandidateTrial& trial, const std::expected<BenchReading, Refusal>& reading) {
  if (!reading || !needs_second_run(trial)) return false;
  return trial.holds || !clearly_short(*reading, trial.target_fps);
}

// A run's trial: its verdict and measures, nothing held without a reading nor when the run played less than
// its chain (unplayed_part). The first reading's card, driver and engine go into out, which the others keep.
CandidateTrial measured_trial(const ChainCandidate& chain,
                              const std::expected<BenchReading, Refusal>& reading, CalibrationTrials& out,
                              bool first_reading, const SearchStart& asked) {
  CandidateTrial trial{.chain = chain,
                       .target_fps = trial_target_fps(chain, reading ? reading->run.period_us : 0)};
  if (!reading) return trial;
  if (first_reading) {
    out.gpu = reading->gpu;
    out.driver = reading->driver;
    out.engine = reading->engine;
  }
  trial.holds = trial_holds(chain, *reading, trial.target_fps);
  trial.unplayed = unplayed_part(chain, *reading, asked);
  if (!trial.unplayed.empty()) {
    log_channel("app")->warn("machine calibration: {} not played as asked ({}): it does not hold",
                             describe(chain), trial.unplayed);
    trial.holds = false;
  }
  trial.lost_per_image = loss_per_image(*reading, trial.target_fps);
  trial.engine = reading->engine;
  const auto presents = std::max<std::int64_t>(reading->run.presents, 1);
  trial.lost_percent = 100.0 * static_cast<double>(lost_frames(reading->run)) / static_cast<double>(presents);
  // The credited frame rate the verdict judged, bounded by the target: at 144 Hz, Auto goes beyond the
  // target, and a raw rate above it read as a miss of another chain.
  if (const double credited = credited_fps(*reading); credited > 0.0)
    trial.fps = trial.target_fps > 0.0 ? std::min(credited, trial.target_fps) : credited;
  if (reading->interval_p99_us > 0) trial.low_fps = 1e6 / static_cast<double>(reading->interval_p99_us);
  return trial;
}

// A rerun the search already asked for (after a close verdict, a timeout or a run that read nothing).
bool rerun_of(const ChainCandidate& chain, std::initializer_list<std::optional<ChainCandidate>> asked) {
  return std::ranges::any_of(asked, [&](const auto& rerun) { return rerun == chain; });
}

// What a run without a reading leads to.
enum class Unread {
  Rebuild,  // past its deadline: rerun once with a build's delay
  Replay,   // read nothing (a crash, a lost device): rerun once
  Abort,    // no chain will play: the search stops on this refusal
  Record,   // the chain does not hold, the search goes on
};

// A run past its deadline is redone once with a build's delay: an engine long to build (a laptop) is not a
// slow machine. A child that hangs past that too before any reading (a driver, a stuck build) is no verdict
// on RIFE: each further chain would wait as long. A run that reads nothing is replayed once: the first run,
// which loads and builds the engines, is the most exposed, and a one-off failure would bound the machine for
// good. Before any reading, a chain with RIFE that plays nothing twice (RIFE model missing, video memory
// full) does not hold and the search goes on towards SPAN alone; one without RIFE: no chain will.
Unread unread_outcome(const ChainCandidate& chain, const Refusal& refusal, bool read_before, bool rebuilt,
                      bool replayed) {
  if (refusal.key == kTrialTimedOutKey) {
    if (!rebuilt) return Unread::Rebuild;
    return read_before ? Unread::Record : Unread::Abort;
  }
  if (!replayed) return Unread::Replay;
  return read_before || chain.rife ? Unread::Record : Unread::Abort;
}

// The search's runs: what each one read, its reruns, and when the search stops.
class TrialSearch {
 public:
  TrialSearch(const TrialPlayer& play, const std::stop_token& stop, const SearchWatch& watch,
              const SearchStart& asked)
      : play_(play), stop_(stop), watch_(watch), asked_(asked) {}

  // Plays the chain the search asks for. Nothing: go on; a refusal: the search ends on it.
  std::optional<Refusal> run(const ChainCandidate& chain) {
    // The first run that reads loads, and the first time builds, the engines: it has all its time, once per
    // chain. A run that already had it and hung through it gets the usual delay on its rerun: waiting as long
    // again doubled the wait before a failure (40 minutes) without a measured case where it helped.
    const bool read_before = read_;
    const bool long_delay = (!read_before || rebuilt_ == chain) && !std::ranges::contains(long_given_, chain);
    if (long_delay) long_given_.push_back(chain);
    auto reading = announced_play(chain, long_delay);
    if (stop_.stop_requested()) return cancelled();
    if (!reading) {
      switch (unread_outcome(chain, reading.error(), read_before, rebuilt_ == chain, crashed_ == chain)) {
        case Unread::Abort:
          return std::move(reading.error());
        case Unread::Rebuild:
        case Unread::Replay:
          return rerun_unread(chain, reading.error());
        case Unread::Record:
          if (auto stopped = record_unread(chain, reading.error(), read_before)) return stopped;
          break;
      }
    } else {
      silent_ = 0;
    }
    ++runs_;
    // A run played on another engine than the first is judged all the same: the CUDA kernel verdict is per
    // size and model (chain_verdict.h), so playback sends this same chain to the same engine.
    if (reading && read_before && reading->engine != out_.engine)
      log_->info("machine calibration: {} played on {} (the first run on {})", describe(chain),
                 reading->engine, out_.engine);
    const CandidateTrial trial = measured_trial(chain, reading, out_, !read_before, asked_);
    read_ = read_ || reading.has_value();
    if (replay_wanted(trial, reading) && retried_ != chain) {
      log_->info("machine calibration: {} {} ({:.1f} % lost, {:.1f} fps for {:.0f}), replayed",
                 describe(chain), trial.holds ? "barely holds" : "does not hold", trial.lost_percent,
                 trial.fps, trial.target_fps);
      retried_ = chain;
      return std::nullopt;
    }
    log_->info("machine calibration: {} {} ({:.1f} fps for {:.0f})", describe(chain),
               trial.holds ? "holds" : "does not hold", trial.fps, trial.target_fps);
    out_.tried.push_back(trial);
    if (watch_.recorded) watch_.recorded(trial);
    return std::nullopt;
  }

  // The chains with RIFE that read nothing twice before any reading (a crash while the engines load), played
  // once more after the first reading: one that reads now replaces its "does not hold"; a RIFE model missing
  // fails again at once.
  std::optional<Refusal> revisit_set_aside() {
    if (!read_) return std::nullopt;
    for (const ChainCandidate& chain : std::exchange(set_aside_, {})) {
      const auto reading = announced_play(chain, false);
      if (stop_.stop_requested()) return cancelled();
      if (!reading) continue;
      const CandidateTrial trial = measured_trial(chain, reading, out_, false, asked_);
      log_->info("machine calibration: {} read on a second visit, {}", describe(chain),
                 trial.holds ? "holds" : "does not hold");
      std::ranges::replace_if(out_.tried, [&](const CandidateTrial& t) { return t.chain == chain; }, trial);
      if (watch_.recorded) watch_.recorded(trial);
    }
    return std::nullopt;
  }

  // Whether the next chain may start: a rerun already asked for always runs (its first pass is not recorded
  // without it); a new chain within kMaxCalibrationRuns, the guard of a search that would loop. The second
  // visit of the chains set aside (revisit_set_aside) is outside this count: at most one run each, and only
  // after a first reading.
  bool may_run(const ChainCandidate& chain) const {
    return rerun_of(chain, {retried_, rebuilt_, crashed_}) || runs_ < kMaxCalibrationRuns;
  }

  std::expected<CalibrationTrials, Refusal> result() && {
    if (!read_ && unread_) return std::unexpected(std::move(*unread_));
    // Stopped by runs that read nothing, with no trial read that holds: "nothing holds" would be a verdict on
    // chains that never played (RIFE alone, SPAN alone not even tried). The measure did not finish.
    if (halted_ && halt_ && std::ranges::none_of(out_.tried, &CandidateTrial::holds))
      return std::unexpected(std::move(*halt_));
    return std::move(out_);
  }
  const CalibrationTrials& trials() const { return out_; }
  bool halted() const { return halted_; }
  int runs() const { return runs_; }
  int index() const { return index_; }

 private:
  static Refusal cancelled() { return Refusal{RefusalCode::Cancelled, i18n::tr("evaluation cancelled")}; }

  // A run, said to the screen.
  std::expected<BenchReading, Refusal> announced_play(const ChainCandidate& chain, bool first) {
    if (watch_.starts) watch_.starts(chain);
    return play_(chain, index_++, first);
  }

  std::optional<Refusal> rerun_unread(const ChainCandidate& chain, const Refusal& refusal) {
    const bool timed_out = refusal.key == kTrialTimedOutKey;
    log_->info("machine calibration: {} read nothing ({}), replayed{}", describe(chain), refusal.detail,
               timed_out ? " with a build's deadline" : "");
    (timed_out ? rebuilt_ : crashed_) = chain;
    return std::nullopt;
  }

  // A chain recorded without a reading. Before any reading, one with RIFE is set aside for a second visit.
  // After a reading, two chains in a row that read nothing even replayed (a child that hangs or crashes on
  // every chain) stop the search, failed, instead of recording "does not hold" for hours.
  std::optional<Refusal> record_unread(const ChainCandidate& chain, const Refusal& refusal,
                                       bool read_before) {
    if (read_before) {
      // The trials already read stay: the search concludes on them (a card that holds 720p and saturates its
      // memory at 1080p keeps 720p) rather than failing.
      if (++silent_ >= 2) {
        log_->warn(
            "machine calibration: two chains in a row read nothing ({}); the search stops on what it "
            "measured",
            refusal.detail);
        halted_ = true;
        halt_ = refusal;
      }
      return std::nullopt;
    }
    if (!unread_) unread_ = refusal;
    if (chain.rife) set_aside_.push_back(chain);
    return std::nullopt;
  }

  const TrialPlayer& play_;
  const std::stop_token& stop_;
  const SearchWatch& watch_;
  const SearchStart& asked_;
  std::shared_ptr<spdlog::logger> log_ = log_channel("app");
  CalibrationTrials out_;
  int index_ = 0;                           // every run, the trial folders' rank
  int runs_ = 0;                            // the runs the guard counts: the reruns of an unread run are not
  int silent_ = 0;                          // chains in a row without a reading, after the first reading
  bool read_ = false;                       // a run has given a reading
  bool halted_ = false;                     // two chains in a row read nothing after a reading
  std::optional<Refusal> unread_;           // the first run's refusal, while no run has given a reading
  std::optional<Refusal> halt_;             // the refusal of the run that stopped the search (halted_)
  std::optional<ChainCandidate> retried_;   // the chain already rerun once after a close verdict
  std::optional<ChainCandidate> rebuilt_;   // the chain rerun with a build's delay
  std::optional<ChainCandidate> crashed_;   // the chain rerun after a run that read nothing
  std::vector<ChainCandidate> set_aside_;   // read nothing twice before any reading (revisit_set_aside)
  std::vector<ChainCandidate> long_given_;  // the chains already given the long delay
};

}  // namespace

std::expected<CalibrationTrials, Refusal> run_calibration_trials(const TrialPlayer& play,
                                                                 const std::stop_token& stop,
                                                                 const SearchWatch& watch,
                                                                 const SearchStart& from) {
  TrialSearch search(play, stop, watch, from);
  while (true) {
    if (auto stopped = search.revisit_set_aside()) return std::unexpected(std::move(*stopped));
    const auto chain = next_wished(search.trials().tried, from.height, from.try_finer, from.wish);
    if (!chain) break;
    if (!search.may_run(*chain)) {
      log_channel("app")->warn("machine calibration: {} runs, the search stops on what it measured",
                               search.runs());
      break;
    }
    if (auto stopped = search.run(*chain)) return std::unexpected(std::move(*stopped));
    if (search.halted()) break;
  }
  return std::move(search).result();
}

namespace {

// The wanted stages this display lets measure.
std::expected<CalibrationWish, Refusal> measurable_wish(const CalibrationWish& wish, double display_hz) {
  // Neither stage wanted: nothing to measure, and a profile without a trial would not read back.
  if (!wish.span && !wish.rife)
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange,
                                   i18n::tr("nothing to measure: upscaling and interpolation are both off")});
  if (!wish.rife || display_shows_motion(display_hz, media::BenchClipSpec{}.fps)) return wish;
  if (!wish.span)
    return std::unexpected(Refusal{
        .code = RefusalCode::FieldOutOfRange,
        .detail =
            std::format("nothing to measure: a display at {:.3f} Hz shows no frame in between", display_hz),
        .key = std::string(kMotionUnseenKey)});
  log_channel("app")->info(
      "machine calibration: a display at {:.3f} Hz shows no frame in between, RIFE is not tried", display_hz);
  return CalibrationWish{.span = true, .rife = false};
}

}  // namespace

TrialPlayer watching_battery(TrialPlayer play, std::function<bool()> on_battery, bool& seen) {
  return [play = std::move(play), on_battery = std::move(on_battery), &seen](
             const ChainCandidate& chain, int index, bool first) -> std::expected<BenchReading, Refusal> {
    auto reading = play(chain, index, first);
    if (!seen && on_battery()) {
      seen = true;
      log_channel("app")->warn("machine calibration: went on battery, measurement underestimated");
    }
    return reading;
  };
}

std::expected<MachineCalibration, Refusal> calibrate_machine(const BenchPlan& plan, const PlaySettings& base,
                                                             int display_height, Tier tier,
                                                             const std::stop_token& stop,
                                                             const SearchWatch& watch,
                                                             const CalibrationWish& wish) {
  const auto log = log_channel("app");
  const auto to_measure = measurable_wish(wish, plan.display_hz);
  if (!to_measure) return std::unexpected(to_measure.error());
  const CalibrationWish measured = *to_measure;
  MachineCalibration out;
  out.motion_unseen = wish.rife && !measured.rife;
  out.display_height = display_height;
  out.display_hz = plan.display_hz;
  out.models = calibration_models(tier, plan.matrices);
  out.date = core::local_today();
  std::error_code error;
  // Never in the current folder; the folder goes on exit, runs finished or refused.
  if (plan.work_dir.empty() || !plan.work_dir.is_absolute())
    return std::unexpected(Refusal{RefusalCode::FileUnreadable, "calibration: no folder for the trials"});
  std::filesystem::create_directories(plan.work_dir, error);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(dir, ignored);
    }
  } const cleanup{plan.work_dir};
  if (!std::filesystem::is_regular_file(plan.video, error)) {
    if (auto written = media::write_bench_clip(plan.video, {}, stop); !written)
      return std::unexpected(std::move(written.error()));
  }
  log->info("machine calibration: SPAN {}, RIFE {}, in FP16",
            out.models.span.empty() ? std::string(kDefaultModelFile) : out.models.span, out.models.rife);
  out.on_battery = on_battery();
  if (out.on_battery)
    log->warn("machine calibration: on battery, measurement underestimated (redo on mains power)");
  const auto play_chain = [&](const ChainCandidate& chain, int index,
                              bool first) -> std::expected<BenchReading, Refusal> {
    const std::filesystem::path settings = plan.work_dir / std::format("chain-{}.toml", index);
    const CalibrationModels models = chain.finer ? finer_models(plan.matrices) : out.models;
    if (auto written = save_settings(settings, trial_settings(chain, base, models)); !written)
      return std::unexpected(std::move(written.error()));
    return play_variant(plan, Variant{.name = describe(chain), .settings = settings}, index, stop,
                        first ? plan.first_allowance : plan.build_allowance);
  };
  const TrialPlayer play = watching_battery(play_chain, on_battery, out.on_battery);
  const bool steady = base.temporal_fix != TemporalFix::Off;
  auto trials =
      run_calibration_trials(play, stop, watch,
                             {.height = calibration_start_height(tier, display_height),
                              .try_finer = moves_up(out.models, finer_models(plan.matrices), measured),
                              .wish = measured,
                              .steady = steady,
                              .models = out.models,
                              .finer = finer_models(plan.matrices)});
  if (!trials) return std::unexpected(std::move(trials.error()));
  out.tried = std::move(trials->tried);
  out.gpu = std::move(trials->gpu);
  out.driver = std::move(trials->driver);
  out.engine = std::move(trials->engine);
  out.requested_engine = plan.requested_engine;
  out.steady = steady;
  out.steady_full = steady && base.temporal_fix_full;
  out.kernel_check = base.kernel_check;
  out.fast_precision = base.fast_precision;
  out.chosen = best_wished(out.tried, measured);
  // The engine of the chosen chain's trial: the one playback will use for it (calibration_use).
  if (const auto chosen = std::ranges::find_if(
          out.tried, [&](const CandidateTrial& t) { return t.chain == out.chosen && !t.engine.empty(); });
      chosen != out.tried.end())
    out.engine = chosen->engine;
  out.version = out.engine == "cuda" ? kCudaCalibrationVersion : kCalibrationVersion;
  if (out.chosen.finer) out.models = finer_models(plan.matrices);  // the card holds the Quality models
  log->info("machine calibration: recommended {} (engine {})", describe(out.chosen), out.engine);
  // A stop asked at the very end leaves the profile as it was, as the screen says.
  if (stop.stop_requested())
    return std::unexpected(Refusal{RefusalCode::Cancelled, i18n::tr("evaluation cancelled")});
  // Measured on battery, even partly: Auto does not follow it, and it would replace this display's profile
  // measured on mains power.
  if (out.on_battery) {
    log->warn("machine calibration: measured on battery, this display's profile is left as it was");
  } else if (!plan.data.empty() && plan.write_profile) {
    if (auto saved = save_calibration(calibration_file(plan.data, out.display_height, out.display_hz), out);
        !saved) {
      log->warn("calibration.toml: {}", saved.error().detail);
      out.unsaved = true;
    }
  }
  return out;
}

bool stage_dropped(const MachineCalibration& calibration, const CalibrationWish& wish) {
  const ChainCandidate& chosen = calibration.chosen;
  return (wish.span && !chosen.span) || (wish.rife && !chosen.rife && !calibration.motion_unseen);
}

}  // namespace kirari::app::play
