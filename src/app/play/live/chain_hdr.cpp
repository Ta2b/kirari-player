// The chain's grade (the contract is in chain.h): the grade of each output, the looks, the scene light sent
// to the grade on each round, the followed screen and OLED true black. The user's actions are in chain.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>
#include <vector>

#include <SDL3/SDL_video.h>

#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_shots.h"
#include "app/play/screen/look_catalog.h"
#include "chain/plan/hdr_output.h"
#include "core/clock.h"
#include "core/log.h"
#include "render/cube_lut.h"

namespace kirari::app::play {

// --- Grade of each output ---

namespace {

// OLED true black is wanted: forced, or "auto" on a screen detected as OLED.
bool black_wanted(const PlaySettings& s, const std::optional<DisplayFacts>& display) {
  switch (s.oled_black) {
    case OledBlack::On:
      return true;
    case OledBlack::Off:
      return false;
    case OledBlack::Auto:
      return display && display->oled;
  }
  return false;
}

// An OLED panel: detected, or asserted by a forced true black.
bool oled_panel(const PlaySettings& s, const std::optional<DisplayFacts>& display) {
  return (display && display->oled) || s.oled_black == OledBlack::On;
}

}  // namespace

// The chain's HDR grade: native route in HDR (SDR converted to PQ by libplacebo, then the guided anime
// grade), the same rendering brought back to SDR otherwise. Peak: in HDR, the screen's (1000 nits if it does
// not say).
render::GradeChoice grade_of(const PlaySettings& s, int auto_peak, const std::optional<DisplayFacts>& display,
                             const std::optional<render::BlackThresholds>& black, bool source_hdr) {
  const int peak = s.true_hdr_peak > 0 ? s.true_hdr_peak : auto_peak > 0 ? auto_peak : 1000;
  render::GradeSettings g = s.grade_values;
  g.true_black = black_wanted(s, display) && black.has_value();
  if (g.true_black) {
    g.black_lo = black->lo;
    g.black_hi = black->hi;
  }
  const core::HdrMode route = s.hdr_native ? core::HdrMode::Native : core::HdrMode::Off;
  render::GradeChoice choice;
  render::GradeContext context{.route = route,
                               .source_hdr = source_hdr,
                               .output_pq = true,
                               .enabled = s.grade,
                               .peak_nits = static_cast<double>(peak)};
  auto decision = render::decide_grade(g, context);
  if (!decision) {
    log_channel("app")->warn("grade: {}", decision.error().detail);
    return {};
  }
  if (decision->mode != render::GradeMode::Neutral) {
    render::GradeParams params = decision->params;
    // A LUT without a name is skipped (intensity 0); a single HDR LUT puts the whole chain in PQ codes.
    const std::vector<LookLayer> slots = look_slots(s);
    bool any_pq = false;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      params.look_mixes[i] = slots[i].key.empty() ? 0.0 : slots[i].mix;
      any_pq = any_pq || (!slots[i].key.empty() && render::look_is_pq(slots[i].key, ""));
    }
    params.look_pq = any_pq ? 1.0 : 0.0;
    params.look_clean = 1.0;  // grain and steps not stretched by the stack
    // The look as one table (render/look_table.h), always: 52 to 53 dB against the stack LUT by LUT, four
    // times less GPU. The exact stack only comes back if the GPU refuses the table.
    params.look_table = 1.0;
    params.white_level = std::clamp(s.white_level, kWhiteLevel.lo, kWhiteLevel.hi) / 100.0;
    choice.pq = params;
  }
  // The "anime HDR" method towards an SDR screen: its PQ rendering without the HDR LUT stack (sdr_tonemap
  // cuts it: calibrated for PQ codes, it would give wrong colours), brought back to SDR shot by shot. Its
  // peak is fixed, the export's too: the screen's is that of its HDR, and under 292 nits the grade's shoulder
  // would start under the surfaces' white.
  context.peak_nits = render::grade_limits::kDefaultPeakNits;
  if (auto sdr = render::decide_grade(g, context); choice.pq && sdr) {
    choice.sdr_anime = sdr->params;
    render::sdr_tonemap(*choice.sdr_anime);
  }
  // In HDR, brightness follows neither the shot nor the scene: the surfaces keep the fixed lift and the
  // highlights the whole headroom, the panel itself limits bright scenes (docs/anime-hdr.md). Amplified by
  // the LUT stack, per-shot exposure and scene-dependent headroom would make the same background jump from
  // one shot to the next. The SDR output keeps its per-shot curve.
  if (choice.pq) render::steady_hdr(*choice.pq);
  return choice;
}

// --- Looks ---

LoadedLooks load_looks(const PlaySettings& s, const std::filesystem::path& luts_dir) {
  const std::vector<LookLayer> keys = look_slots(s);
  LoadedLooks out;
  for (std::size_t i = 0; i < render::kLookSlots; ++i) {
    if (i >= keys.size() || keys[i].key.empty()) continue;
    // The stack repeats its files (the contrast is there seven times): each is read only once, and shared.
    for (std::size_t j = 0; j < i && !out.luts.at(i); ++j)
      if (keys[j].key == keys[i].key) out.luts.at(i) = out.luts.at(j);
    if (out.luts.at(i)) continue;
    if (std::ranges::find(out.failed, keys[i].key) != out.failed.end())
      continue;  // already refused, already said
    auto lut = load_look(keys[i].key, luts_dir);
    if (!lut) {
      log_channel("app")->warn("look: {}", lut.error().detail);
      out.failed.push_back(keys[i].key);
      continue;
    }
    log_channel("app")->info("look: {} ({} points)", keys[i].key, lut->size);
    out.luts.at(i) = std::make_shared<const render::CubeLut>(std::move(*lut));
  }
  // The stack is a whole: without one of its files, the others would give a different frame. No look.
  if (!out.failed.empty()) {
    for (std::shared_ptr<const render::CubeLut>& lut : out.luts) lut.reset();
    log_channel("app")->warn("look: incomplete stack ({} file(s) missing), picture without look",
                             out.failed.size());
  }
  return out;
}

void apply_looks(PlaceboScreen& screen, const PlaySettings& s, const std::filesystem::path& luts_dir) {
  if (!s.hdr_native || screen.has_looks()) return;
  const LoadedLooks looks = load_looks(s, luts_dir);
  std::array<const render::CubeLut*, render::kLookSlots> luts{};
  for (std::size_t i = 0; i < render::kLookSlots; ++i) luts.at(i) = looks.luts.at(i).get();
  if (auto set = screen.set_looks(luts); !set) log_channel("app")->warn("look: {}", set.error().detail);
}

// --- Output, OLED care and applying the grade ---

std::string output_text(const PlaceboScreen& screen, const PlaySettings& s, bool source_hdr) {
  std::string text = screen.output_description();
  if (s.hdr_native && screen.hdr_output()) {
    text += i18n::tr(" · HDR");
  }
  if (s.grade && source_hdr)
    text += i18n::tr(" · grade off: HDR source");
  else if (s.grade)
    text += screen.has_grade() ? i18n::tr(" · grade") : i18n::tr(" · grade unavailable");
  return text;
}

// OLED care: the bar also fades while paused on an OLED panel; the fixed frame rate applies to any screen (a
// constant-rate VRR).
void apply_oled_care(Chain& to, const PlaySettings& s) {
  to.ui.controls().set_oled_care(s.oled_care && oled_panel(s, to.display));
  to.session.set_steady_cadence(s.steady_cadence);
}

// The chain's grade with its true black thresholds.
void set_grade(Chain& to, const PlaySettings& wanted, bool from_measured_frame, std::int64_t shot_start_us) {
  PlaySettings s = wanted;
  s.grade_values.scene_light = to.scene_light;
  s.grade_values.series_apl_nits = to.series_apl_shown;
  render::GradeChoice choice = grade_of(s, to.auto_peak, to.display, to.black, to.source_hdr);
  to.live.set_deband_source(wanted.deband);  // the Debanding box, on all engines
  // While paused, nothing presents itself: the grade goes through at once.
  const RingFrame* newest =
      from_measured_frame && !to.session.view().paused ? to.session.newest_frame() : nullptr;
  if (newest != nullptr) {
    to.screen.set_grade_after(choice, *newest, shot_start_us);
  } else {
    to.screen.set_grade(choice);
  }
}

// --- Near-black ramp ---

namespace {

// The 32 near-black steps of the source (limited 8 bits: step k is k/219 of the range), in levels 0 to 1.
std::array<float, render::kBlackRampSteps> black_ramp_levels() {
  std::array<float, render::kBlackRampSteps> levels{};
  for (std::size_t k = 0; k < levels.size(); ++k) levels[k] = static_cast<float>(k) / 219.0F;
  return levels;
}

}  // namespace

// --- Scene light, on each round ---

namespace {

// At most one scene light every tenth of a second outside a cut: the grade does not pump at each frame.
constexpr std::int64_t kSceneLightEveryUs = 100'000;

// A scene light that really changes: 3 % of average luminance, 2 points of bright share.
bool light_moved(const render::SceneLight& now, const render::SceneLight& was) {
  return std::abs(now.apl_nits - was.apl_nits) > std::max(0.03 * was.apl_nits, 0.25) ||
         std::abs(now.lit - was.lit) > 0.02;
}

// The scene light for the three-pass grade: sent when it really changes (light_moved), at most every tenth of
// a second, except at a cut. Under --anime-shots, that of a pre-analysis shot changes at the cut and glides
// outside a cut (anime_shots.h), with the same threshold and the same rate (otherwise a fade would rebuild
// the grade at each frame). In HDR output, the scene light is cleared (render::steady_hdr): nothing to
// compute or send, except the series of deep blacks, taken back at a cut.
void light_tick(Chain& to, const std::optional<ShotScene>& scene, std::int64_t now_us, bool cut,
                bool planned) {
  if (!scene || !to.running.grade) return;
  const std::int64_t start_us = cut && planned && scene->cut_before ? scene->start_us : kNoPts;
  // The series changes at the cut: a change at the cut is masked by it.
  if (series_at_cut(to.anime_series_apl, to.series_apl_shown, cut)) set_grade(to, to.running, true, start_us);
  if (to.screen.hdr_output()) {
    to.scene_light.reset();  // back in SDR, the output receives its scene's light at once
    return;
  }
  render::SceneLight light = scene->light;
  if (to.anime_shots && planned) {
    to.anime_glide.aim({.light = light}, now_us, cut);
    const AnimeShotLook shown = to.anime_glide.at(now_us);
    // The glide finished: its exact value goes out, even under the threshold.
    const bool settled =
        !to.anime_glide.gliding(now_us) && (!to.scene_light || shown.light != *to.scene_light);
    const bool moved = !to.scene_light || light_moved(shown.light, *to.scene_light) || settled;
    if (!moved || (!cut && to.scene_light && now_us - to.scene_light_at_us < kSceneLightEveryUs)) return;
    to.scene_light = shown.light;
    to.scene_light_at_us = now_us;
    set_grade(to, to.running, true, start_us);
    return;
  }
  if (to.scene_light) {
    const bool moved = light_moved(light, *to.scene_light);
    if (!moved || (!cut && now_us - to.scene_light_at_us < kSceneLightEveryUs)) return;
  }
  to.scene_light = light;
  to.scene_light_at_us = now_us;
  set_grade(to, to.running, true, start_us);
}

}  // namespace

void grade_tick(Chain& to, std::int64_t now_us) {
  // Window minimized or hidden, interpolation stops (nothing is seen); audio and SPAN go on, resuming is
  // immediate.
  if (SDL_Window* window = to.screen.window()) {
    const bool hidden = (SDL_GetWindowFlags(window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_OCCLUDED)) != 0;
    if (hidden != to.live.hidden())
      log_channel("app")->info("window {}: interpolation {}", hidden ? "hidden" : "back",
                               hidden ? "suspended" : "resumed");
    to.live.set_hidden(hidden);
  }
  // The scene: the pre-analysis shot (chain_shots.h) if it is known, otherwise the scene seen at ingestion.
  feed_plan_shots(to);
  const std::optional<ShotScene> shot = next_shot(to, now_us);
  // The pre-analysis shot that arrives on a scene seen at ingestion is not a cut: the grade glides from the
  // live measurement to the shot's values, it does not jump in the middle of the shot.
  const bool replaces_live = shot && shot->planned && (to.shot_serial & kLiveSerialBit) != 0;
  // The same real shot split in two at the point where an analysis resumes is not a cut.
  const bool joined = shot && continues_shot(*shot, to.shot_end_us);
  const bool new_shot = shot && shot->serial != to.shot_serial && !replaces_live && !joined;
  to.shot_serial = shot ? shot->serial : 0;
  to.shot_end_us = shot && shot->planned ? shot->end_us : -1;
  // Only a pre-analysis shot has fixed values: a live scene, whose average moves at each frame, keeps the
  // ordinary path (3 % step, a tenth of a second), without per-shot exposure. A sequence of dangerous
  // flashes, reported to the log; the screen dims the whole frame (render/flash_dim.h).
  if (const bool flashing = to.running.flash_guard && next_flashing(to); flashing != to.flash_noted) {
    to.flash_noted = flashing;
    log_channel("app")->info(flashing ? "dangerous flashes: picture dimmed at display"
                                      : "dangerous flashes over");
  }
  light_tick(to, shot ? shot : next_live(to), now_us, new_shot, shot && shot->planned);
}

// --- Followed screen and OLED true black ---

std::optional<std::string> connector_of(const std::optional<DisplayFacts>& display) {
  return display ? std::optional(display->connector) : std::nullopt;
}

void follow_display(Chain& to, int peak_nits) {
  std::optional<std::string> connector = connector_of(to.display);
  if (connector == to.display_seen && peak_nits == to.auto_peak) return;
  log_channel("app")->info("tracked screen: {}, peak {} nits", connector.value_or("?"), peak_nits);
  to.display_seen = std::move(connector);
  to.auto_peak = peak_nits;
  apply_oled_care(to, to.running);
  to.black_dirty = true;  // its thresholds are measured on the graded ramp, which follows the peak
  set_grade(to, to.running);
}

void refresh_black(Chain& to) {
  to.black_dirty = false;
  to.black_at_us = host_now_us();
  const PlaySettings& s = to.running;
  // True black applies to both outputs of the grade: in HDR10, and in SDR where its thresholds are measured
  // on the frame the last pass brings back to SDR (render::sdr_tonemap keeps them).
  const bool wanted = black_wanted(s, to.display) && s.grade && !to.source_hdr;
  const std::optional<render::BlackThresholds> before = std::exchange(to.black, std::nullopt);
  if (!wanted) {
    set_grade(to, s);
    to.ui.set_black_status(black_wanted(s, to.display)
                               ? i18n::tr("True black: no effect here (grading off, or HDR source).")
                               : i18n::tr("True black: off."));
    return;
  }
  // Readjusts the thresholds on the 32-step SDR ramp measured at the output, grade included.
  const auto sdr = black_ramp_levels();
  const std::vector<float> levels(sdr.begin(), sdr.end());
  set_grade(to, s);  // without thresholds: the ramp is measured without true black
  auto nits = to.screen.grade_ramp(levels);
  if (!nits) {
    log_channel("app")->warn("true black: {}", nits.error().detail);
    to.ui.set_black_status(i18n::tr("True black: cannot measure (see the log)."));
    return;
  }
  to.black = render::black_thresholds(*nits, s.oled_black_steps);
  set_grade(to, s);
  if (!to.black) {
    to.ui.set_black_status(i18n::tr("True black: the ramp does not rise, nothing changed."));
    return;
  }
  if (before && before->lo == to.black->lo && before->hi == to.black->hi) return;  // nothing new to say
  log_channel("app")->info(
      "true black: source black {:.4f} nit, steps 1 and 2 {:.4f} and {:.4f} nit; 0 below {:.4f}, toe "
      "up to {:.4f} nit",
      (*nits)[0], (*nits)[1], (*nits)[2], to.black->lo, to.black->hi);
  to.ui.set_black_status(
      i18n::tr_format("True black: 0 below {:.4f} nit, toe up to {:.4f} nit (source black was {:.4f} nit).",
                      to.black->lo, to.black->hi, (*nits)[0]));
}

}  // namespace kirari::app::play
