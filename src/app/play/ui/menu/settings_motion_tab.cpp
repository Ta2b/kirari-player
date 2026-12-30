// The Video > Interpolation tab of the settings menu (settings_chain_tabs.h): the multiplier, the Auto, the
// level and its options; in Advanced, GMFSS and the trials. The Export tab takes it back (exporting) for the
// export's chain.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/engines/drba_model.h"
#include "app/play/export/export_job.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/card_advice.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/menu/vrr_advice.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/source_fit.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

namespace {

// --- Option checkboxes ---

// The Catmull-Rom warp (PlaySettings::cubic_warp): on by default.
void cubic_warp_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Sharper in-between frames"), d.cubic_warp, panel::defaults().cubic_warp,
      {.body = i18n::tr("In-between frames keep finer lines: the picture is moved with a sharper filter "
                        "(Catmull-Rom). Speed: slight cost. Quality impact: minor gain. Recommended: on. "
                        "RIFE only."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife, i18n::tr("RIFE only"))});
}

// Fewer RIFE passes on strong pairs (PlaySettings::strong_middle): a trial, off by default.
void strong_middle_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Reuse the middle frame on long pans"), d.strong_middle, panel::defaults().strong_middle,
      {.body = i18n::tr("Long pans are made faster by reusing the middle in-between frame for its "
                        "neighbors. A trial. Speed: 3 RIFE passes instead of 5 on a long pan at 144 Hz; the "
                        "playback time saved is not measured. Quality impact: −0.26 to +0.46 dB on average "
                        "against computing each frame (40 sequences of a series), no worse on long pans than "
                        "on calm ones. Recommended: off. RIFE with Keep poses only."),
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife && poses_kept(d),
                                    i18n::tr("RIFE with Keep poses only"))});
}

// --- Chain state and levels ---

// The real state of DistilDRBA in the open chain: fused or whole, motion variant, and why it is not fused
// when the checkbox is ticked.
void drba_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  const OpenedChain* chain = choices.chain();
  if (chain == nullptr || !chain->drba) return;
  note(chain->drba_fused ? i18n::tr("DistilDRBA is running: fused engines.")
                         : i18n::tr("DistilDRBA is running: whole network."));
  if (chain->drba_motion && chain->span) note(i18n::tr("Motion variant: one SPAN pass per source frame."));
  if (chain->drba_fused || !d.drba_fused) return;
  if (!chain->drba_fused_capable) {
    note(i18n::tr("Not fused: this engine cannot run it fused."));
  } else if (chain->drba_fused_refused) {
    note(i18n::tr_format("Not fused: the fused engines were refused ({}); details in the log.",
                         visible_error(Refusal{*chain->drba_fused_refused, ""})));
  } else {
    note(i18n::tr("Not fused: the fused engines were refused (see the log)."));
  }
}

// Fused RIFE requested then refused: the checkbox stays ticked, the panel says what is running.
void rife_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  const OpenedChain* chain = choices.chain();
  if (chain == nullptr || !d.rife_fused || !chain->rife_fused_refused) return;
  note(i18n::tr_format("RIFE is not fused: the fused engines were refused ({}); details in the log.",
                       visible_error(Refusal{*chain->rife_fused_refused, ""})));
}

void fused_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  drba_state_notes(d, choices);
  rife_state_notes(d, choices);
}

bool gmfss_available(const SettingsChoices& choices) {
  return !choices.gmfss_versions.empty();
}

void gmfss_state_note(const PlaySettings& d, const SettingsChoices& choices) {
  const auto* chain = choices.chain();
  if (chain == nullptr || !chain->loaded || choices.gmfss_loaded || !choices.rife_loaded) return;
  const auto& loaded = *chain->loaded;
  if (d.motion_engine != loaded.motion_engine) return;
  if (loaded.motion_engine == MotionEngine::Gmfss)
    note(i18n::tr("GMFSS could not load for this video. RIFE is running instead."));
}

// GMFSS has no lighter setting: the working size decides how many frames it makes. Whole player on an L4 held
// at 900 MHz (about an RTX 4060), small SPAN and HDR grade in 4K: 32 frames per second in motion at 1080p of
// work, 42 at 720p, 54 at 540p. The choice stays with the user, the note advises it.
void gmfss_work_note(const PlaySettings& d, const SettingsChoices& choices) {
  if (d.motion_engine != MotionEngine::Gmfss || choices.source_height <= 0) return;
  const PlaySettings played = fit_upscaling(d, choices.source_hdr);
  if (chain_work_size(played, choices.source_width, choices.source_height).height <= 720) return;
  note(
      i18n::tr("GMFSS is the heaviest engine: a lower working resolution gives it many more frames per "
               "second (Upscaling > Working resolution, 720p or 540p)."));
}

void gmfss_notes(const PlaySettings& d, const SettingsChoices& choices) {
  gmfss_state_note(d, choices);
  gmfss_work_note(d, choices);
  // Without matrix units, GMFSS does not keep up with playback (SettingsChoices::slow_networks).
  if (d.motion_engine == MotionEngine::Gmfss && choices.slow_networks)
    note(
        i18n::tr("GMFSS is too slow for playback on this card, which has no matrix units; it remains useful "
                 "for export."));
}

// The choice is shown: its engine is offered here, its model there.
bool level_present(const InterpChoice& choice, const SettingsChoices& choices) {
  if (!offered(choice.engine)) return false;
  if (choice.engine == MotionEngine::Gmfss && !gmfss_available(choices)) return false;
  if (choice.engine == MotionEngine::DistilDrba) return choices.distil_drba_available;
  if (choice.engine == MotionEngine::Rife)
    return std::ranges::find(choices.rife_models, choice.rife_model) != choices.rife_models.end();
  return true;
}

// --- The engine and its version ---

// Interpolation on, at a chosen engine: the Auto during playback, ×2 at export until the multiplier is set.
void turn_on(PlaySettings& d, bool exporting) {
  d.rife_auto = !exporting;
  d.rife_factor = exporting ? 2 : kAutoFactor;
  d.rife_factor_den = 1;
}
void turn_off(PlaySettings& d) {
  d.rife_auto = false;
  d.rife_factor = 0;
  d.rife_factor_den = 1;
}

// The RIFE model that applies: the default one stands for a name this machine does not have.
const std::string& rife_now(const PlaySettings& d, const SettingsChoices& choices) {
  const bool here =
      choices.default_rife_model.empty() || std::ranges::contains(choices.rife_models, d.rife_model);
  return here ? d.rife_model : choices.default_rife_model;
}

const char* engine_description(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::DistilDrba:
      return i18n::tr(
          "Keeps the rhythm of the animation: characters drawn on twos hold their poses while the background "
          "moves. Solid on fine repeating patterns (bars, grids). Lighter than RIFE when the picture moves; "
          "on calm scenes, up to ×5. One frame of delay.");
    case MotionEngine::Gmfss:
      return i18n::tr(
          "The finest in-between frames, with the cleanest lines on large motion. Very heavy, meant for "
          "strong graphics cards: on a mid-range card it may not keep up in real time (a message says so), "
          "where DistilDRBA does.");
    default:
      return i18n::tr("Follows the motion from one frame to the next, with fine lines: the all-rounder.");
  }
}

// Off or an engine, at the top of the tab. An engine keeps its version for the next time it is chosen, as Off
// keeps the engine.
void interpolation_choice(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  constexpr int kOff = -1;
  const CardAdvice card = card_advice(d, choices, exporting);
  std::array<std::string, 4> texts;
  std::array<panel::Option<int>, 4> engines{};
  std::size_t count = 0;
  const auto add = [&](int value, const char* name, std::string text, bool advised) {
    texts[count] = std::move(text);
    engines[count] = {.value = value, .name = name, .text = texts[count], .advised = advised};
    ++count;
  };
  add(kOff, i18n::tr("Off##engine"), "", !card.interpolates);
  for (const MotionEngine engine : {MotionEngine::DistilDrba, MotionEngine::Rife, MotionEngine::Gmfss}) {
    const auto here = [&](const InterpChoice& each) {
      return each.engine == engine && level_present(each, choices);
    };
    if (!std::ranges::any_of(kInterpLevels, here)) continue;
    std::string text = engine_description(engine);
    if (engine == MotionEngine::Gmfss && choices.slow_networks)
      text += std::string(" ") + i18n::tr("Too slow for playback on this card.");
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
    add(static_cast<int>(engine), label(engine).data(), std::move(text),
        card.interpolates && engine == MotionEngine::Rife);
  }
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool rate_fits = !exporting || anime_rate(choices.source_fps);
  const bool found = choices.rife_available || choices.rife_loaded || d.motion_engine == MotionEngine::Gmfss;
  const bool on = now.num > now.den && choices.interpolates() && rate_fits && found;
  int chosen = on ? static_cast<int>(d.motion_engine) : kOff;
  const int before = chosen;
  if (!panel::choice(
          i18n::tr("Engine"), chosen, before, std::span<const panel::Option<int>>(engines.data(), count),
          {.title = i18n::tr("Interpolation"),
           .body = std::string(i18n::tr(
                       "Adds frames between the video's own frames for smoother motion, as many as the "
                       "display and the graphics card allow. From lightest to heaviest; each engine has its "
                       "strengths, the heaviest is not best everywhere.")) +
                   " " + advice_line(card, Advised::InterpolationLevel),
           .apply = panel::Apply::Reload,
           .unavailable = !choices.interpolates()
                              ? i18n::tr("no interpolation model found")
                              : panel::unless(rate_fits, i18n::tr("not an anime frame rate"))}))
    return;
  if (chosen == kOff) return turn_off(d);
  d.motion_engine = static_cast<MotionEngine>(chosen);
  if (now.num <= now.den) turn_on(d, exporting);
}

// The version of RIFE: shown when this machine has a choice to make.
void rife_version_choice(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const CardAdvice card = card_advice(d, choices, exporting);
  std::vector<panel::Option<std::string_view>> versions;
  for (const InterpChoice& each : kInterpLevels) {
    if (each.engine != MotionEngine::Rife || !level_present(each, choices)) continue;
    const bool lite = each.level == InterpLevel::Rife422Lite;
    versions.push_back(
        {.value = each.rife_model,
         .name = lite ? "4.22 lite" : "4.25",
         // Which one suits this card is said once, by the advice line (card_advice.h).
         .text = lite ? i18n::tr("The lightest RIFE, with fine lines.")
                      : i18n::tr("The most precise RIFE, slightly heavier than RIFE 4.22 lite."),
         .advised = card.interpolates && each.rife_model == card.rife_model});
  }
  // A model put in the folder by hand is named, and gives way to the two others.
  const std::string& current = rife_now(d, choices);
  std::string_view chosen = current.empty() ? std::string_view(choices.default_rife_model) : current;
  const std::string other = rife_label(current);
  if (!std::ranges::contains(versions, chosen, &panel::Option<std::string_view>::value))
    versions.push_back({.value = chosen, .name = other.c_str()});
  if (versions.size() < 2) return;
  if (panel::choice(i18n::tr("Version"), chosen, std::string_view(chosen),
                    std::span<const panel::Option<std::string_view>>(versions),
                    {.body = i18n::tr("The RIFE network that draws the in-between frames.") +
                             std::string(" ") + advice_line(card, Advised::InterpolationLevel),
                     .apply = panel::Apply::Reload}))
    d.rife_model = chosen == choices.default_rife_model ? std::string() : std::string(chosen);
}

// --- GMFSS version ---

const char* version_description(GmfssVersion version) {
  switch (version) {
    case GmfssVersion::FortunaUnion:
      return i18n::tr("The original, tested the longest. Every size, with CUDA or Vulkan.");
    case GmfssVersion::AnimeRun:
      return i18n::tr("Newer training, same cost. More green tint on some flashes. On trial.");
    case GmfssVersion::NeuFlow:
      return i18n::tr(
          "The lightest: about 35 % less work at ×2, 12 % at ×7 (NVIDIA L4, 1080p). CUDA only, up to 2560 × "
          "1080. On trial.");
  }
  return "";
}

// The version of GMFSS, under the engine: shown when there is a choice to make.
void gmfss_version_choice(PlaySettings& d, const SettingsChoices& choices) {
  if (choices.gmfss_versions.size() < 2) return;
  std::vector<panel::Option<GmfssVersion>> versions;
  versions.reserve(choices.gmfss_versions.size());
  for (const GmfssVersion version : choices.gmfss_versions) {
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
    const char* const name = label(version).data();
    versions.push_back({.value = version, .name = name, .text = version_description(version)});
  }
  panel::choice(i18n::tr("Version"), d.gmfss_version, panel::defaults().gmfss_version,
                std::span<const panel::Option<GmfssVersion>>(versions),
                {.body = i18n::tr("The networks that follow the motion and draw the in-between frames. "
                                  "Playback resumes at the same spot, to compare them on one scene. "
                                  "Recommended: Fortuna Union, or NeuFlow v2 if the card can't keep up."),
                 .apply = panel::Apply::Reload});
}

// The version of the engine in service, of those that have several.
void version_choice(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  if (d.motion_engine == MotionEngine::Rife) rife_version_choice(d, choices, exporting);
  if (d.motion_engine == MotionEngine::Gmfss) gmfss_version_choice(d, choices);
}

// --- Held drawings ---

// Held drawings (two, three frames per drawing) with RIFE and GMFSS: one choice for two checkboxes that
// excluded each other, "Keep poses" (keep_poses) and "Smooth held drawings" (smooth_drawings, which wins).
enum class HeldDrawings : std::uint8_t { Keep, Smooth, Plain };

HeldDrawings held_of(const PlaySettings& d) {
  if (d.smooth_drawings) return HeldDrawings::Smooth;
  return d.keep_poses ? HeldDrawings::Keep : HeldDrawings::Plain;
}

void set_held(PlaySettings& d, HeldDrawings held) {
  d.keep_poses = held == HeldDrawings::Keep;
  d.smooth_drawings = held == HeldDrawings::Smooth;
}

void held_drawings_choice(PlaySettings& d) {
  const std::array<panel::Option<HeldDrawings>, 3> ways{{
      {HeldDrawings::Keep, i18n::tr("Keep poses"),
       i18n::tr("Characters animated on twos keep their rhythm while the background moves. Speed: slightly "
                "faster (held poses skip a pass).")},
      {HeldDrawings::Smooth, i18n::tr("Smooth"),
       i18n::tr("A drawing held for 2 to 6 frames glides into the next one. Changes the timing of the "
                "animation and reads more frames ahead.")},
      {HeldDrawings::Plain, i18n::tr("Plain warp"), i18n::tr("Every frame is interpolated the same way.")},
  }};
  HeldDrawings held = held_of(d);
  if (panel::choice(
          i18n::tr("Held drawings"), held, held_of(panel::defaults()), std::span(ways),
          {.body = i18n::tr("How RIFE and GMFSS treat drawings held for several frames. Recommended: Keep "
                            "poses."),
           .apply = panel::Apply::Reload,
           .unavailable =
               panel::unless(treats_held_drawings(d.motion_engine), i18n::tr("RIFE and GMFSS only"))}))
    set_held(d, held);
}

// --- Limit, VRR and cadence ---

// The interpolation's frames-per-second limit: a slider up to the screen's refresh rate, as in games, and the
// sentence that says where the Auto stops.
void fps_limit_row(PlaySettings& d, const SettingsChoices& choices) {
  // At the very top, the screen's maximum: auto_cap is 0 and follows the screen if it changes. Below it, only
  // limits play.toml accepts, whatever the screen.
  const int screen = choices.display_hz > 0.0 ? static_cast<int>(std::lround(choices.display_hz)) : 240;
  const int top = std::min(screen, kAutoCapMax);
  // From the lowest cap play.toml accepts: a cap of 30 is shown as 30, not as the rail's first notch.
  const int bottom = std::min(kAutoCapMin, top);
  int shown = d.auto_cap == 0 ? top : std::clamp(d.auto_cap, bottom, top);
  const std::string at_most = i18n::tr_format("Max ({} fps)", screen);
  const std::string value = shown >= top ? at_most : i18n::tr_format("{} fps", shown);
  // The value is written at the end of the rail: the panel holds the label column (left), without a field.
  const std::string id = panel::left_of_slider(i18n::tr("FPS limit"), at_most);
  ImGui::SetNextItemWidth(-1.0F);
  {
    const panel::BoldIf bold(d.auto_cap != panel::defaults().auto_cap);
    if (panel::slider_int(id.c_str(), &shown, bottom, top, value, ImGuiSliderFlags_AlwaysClamp, at_most))
      d.auto_cap = shown >= top ? 0 : shown;
  }
  panel::reset_on_right_click(d.auto_cap, panel::defaults().auto_cap);
  panel::tip(i18n::tr("FPS limit"),
             i18n::tr("The highest frame rate interpolation aims for; a lower limit saves power and heat. "
                      "Recommended: the display maximum."));
  // The Stable cadence holds each frame for a whole number of refreshes; the limit is rounded.
  if (d.steady_pacing && d.auto_cap > 0 && choices.display_hz > 0.0) {
    const double steady = core::steady_cap_fps(choices.display_hz, d.auto_cap);
    if (std::abs(steady - d.auto_cap) >= 0.5)
      note(i18n::tr_format("Steady pacing rounds this limit to {:.1f} fps (whole refreshes per frame).",
                           steady));
  }
}

// The Auto above ×1: what the screen's VRR allows it, and how to arm it.
void vrr_notes(const SettingsChoices& choices) {
#ifdef _WIN32
  constexpr bool windows = true;
#else
  constexpr bool windows = false;
#endif
  switch (vrr_advice(choices.display_vrr, choices.display_vrr_armed, choices.window_fullscreen, windows)) {
    case VrrAdvice::None:
      break;
    case VrrAdvice::Unavailable:
      note(i18n::tr("Without VRR, motion may judder at a fixed refresh rate."));
      panel::tip(i18n::tr("VRR unavailable: turn on G-Sync / FreeSync / Adaptive Sync to avoid judder."));
      break;
    case VrrAdvice::TurnedOff:
      note(i18n::tr("VRR is turned off by the system: motion may judder."));
      // Windows's own "Variable refresh rate" switch only serves DirectX 10 and 11 games: G-SYNC and
      // FreeSync are set in the driver's panel.
      panel::tip(windows ? i18n::tr("VRR is off for this window: turn on G-SYNC for windowed and full screen "
                                    "mode (NVIDIA Control Panel) or FreeSync (AMD Software: Adrenalin).")
                         : i18n::tr("VRR is off in the system: turn on adaptive sync (KDE: Display > "
                                    "Adaptive sync)."));
      break;
    case VrrAdvice::FullScreenOnly:
      note(i18n::tr("VRR only works in full screen here: motion may judder in a window."));
      break;
  }
}

// A fixed factor during playback (command line): the line shows it and brings it back to the Auto. In Auto,
// nothing: the Auto targets the presentation instants (core/free_rate.h), without another mode.
void fixed_choice(PlaySettings& d) {
  const std::string fixed = i18n::tr_format("Fixed ({})", factor_text(factor_of(d)));
  const std::array<panel::Option<bool>, 2> modes{
      {{.value = true, .name = i18n::tr("Auto")}, {.value = false, .name = fixed.c_str()}}};
  if (!panel::choice(
          i18n::tr("Mode"), d.rife_auto, true, std::span<const panel::Option<bool>>(modes),
          {.body = i18n::tr("Auto renders each frame for the moment it is shown and repeats the "
                            "previous one when the graphics card falls behind. Recommended: Auto.")}))
    return;
  d.rife_factor = kAutoFactor;
  d.rife_factor_den = 1;
}

// In Auto, cutting interpolation when the card does not keep up (motion_cut.h); greyed with a fixed factor.
void keep_up_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Turn off if the graphics card can't keep up"), d.auto_off, panel::defaults().auto_off,
      {.body = i18n::tr("If the card can't keep up for about 10 s, interpolation stops for this video "
                        "and upscaling keeps running, instead of stuttering. Recommended: on. Auto only."),
       .unavailable = panel::unless(d.rife_auto, i18n::tr("Auto mode only"))});
}

// In Auto, the cadence when the card does not hold each refresh (FreeInputs::steady).
void pacing_choice(PlaySettings& d) {
  const std::array<panel::Option<bool>, 2> modes{{
      {true, i18n::tr("Steady"),
       i18n::tr("Each frame stays on screen for the same number of refreshes: a lower but even rate, for "
                "when the card is far below the display's rate.")},
      {false, i18n::tr("Highest rate"),
       i18n::tr("As many frames as the card can render, at slightly uneven intervals. Recommended.")},
  }};
  panel::choice(i18n::tr("Frame pacing"), d.steady_pacing, panel::defaults().steady_pacing, std::span(modes),
                {.body = i18n::tr("What to show when the card can't render every refresh. No effect with "
                                  "VRR.")});
}

// During playback. "Off" is a fixed factor of zero: the pacing stays there, greyed, for when it is on again.
void playback_rate(PlaySettings& d, const SettingsChoices& choices, bool on) {
  if (d.rife_auto || !on)
    pacing_choice(d);
  else
    fixed_choice(d);
  ImGui::BeginDisabled(!d.rife_auto);
  fps_limit_row(d, choices);
  ImGui::EndDisabled();
  keep_up_checkbox(d);
}

// The export's multiplier: always fixed, independent of the screen. The row stops at ×8; play.toml and the
// command line take up to ×10 (limits::kRifeFactor), shown when it is the current one.
void multiplier_choice(PlaySettings& d, double source_fps) {
  constexpr std::array<Factor, 8> kFactors{{{.num = 3, .den = 2},
                                            {.num = 2, .den = 1},
                                            {.num = 3, .den = 1},
                                            {.num = 4, .den = 1},
                                            {.num = 5, .den = 1},
                                            {.num = 6, .den = 1},
                                            {.num = 7, .den = 1},
                                            {.num = 8, .den = 1}}};
  std::array<std::string, kFactors.size() + 1> names;
  std::array<panel::Option<Factor>, kFactors.size() + 1> factors{};
  std::size_t count = 0;
  const auto add = [&](Factor factor) {
    names[count] = factor_text(factor);
    factors[count] = {.value = factor,
                      .name = names[count].c_str(),
                      .advised = factor == Factor{.num = kDefaultRifeFactor, .den = 1}};
    ++count;
  };
  for (const Factor factor : kFactors) add(factor);
  Factor chosen = export_factor(d, source_fps);
  if (chosen.num > chosen.den && !std::ranges::contains(kFactors, chosen)) add(chosen);
  if (!panel::choice(
          i18n::tr("Multiplier"), chosen, Factor(chosen),
          std::span<const panel::Option<Factor>>(factors.data(), count),
          {.body = i18n::tr("How many frames the export makes for each source frame: ×2 doubles the frame "
                            "rate. Export skips no frame: a moving pair costs one pass per created frame. "
                            "Recommended: ×3 (72 fps from 24).")}))
    return;
  d.rife_factor = chosen.num;
  d.rife_factor_den = chosen.den;
  d.rife_auto = false;
}

}  // namespace

// --- Load notes ---

namespace {

// What the card will struggle to hold: DistilDRBA beyond ×5 on calm pairs, which RIFE plays in one pass, and
// 4K output; what that single pass costs.
void load_notes(const PlaySettings& d, const SettingsChoices& choices, Factor now, bool exporting) {
  // In Auto, rife_factor is only a switch: the notes judge the factor the display really takes.
  if (d.rife_auto && !exporting)
    now = Factor{.num = top_factor(d, choices.display_hz, choices.source_fps), .den = 1};
  // 4K output: a 1080p (or larger) source without reduction, upscaled by SPAN.
  const bool four_k = d.upscale && (d.work_height == 0 || d.work_height >= choices.source_height) &&
                      choices.source_height >= 1080;
  if (d.motion_engine == MotionEngine::DistilDrba && now.num > 5 * now.den) {
    note(
        i18n::tr("On calm scenes, RIFE is lighter above ×5; when the picture moves, DistilDRBA is lighter at "
                 "any multiplier."));
  }
  // The limits of live playback do not apply at export.
  if (!exporting && four_k && now.num >= 3 * now.den) {
    note(i18n::tr(
        "4K output: ×3 and above need a high-end GPU. A 720p working resolution lightens everything."));
  }
  // A calm pair takes a single RIFE pass (kernels/spec/warp.h, kSingleRunMotion720): a trade-off said with
  // its measured loss and the pass time it saves (docs/interpolation.md), where it applies, beyond ×2.
  if (d.motion_engine == MotionEngine::Rife && now.num > 2 * now.den) {
    note(
        i18n::tr("Beyond ×2, a calm pair takes one RIFE pass at the middle and the other in-between frames "
                 "follow its motion: about 0.3 dB less on average, 8 dB on the worst frame measured, for one "
                 "pass instead of one per frame (4.2 ms each at 1080p on an RTX 4070 Ti)."));
  }
}

// The real cap takes the screen, the source and the mode into account.
void auto_limit_note(const PlaySettings& d, const SettingsChoices& choices) {
  note(i18n::tr_format("Here interpolation goes up to ×{} ({:.0f} fps limit).",
                       top_factor(d, choices.display_hz, choices.source_fps),
                       core::auto_limit_hz(choices.display_hz, d.auto_cap)));
}

}  // namespace

// --- The tab ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
void fluidity_tab(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den && choices.interpolates();
  // Two boxes, as in Dolphin: what interpolation makes (model, held drawings, motion), then the cadence and
  // what happens if the card does not keep up. Off, everything else is greyed.
  if (panel::begin_boxes(1.3F)) {  // the models side by side
    panel::next_box();
    section(i18n::tr("Interpolation"));
    // The chain only turns it on at an anime frame rate (source_fit.h): the choice stays, for the next video.
    if (choices.source_fps > 0.0 && motion_off_for_rate(d, choices.source_fps))
      note(i18n::tr_format("Off for this video: {:.2f} fps is not an anime frame rate (23.976 to 30).",
                           choices.source_fps));
    interpolation_choice(d, choices, exporting);
    ImGui::BeginDisabled(!on);
    version_choice(d, choices, exporting);
    held_drawings_choice(d);
    cubic_warp_checkbox(d);
    ImGui::EndDisabled();
    panel::next_box();
    section(i18n::tr("Frame rate"));
    ImGui::BeginDisabled(!on);
    if (exporting) {
      multiplier_choice(d, choices.source_fps);
    } else {
      playback_rate(d, choices, on);
    }
    ImGui::EndDisabled();
    panel::end_boxes();
  }
  if (on && d.rife_auto && !exporting && choices.display_hz > 0.0 && choices.source_fps > 0.0)
    auto_limit_note(d, choices);
  if (on && !exporting) vrr_notes(choices);
  if (exporting && on) {
    note(i18n::tr("Export skips no frame: a moving pair costs one pass per created frame."));
  } else if (now.num > 4 * now.den && !d.rife_auto && d.motion_engine == MotionEngine::Rife) {
    note(
        i18n::tr("Above ×4 a pair that moves fast needs a RIFE pass per created frame; a fast GPU is needed "
                 "or frames are skipped."));
  }
  if (!choices.interpolates())
    note(i18n::tr("No interpolation model found: put a RIFE model in the models folder."));
  if (d.motion_engine == MotionEngine::DistilDrba && !choices.distil_drba_available) {
    note(i18n::tr_format("DistilDRBA model not found in {} ({}); RIFE is used instead.", choices.rife_folder,
                         kDistilDrbaFile));
  }
  fused_state_notes(d, choices);
  if (on && !exporting) gmfss_notes(d, choices);
  load_notes(d, choices, now, exporting);
}

// --- The Advanced section ---

// The tab's Advanced section: the trials, each with its date in the registry (trial_options.h). The fused
// engines, the precision and the warp order have no place in the menu: their default setting is the right one
// everywhere, and play.toml no longer keeps the fused engines or the warp order.
void motion_advanced(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den && choices.interpolates();
  ImGui::BeginDisabled(!on);
  section(i18n::tr("Trials"));
  strong_middle_checkbox(d);
  panel::end_group();
  ImGui::EndDisabled();
}

}  // namespace kirari::app::play
