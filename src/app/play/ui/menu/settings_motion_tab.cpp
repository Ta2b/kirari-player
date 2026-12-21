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
#include "app/play/engines/gmfss_model.h"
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

// The default values: a setting that departs from them is written in bold (panel::check).
const PlaySettings kDefaults{};

// --- Option checkboxes ---

// The Catmull-Rom warp (PlaySettings::cubic_warp): on by default.
void cubic_warp_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Sharper in-between frames"), d.cubic_warp, kDefaults.cubic_warp,
      {.body = i18n::tr("In-between frames keep finer lines: the picture is moved with a sharper filter "
                        "(Catmull-Rom). Speed: about −3 %. Quality impact: minor gain. Recommended: on. "
                        "RIFE only."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife, i18n::tr("RIFE only"))});
}

// --- Motion precision ---

// Why the setting is greyed, or empty if it applies. GMFSS only reduces its motion in native CUDA: under
// Vulkan, its GMFlow keeps the graph's size.
std::string_view motion_precision_refusal(const PlaySettings& d, bool already_small, bool on_cuda) {
  const bool gmfss = d.motion_engine == MotionEngine::Gmfss;
  if (d.motion_engine == MotionEngine::DistilDrba || d.motion_engine == MotionEngine::Rife || gmfss) {
    if (already_small) return i18n::tr("working resolution below 1080p");
    if (gmfss && !on_cuda) return i18n::tr("GMFSS with the CUDA engine only");
    return {};
  }
  return i18n::tr("RIFE, DistilDRBA or GMFSS only");
}

// A single setting for motion estimated at a smaller size: Full (the working size), 720p (motion_720p, all
// pairs), or 720p and RIFE's fast pairs at half size (pair_scale as well). Active from 1080 working lines:
// below, the difference with 720p is too small to be worth the loss; the third notch is only for RIFE.
void motion_precision_combo(PlaySettings& d, const SettingsChoices& choices) {
  const bool already_small = choices.source_height > 0 &&
                             chain_work_size(d, choices.source_width, choices.source_height).height < 1080;
  const bool rife = d.motion_engine == MotionEngine::Rife;
  const std::string_view why =
      motion_precision_refusal(d, already_small, choices.engine_in_use == core::EngineId::Cuda);
  const std::array<const char*, 3> names{i18n::tr("Full"), i18n::tr("720p"),
                                         i18n::tr("720p, lighter on fast motion")};
  const std::size_t now = d.pair_scale ? 2 : d.motion_720p ? 1 : 0;
  ImGui::BeginDisabled(!why.empty());
  bool open = false;
  {
    const panel::BoldIf bold(now != 0);
    open = ImGui::BeginCombo(panel::left(i18n::tr("Motion precision")).c_str(), names[now]);
  }
  if (open) {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (i == 2 && !rife) continue;
      if (panel::option(names[i], i == now)) {
        d.motion_720p = i >= 1;
        d.pair_scale = i == 2;
      }
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  if (why.empty() && now != 0 && ImGui::BeginPopupContextItem()) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      d.motion_720p = false;
      d.pair_scale = false;
    }
    ImGui::EndPopup();
  }
  const std::array<panel::ChoiceLine, 3> lines{{
      {.name = names[0],
       .text = i18n::tr("Motion is estimated at the working size: the most precise. Recommended.")},
      {.name = names[1],
       .text = i18n::tr("Motion is estimated on a 720p copy for every pair; the warp keeps the working "
                        "size. Less precise fine motion, slow pans can waver; the GPU time saved is not "
                        "measured yet.")},
      {.name = names[2],
       .text = i18n::tr("As 720p, and fast pairs are estimated at half that size: the loss shows on fast "
                        "motion in playback; the GPU time saved is not measured yet. RIFE only.")},
  }};
  panel::tip(
      i18n::tr("Motion precision"),
      i18n::tr("Estimates motion on a smaller copy of the picture to save card time; the in-between frames "
               "keep the working size. From 1080p of work, with RIFE, DistilDRBA and GMFSS (GMFSS with the "
               "CUDA engine only)."),
      panel::Apply::Reload, why, lines);
}

// Fewer RIFE passes on strong pairs (PlaySettings::strong_middle): a trial, off by default.
void strong_middle_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Reuse the middle frame on long pans"), d.strong_middle, kDefaults.strong_middle,
      {.body = i18n::tr("Long pans are made faster by reusing the middle in-between frame for its "
                        "neighbors, which are then a little less accurate. A trial. Speed: 3 RIFE passes "
                        "instead of 5 on a long pan at 144 Hz, not measured in playback. Quality impact: "
                        "not measured yet. Recommended: off. RIFE with Keep poses only."),
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife && poses_kept(d),
                                    i18n::tr("RIFE with Keep poses only"))});
}

// --- Chain state and levels ---

std::string motion_description(const InterpChoice& choice) {
  switch (choice.level) {
    case InterpLevel::DistilDrba:
      return i18n::tr(
          "Keeps the rhythm of the animation: characters drawn on twos hold their poses while the background "
          "moves. Solid on fine repeating patterns (bars, grids). Lighter than RIFE up to ×5, heavier above. "
          "One frame of delay.");
    case InterpLevel::Rife422Lite:
      // Which RIFE suits this card is said once, by the list's advice line (card_advice.h), from its tier.
      return i18n::tr("The lightest RIFE, with fine lines.");
    case InterpLevel::Rife425:
      return i18n::tr("The most precise RIFE, for about 15 % more computation than RIFE 4.22 lite.");
    case InterpLevel::GmfssUnion:
      return i18n::tr(
          "The finest in-between frames, with the cleanest lines on large motion. Very heavy, meant for "
          "strong graphics cards: on a mid-range card it may not keep up in real time (a message says so), "
          "where DistilDRBA does.");
  }
  return {};
}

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

// The model's name in the list: the models by their name, not by level.
std::string level_name(InterpLevel level) {
  switch (level) {
    case InterpLevel::DistilDrba:
      return std::string("DistilDRBA v2 lite");
    case InterpLevel::Rife422Lite:
      return std::string("RIFE 4.22 lite");
    case InterpLevel::Rife425:
      return std::string("RIFE 4.25");
    case InterpLevel::GmfssUnion:
      return std::string("GMFSS Fortuna Union");
  }
  return {};
}

bool gmfss_available(const SettingsChoices& choices) {
  return choices.gmfss_available;
}

bool interpolation_available(const SettingsChoices& choices) {
  return choices.rife_available || gmfss_available(choices) || choices.rife_loaded;
}

void gmfss_state_note(const PlaySettings& d, const SettingsChoices& choices) {
  const auto* chain = choices.chain();
  if (chain == nullptr || !chain->loaded || choices.gmfss_loaded || !choices.rife_loaded) return;
  const auto& loaded = *chain->loaded;
  if (d.motion_engine != loaded.motion_engine) return;
  if (loaded.motion_engine == MotionEngine::Gmfss)
    note(i18n::tr("GMFSS could not load for this video. RIFE is running instead."));
}

// GMFSS estimates motion at half the working size, without a lighter setting: above a 720p working size, it
// only holds real time on a very large card (1080p at ×2: 71 ms per source frame on an RTX 4070 Ti, for 41.7
// ms at 24 fps). The choice stays with the user, the note advises it.
void gmfss_work_note(const PlaySettings& d, const SettingsChoices& choices) {
  if (d.motion_engine != MotionEngine::Gmfss || choices.source_height <= 0) return;
  if (chain_work_size(d, choices.source_width, choices.source_height).height <= 720) return;
  note(
      i18n::tr("GMFSS above 720p of work needs a very strong card: if playback stutters, choose 720p in "
               "Upscaling > Working resolution."));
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

// The levels of the Interpolation list; choosing a level when it is off turns it on.
template <class Text>
void level_items(PlaySettings& d, const SettingsChoices& choices, bool exporting, bool on,
                 std::optional<InterpLevel> level_now, const Text& level_text) {
  for (const InterpChoice& choice : kInterpLevels) {
    if (!level_present(choice, choices)) continue;
    std::string item = level_text(choice);
    if (choice.engine == MotionEngine::Gmfss && choices.slow_networks) item += i18n::tr(" (too slow here)");
    if (panel::option(item.c_str(), on && level_now == choice.level)) {
      d.motion_engine = choice.engine;
      if (choice.engine == MotionEngine::Rife)
        d.rife_model =
            choice.rife_model == choices.default_rife_model ? std::string() : std::string(choice.rife_model);
      if (!on) {
        // During playback, the Auto up to ×10; at export, ×2 until the multiplier is set.
        d.rife_auto = !exporting;
        d.rife_factor = exporting ? 2 : core::kAutoMaxStep;
        d.rife_factor_den = 1;
      }
    }
  }
}

// --- Interpolation list and GMFSS ---

// Interpolation: Off or a level, at the top of the tab. A level turns on the Auto during playback (a fixed
// factor at export); Off keeps the level for the next time.
void interpolation_combo(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const bool chosen_here =
      choices.default_rife_model.empty() || std::ranges::contains(choices.rife_models, d.rife_model);
  const std::string& rife_now = chosen_here ? d.rife_model : choices.default_rife_model;
  const std::optional<InterpLevel> level_now = interp_level(d.motion_engine, rife_now);
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den;
  const auto level_text = [&](const InterpChoice& choice) {
    std::string text = level_name(choice.level);
    if (choice.engine == MotionEngine::Rife && choice.rife_model == choices.default_rife_model)
      text += i18n::tr(" (recommended)");
    return text;
  };
  std::string shown = level_now ? std::string() : rife_label(rife_now);
  if (d.motion_engine != MotionEngine::Rife && !level_now) shown = std::string(label(d.motion_engine));
  for (const InterpChoice& choice : kInterpLevels) {
    if (level_now == choice.level) shown = level_text(choice);
  }
  const bool available = interpolation_available(choices) && (!exporting || anime_rate(choices.source_fps));
  if (!on || !available ||
      (!choices.rife_available && !choices.rife_loaded && d.motion_engine != MotionEngine::Gmfss))
    shown = i18n::tr("Off");
  ImGui::BeginDisabled(!available);
  if (panel::combo(i18n::tr("Interpolation"), shown.c_str())) {
    if (panel::option(i18n::tr("Off"), !on)) {
      d.rife_auto = false;
      d.rife_factor = 0;
      d.rife_factor_den = 1;
    }
    level_items(d, choices, exporting, on, level_now, level_text);
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  // Each offered level, explained in the list's tooltip, from the lightest to the heaviest.
  std::vector<std::string> names;
  std::vector<std::string> texts;
  for (const InterpChoice& choice : kInterpLevels) {
    if (!level_present(choice, choices)) continue;
    names.push_back(level_name(choice.level));
    texts.push_back(motion_description(choice));
  }
  std::vector<panel::ChoiceLine> lines;
  lines.reserve(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) lines.push_back({.name = names[i], .text = texts[i]});
  const std::string body =
      std::string(
          i18n::tr("Adds frames between the video's own frames for smoother motion, as many as the "
                   "display and the graphics card allow. Listed roughly from lightest to heaviest; each "
                   "model has its strengths, the heaviest is not best everywhere.")) +
      " " + advice_line(choices, interpolation_level_advice);
  panel::tip(i18n::tr("Interpolation"), body, panel::Apply::Reload, {}, lines);
}

// --- Held drawings ---

// Held drawings (two, three frames per drawing) with RIFE: one list for two checkboxes that excluded each
// other, "Keep poses" (keep_poses) and "Smooth held drawings" (smooth_drawings, which wins).
enum class HeldDrawings : std::uint8_t { Keep, Smooth, Plain };

HeldDrawings held_of(const PlaySettings& d) {
  if (d.smooth_drawings) return HeldDrawings::Smooth;
  return d.keep_poses ? HeldDrawings::Keep : HeldDrawings::Plain;
}

void set_held(PlaySettings& d, HeldDrawings held) {
  d.keep_poses = held == HeldDrawings::Keep;
  d.smooth_drawings = held == HeldDrawings::Smooth;
}

const char* held_label(HeldDrawings held) {
  switch (held) {
    case HeldDrawings::Keep:
      return i18n::tr("Keep poses");
    case HeldDrawings::Smooth:
      return i18n::tr("Smooth");
    case HeldDrawings::Plain:
      return i18n::tr("Plain warp");
  }
  return i18n::tr("Keep poses");
}

void held_drawings_combo(PlaySettings& d) {
  const HeldDrawings now = held_of(d);
  const HeldDrawings reference = held_of(kDefaults);
  const bool rife = d.motion_engine == MotionEngine::Rife;
  ImGui::BeginDisabled(!rife);
  bool open = false;
  {
    const panel::BoldIf bold(now != reference);
    open = ImGui::BeginCombo(panel::left(i18n::tr("Held drawings")).c_str(), held_label(now));
  }
  if (open) {
    for (const HeldDrawings held : {HeldDrawings::Keep, HeldDrawings::Smooth, HeldDrawings::Plain})
      if (panel::option(held_label(held), held == now)) set_held(d, held);
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  HeldDrawings chosen = now;
  if (rife && panel::reset_on_right_click(chosen, reference)) set_held(d, chosen);
  const std::array<panel::ChoiceLine, 3> lines{{
      {held_label(HeldDrawings::Keep),
       i18n::tr("Characters animated on twos keep their rhythm while the background moves. Speed: slightly "
                "faster (held poses skip a pass).")},
      {held_label(HeldDrawings::Smooth),
       i18n::tr("A drawing held for 2 to 6 frames glides into the next one. Changes the timing of the "
                "animation and reads more frames ahead.")},
      {held_label(HeldDrawings::Plain), i18n::tr("Every frame is interpolated the same way.")},
  }};
  panel::tip(i18n::tr("Held drawings"),
             i18n::tr("How RIFE treats drawings held for several frames. Recommended: Keep poses."),
             panel::Apply::Reload, panel::unless(rife, i18n::tr("RIFE only")), lines);
}

// --- Limit, VRR and cadence ---

// The interpolation's frames-per-second limit: a slider up to the screen's refresh rate, as in games, and the
// sentence that says where the Auto stops.
void fps_limit_row(PlaySettings& d, const SettingsChoices& choices) {
  // At the very top, the screen's maximum: auto_cap is 0 and follows the screen if it changes.
  const int top = choices.display_hz > 0.0 ? static_cast<int>(std::lround(choices.display_hz)) : 240;
  // From the lowest cap play.toml accepts: a cap of 30 is shown as 30, not as the rail's first notch.
  const int bottom = std::min(kAutoCapMin, top);
  int shown = d.auto_cap == 0 ? top : std::clamp(d.auto_cap, bottom, top);
  const std::string value =
      shown >= top ? i18n::tr_format("Max ({} fps)", top) : i18n::tr_format("{} fps", shown);
  // The value is written at the end of the rail: the panel holds the label column (left), without a field.
  const std::string id = panel::left(i18n::tr("FPS limit"));
  ImGui::SetNextItemWidth(-1.0F);
  // The longest text, reserved at the end, so that the rail does not move when the value changes.
  {
    const panel::BoldIf bold(d.auto_cap != kDefaults.auto_cap);
    if (panel::slider_int(id.c_str(), &shown, bottom, top, value)) d.auto_cap = shown >= top ? 0 : shown;
  }
  panel::reset_on_right_click(d.auto_cap, kDefaults.auto_cap);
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

// A fixed factor during playback (command line, calibration, fallback): the line shows it and brings it back
// to the Auto. In Auto, nothing: the Auto targets the presentation instants (core/free_rate.h), without
// another mode.
void fixed_combo(PlaySettings& d) {
  const std::string shown = i18n::tr_format("Fixed ({})", factor_text(factor_of(d)));
  if (ImGui::BeginCombo(panel::left(i18n::tr("Mode")).c_str(), shown.c_str())) {
    if (panel::option(i18n::tr("Auto"), false)) {
      d.rife_auto = true;
      d.rife_factor = core::kAutoMaxStep;
      d.rife_factor_den = 1;
    }
    ImGui::EndCombo();
  }
  panel::tip(i18n::tr("Mode"),
             i18n::tr("Auto renders each frame for the moment it is shown and repeats the "
                      "previous one when the graphics card falls behind. Recommended: Auto."));
}

// In Auto, cutting interpolation when the card does not keep up (motion_cut.h); greyed with a fixed factor.
void keep_up_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Turn off if the graphics card can't keep up"), d.auto_off, kDefaults.auto_off,
      {.body = i18n::tr("If the card can't keep up for about 10 s, interpolation stops for this video "
                        "and upscaling keeps running, instead of stuttering. Recommended: on. Auto only."),
       .unavailable = panel::unless(d.rife_auto, i18n::tr("Auto mode only"))});
}

// In Auto, the cadence when the card does not hold each refresh (FreeInputs::steady).
void pacing_combo(PlaySettings& d) {
  const std::array<panel::Option<bool>, 2> modes{{
      {true, i18n::tr("Steady"),
       i18n::tr("Each frame stays on screen for the same number of refreshes: a lower but even rate, for "
                "when the card is far below the display's rate.")},
      {false, i18n::tr("Highest rate"),
       i18n::tr("As many frames as the card can render, at slightly uneven intervals. Recommended.")},
  }};
  panel::choice(i18n::tr("Frame pacing"), d.steady_pacing, kDefaults.steady_pacing, std::span(modes),
                {.body = i18n::tr("What to show when the card can't render every refresh. No effect with "
                                  "VRR.")});
}

// The export's multiplier: always fixed, independent of the screen.
void multiplier_combo(PlaySettings& d, double source_fps) {
  // A combo box rather than one button per factor: ×1.5 then ×2 to ×8 fit on one line. Up to ×8: beyond that,
  // the profile (core::limits::kInterpFactor) would refuse the rule, and the choice would not survive the
  // next file.
  constexpr std::array<Factor, 9> kFactors{{{.num = 0, .den = 1},
                                            {.num = 3, .den = 2},
                                            {.num = 2, .den = 1},
                                            {.num = 3, .den = 1},
                                            {.num = 4, .den = 1},
                                            {.num = 5, .den = 1},
                                            {.num = 6, .den = 1},
                                            {.num = 7, .den = 1},
                                            {.num = 8, .den = 1}}};
  const auto factor_label = [](Factor factor) {
    if (factor.num <= factor.den) return std::string(i18n::tr("Off"));
    std::string text = factor_text(factor);
    if (factor == Factor{.num = kDefaultRifeFactor, .den = 1}) text += i18n::tr(" (recommended)");
    return text;
  };
  const Factor now = export_factor(d, source_fps);
  const std::string factor_shown = factor_label(now);
  if (ImGui::BeginCombo(panel::left(i18n::tr("Multiplier")).c_str(), factor_shown.c_str())) {
    for (const Factor factor : kFactors) {
      const bool chosen = now == factor || (factor.num == 0 && now.num <= now.den);
      if (panel::option(factor_label(factor).c_str(), chosen)) {
        d.rife_factor = factor.num;
        d.rife_factor_den = factor.den;
        d.rife_auto = false;
      }
    }
    ImGui::EndCombo();
  }
  panel::tip(
      i18n::tr("Multiplier"),
      i18n::tr("How many frames the export makes for each source frame: ×2 doubles the frame rate. Export "
               "skips no frame, so each created frame costs a full pass. Recommended: ×3 (72 fps from 24)."));
}

}  // namespace

// --- Load notes ---

namespace {

// What the card will struggle to hold: DistilDRBA beyond ×5, 4K output, RIFE's 720p copy; RIFE's single pass
// on calm pairs.
void load_notes(const PlaySettings& d, const SettingsChoices& choices, Factor now, bool exporting) {
  // In Auto, rife_factor is only a switch: the notes judge the factor the display really takes.
  if (d.rife_auto && !exporting)
    now = Factor{.num = top_factor(d, choices.display_hz, choices.source_fps), .den = 1};
  // 4K output: a 1080p (or larger) source without reduction, upscaled by SPAN.
  const bool four_k = d.upscale && (d.work_height == 0 || d.work_height >= choices.source_height) &&
                      choices.source_height >= 1080;
  if (d.motion_engine == MotionEngine::DistilDrba && now.num > 5 * now.den) {
    note(i18n::tr("Above ×5 DistilDRBA computes more than RIFE: RIFE 4.22 lite is lighter."));
  }
  // RIFE's 720p copy: the same condition as the chain, on the working size actually played.
  const bool reduced_motion =
      d.motion_engine == MotionEngine::Rife && now.num > now.den && choices.source_height > 0 &&
      rife_motion_reduced(chain_work_size(d, choices.source_width, choices.source_height), d.motion_720p);
  if (exporting) {
    // The limits of live playback do not apply at export.
  } else if (four_k && now.num >= 3 * now.den) {
    note(i18n::tr(
        "4K output: ×3 and above need a high-end GPU. A 720p working resolution lightens everything."));
  } else if (reduced_motion) {
    // The speed gain is not measured: the note says so, without an invented figure.
    note(i18n::tr(
        "Motion is estimated on a 720p copy (Motion precision): slow pans can ripple. Choose Full if "
        "they do."));
  }
  // A calm pair takes a single RIFE pass (kernels/spec/warp.h, kSingleRunMotion720): a trade-off whose loss
  // and gain are not measured yet (docs/interpolation.md), said where it applies, beyond ×2.
  if (d.motion_engine == MotionEngine::Rife && now.num > 2 * now.den) {
    note(
        i18n::tr("Beyond ×2, a calm pair takes one RIFE pass at the middle and the other in-between frames "
                 "follow its motion: neither the loss nor the time saved is measured yet."));
  }
}

// The real cap takes the screen, the source and the mode into account.
void auto_limit_note(const PlaySettings& d, const SettingsChoices& choices) {
  const double limit_hz = core::auto_limit_hz(choices.display_hz, d.auto_cap);
  int gmfss_cap = 0;
  if (d.motion_engine == MotionEngine::Gmfss) {
    gmfss_cap = choices.gmfss_only_auto_cap;
    if (choices.chain() == nullptr && gmfss_available(choices))
      gmfss_cap = gmfss_frame_limit(choices.source_fps);
  }
  if (gmfss_cap > 0) {
    note(i18n::tr_format("GMFSS frame rate limit: {:.0f} fps.", core::auto_limit_hz(limit_hz, gmfss_cap)));
  } else {
    note(i18n::tr_format("Here interpolation goes up to ×{} ({:.0f} fps limit).",
                         top_factor(d, choices.display_hz, choices.source_fps), limit_hz));
  }
}

}  // namespace

// --- The tab ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
void fluidity_tab(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den && interpolation_available(choices);
  // Two boxes, as in Dolphin: what interpolation makes (model, held drawings, motion), then the cadence and
  // what happens if the card does not keep up. Off, everything else is greyed.
  if (panel::begin_boxes()) {
    panel::next_box();
    section(i18n::tr("Interpolation"));
    // The chain only turns it on at an anime frame rate (source_fit.h): the choice stays, for the next video.
    if (choices.source_fps > 0.0 && motion_off_for_rate(d, choices.source_fps))
      note(i18n::tr_format(
          "Off for this video: {:.2f} fps is not an anime frame rate (23.976, 24, 25, 29.97 or 30).",
          choices.source_fps));
    interpolation_combo(d, choices, exporting);
    ImGui::BeginDisabled(!on);
    held_drawings_combo(d);
    motion_precision_combo(d, choices);
    cubic_warp_checkbox(d);
    ImGui::EndDisabled();
    panel::next_box();
    section(i18n::tr("Frame rate"));
    ImGui::BeginDisabled(!on);
    if (exporting) {
      multiplier_combo(d, choices.source_fps);
    } else {
      if (d.rife_auto)
        pacing_combo(d);
      else
        fixed_combo(d);
      ImGui::BeginDisabled(!d.rife_auto);
      fps_limit_row(d, choices);
      ImGui::EndDisabled();
      keep_up_checkbox(d);
    }
    ImGui::EndDisabled();
    panel::end_boxes();
  }
  if (on && d.rife_auto && !exporting && choices.display_hz > 0.0 && choices.source_fps > 0.0)
    auto_limit_note(d, choices);
  if (on && !exporting) vrr_notes(choices);
  if (exporting && on) {
    note(i18n::tr("Export skips no frames: each created frame costs a pass."));
  } else if (now.num > 4 * now.den && !d.rife_auto) {
    note(
        i18n::tr("Above ×4 each pair needs a RIFE pass per created frame; a fast GPU is needed or frames are "
                 "skipped."));
  }
  if (!interpolation_available(choices))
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
  const bool on = now.num > now.den && interpolation_available(choices);
  ImGui::BeginDisabled(!on);
  section(i18n::tr("Trials"));
  strong_middle_checkbox(d);
  panel::end_group();
  ImGui::EndDisabled();
}

}  // namespace kirari::app::play
