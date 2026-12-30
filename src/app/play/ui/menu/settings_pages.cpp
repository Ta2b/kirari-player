// The General > Application, General > On screen and Video > General tabs (settings_pages.h).
#include "app/play/ui/menu/settings_pages.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include <imgui.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/tracks.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_color_tabs.h"
#include "app/play/ui/menu/settings_engines.h"
#include "chain/plan/auto_config.h"
#include "core/keys.h"
#include "render/grade_params.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Video > General boxes ---

Machine panel_machine(const SettingsChoices& choices, const PlaySettings& d) {
  return Machine{.tier = static_cast<Tier>(std::clamp(choices.machine_tier, 0, kTierCount - 1)),
                 .display_height = choices.display_height,
                 .display_hz = choices.display_hz,
                 .explored_work_height = choices.explored_work_height,
                 .explored_rife_model = choices.explored_rife_model,
                 .calibrated = auto_follows(choices, d),
                 .display_width = choices.display_width,
                 .matrices = !choices.slow_networks,
                 .on_cuda = choices.calibration_host.on_cuda,
                 .vulkan_lowered = choices.vulkan_lowered};
}

PlaySettings chosen_preset(PlaySettings d, Preset preset, const SettingsChoices& choices) {
  d.preset = preset;
  if (preset != Preset::Auto || !choices.profile) return d;
  PlaySettings measured = calibrated_profile(d, *choices.profile);
  if (auto_follows(choices, measured)) return measured;
  return d;
}

std::string preset_text(const PlaySettings& d, Preset preset, const SettingsChoices& choices) {
  // The preset that carries the machine's level: the name Auto shows in parentheses.
  constexpr std::array<Preset, kTierCount> kByTier{Preset::Economy, Preset::Fast, Preset::Normal,
                                                   Preset::Quality, Preset::Ultra};
  if (preset != Preset::Auto) return std::string(label(preset));
  if (auto_follows(choices, d.preset == Preset::Auto ? d : chosen_preset(d, Preset::Auto, choices)))
    return std::string(i18n::tr("Auto (calibrated)"));
  const auto detected = static_cast<std::size_t>(std::clamp(choices.machine_tier, 0, kTierCount - 1));
  return i18n::tr_format("Auto ({})", label(kByTier[detected]));
}

bool preset_options(PlaySettings& d, const SettingsChoices& choices) {
  bool changed = false;
  for (int i = 0; i < kPresetCount; ++i) {
    const auto preset = static_cast<Preset>(i);
    if (preset == Preset::Custom && d.preset != Preset::Custom) continue;
    if (!panel::option(preset_text(d, preset, choices).c_str(), preset == d.preset) || preset == d.preset ||
        preset == Preset::Custom)
      continue;
    d = with_preset_chain(chosen_preset(d, preset, choices), choices);
    changed = true;
  }
  return changed;
}

namespace {

// Video > General: the level, from Economy to Ultra, rebuilds the chain (reduction, SPAN, interpolation) for
// this machine, this screen and this video (auto_config.h: apply_preset). Auto takes the machine's level; a
// setting made by hand elsewhere switches to Custom, shown only when it is current.
void preset_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Preset"));
  std::array<std::string, kPresetCount> names;
  std::array<panel::Option<Preset>, kPresetCount> presets{};
  std::size_t count = 0;
  for (int i = 0; i < kPresetCount; ++i) {
    const auto preset = static_cast<Preset>(i);
    if (preset == Preset::Custom && d.preset != Preset::Custom) continue;
    names[count] = preset_text(d, preset, choices);
    presets[count] = {.value = preset, .name = names[count].c_str()};
    ++count;
  }
  Preset chosen = d.preset;
  if (panel::choice(i18n::tr("Level"), chosen, panel::defaults().preset,
                    std::span<const panel::Option<Preset>>(presets.data(), count),
                    {.title = i18n::tr("Quality preset"),
                     .body = i18n::tr(
                         "Sets upscaling and interpolation together, from Economy (light) to Quality. Ultra "
                         "is like Quality for anime, with a higher budget for faster videos. Auto picks the "
                         "level of this machine. Changing a setting by hand switches to Custom. "
                         "Recommended: Auto."),
                     .apply = panel::Apply::Reload}) &&
      chosen != Preset::Custom)
    d = with_preset_chain(chosen_preset(d, chosen, choices), choices);
  if (d.preset != Preset::Auto) return;
  // The stages Auto plays, chosen in the assistant: a change rebuilds the chain at once (the estimate for a
  // stage the profile did not measure), and the Calibration box says the profile was measured otherwise.
  // At a level that plays neither, both are greyed: a ticked box would promise what the video does not show.
  const std::string_view unavailable = auto_stages_unavailable(choices, d);
  if (!panel::begin_grid("##auto")) return;
  panel::cell();
  // The chain is rebuilt before the next row, which would otherwise pass for the setting changed (note_row).
  if (panel::check(
          i18n::tr("Auto: sharper picture"), d.auto_sharper, panel::defaults().auto_sharper,
          {.title = i18n::tr("Auto: sharper picture"),
           .body = i18n::tr("From the Fast level up, or once a calibration has held it, Auto upscales the "
                            "picture. Unticked, the video plays at its own size. Recommended: on."),
           .apply = panel::Apply::Reload,
           .unavailable = unavailable}))
    d = with_preset_chain(std::move(d), choices);
  panel::cell();
  if (panel::check(i18n::tr("Auto: smoother motion"), d.auto_smoother, panel::defaults().auto_smoother,
                   {.title = i18n::tr("Auto: smoother motion"),
                    .body = i18n::tr(
                        "From the Fast level up, or once a calibration has held it, Auto adds frames up to "
                        "the screen's refresh rate (RIFE). Unticked, the video keeps its own frame rate. "
                        "Recommended: on."),
                    .apply = panel::Apply::Reload,
                    .unavailable = unavailable}))
    d = with_preset_chain(std::move(d), choices);
  panel::end_grid();
}

}  // namespace

// --- General ---

void application_page(PlaySettings& d, const SettingsChoices& choices, FontPicker& fonts, UpdateNote& updates,
                      SystemNote& system, std::vector<Input>& actions) {
  // Boxes two by two, like Dolphin's tabs: each section opens the next cell.
  if (!panel::begin_boxes()) return;
  panel::next_box();
  language_section(d, fonts);
  panel::next_box();
  section(i18n::tr("Playback"));
  panel::check(i18n::tr("Autoplay next episode"), d.autoplay_next, panel::defaults().autoplay_next,
               {.body = i18n::tr(
                    "Plays the next episode of the folder at the end, and stops after the last one of the "
                    "series. N: next file, Shift+N: previous, O: skip credits. Recommended: on.")});
  panel::check(i18n::tr("Offer to skip the opening and ending"), d.skip_button, panel::defaults().skip_button,
               {.body = i18n::tr(
                    "During an opening or an ending, a button offers to skip it, like Netflix. The player "
                    "finds them from the chapters, or else by comparing the episode with its neighbour in "
                    "the folder, in the background and without the Internet. Enter presses the button; O "
                    "skips at any time. Recommended: on.")});
  // The automatic skip and its delay follow the offer they extend, in the same box: a viewer's setting, not a
  // troubleshooting one.
  const std::string_view no_offer = d.skip_button
                                        ? std::string_view()
                                        : i18n::tr("Turn on \"Offer to skip the opening and ending\" first.");
  panel::check(
      i18n::tr("Skip automatically"), d.auto_skip, panel::defaults().auto_skip,
      {.body = i18n::tr("Skips the opening and the ending by itself, after the delay below. The button "
                        "fills up meanwhile, and Escape cancels. A theme you go back into is not skipped "
                        "again. Recommended: off."),
       .unavailable = no_offer});
  panel::slider(
      i18n::tr("Delay before skipping"), d.auto_skip_delay_s, panel::defaults().auto_skip_delay_s,
      limits::kAutoSkipDelayS.lo, limits::kAutoSkipDelayS.hi, std::format("{} s", d.auto_skip_delay_s),
      {.body = i18n::tr("Seconds of the theme played before it is skipped; 0 skips it as soon as it "
                        "starts. Paused, the count waits. Recommended: 3 s."),
       .unavailable = !no_offer.empty() ? no_offer
                      : d.auto_skip     ? std::string_view()
                                        : i18n::tr("Turn on \"Skip automatically\" first.")});
  if (!choices.themes_note.empty()) note(choices.themes_note);
  panel::next_box();
  updates_page(d, choices.place, !choices.no_video, updates);
  panel::next_box();
  default_player_page(choices.place, system, choices.default_player_is_kirari);
  panel::next_box();
  section(i18n::tr("This machine"));
  panel::wrapped(choices.gpu_name.empty() ? i18n::tr("Unknown graphics card") : choices.gpu_name.c_str());
  if (choices.display_hz > 0.0) note(i18n::tr_format("Display {:.0f} Hz", choices.display_hz));
  if (panel::button(i18n::tr("Run the wizard again"))) actions.emplace_back(OpenWizard{});
  panel::tip(i18n::tr("Run the wizard again"), i18n::tr("Nothing changes until \"Apply and start\"."));
  panel::next_box();
  report_problem_section(choices.place, choices.gpu_name, system.report, actions);
  panel::end_boxes();
}

void application_advanced(PlaySettings& d, FolderField& screenshots) {
  // The format (SDR only) has no list: an HDR screenshot (PNG tagged PQ) is not written yet.
  section(i18n::tr("Screenshots"));
  ImGui::TextUnformatted(i18n::tr("Screenshot folder"));
  folder_field("captures", d.screenshot_dir, screenshots);
  panel::tip(
      i18n::tr("Screenshot folder"),
      i18n::tr("Where S (with subtitles) and Shift+S (without) save the picture, in SDR PNG that shows "
               "right everywhere, one folder per series. Recommended: the default folder, Kirari "
               "in your Pictures."));
}

namespace {

// The settings the assistant found when it started (engine_screen.cpp copies them): a click takes them back,
// the interface language included. Nothing without a copy (first launch, or never run again), nor with a copy
// of an older version, which would only give back the defaults.
bool before_wizard(PlaySettings& draft, const SettingsChoices& choices) {
  if (choices.settings_dir.empty()) return false;
  const std::filesystem::path copy = paths::play_before_wizard(choices.settings_dir);
  // Read again only when the copy changes: the page is drawn at each frame.
  static struct {
    std::filesystem::path path;
    std::filesystem::file_time_type written;
    bool current = false;
  } seen;
  std::error_code missing;
  const auto written = std::filesystem::last_write_time(copy, missing);
  if (missing) return false;
  if (seen.path != copy || seen.written != written) seen = {copy, written, current_settings_file(copy)};
  if (!seen.current) return false;
  panel::note_row(i18n::tr("Restore the settings from before the wizard"));
  const bool chosen = panel::button(i18n::tr("Restore the settings from before the wizard"));
  panel::tip(i18n::tr("Restore the settings from before the wizard"),
             i18n::tr("Puts back every setting as it was when the wizard last started, and undoes what "
                      "it chose. The calibration it measured stays for the Auto preset."),
             panel::Apply::Reload);
  if (!chosen) return false;
  auto before = peek_settings(copy);
  if (!before) return false;
  draft = with_preset_chain(std::move(*before), choices);
  return true;
}

}  // namespace

PlaySettings reset_settings(const PlaySettings& current, const SettingsChoices& choices) {
  PlaySettings fresh;
  fresh.language = current.language;
  // The video reloads with these settings as they are: only a file that opens builds the preset's chain.
  return with_preset_chain(std::move(fresh), choices);
}

bool reset_section(PlaySettings& draft, const SettingsChoices& choices) {
  bool reset_all = false;
  section(i18n::tr("All settings"));
  panel::note_row(i18n::tr("Reset all settings"));
  // A confirmation before losing everything: the first click asks, the second resets.
  ImGuiStorage* storage = ImGui::GetStateStorage();
  const ImGuiID asking_id = ImGui::GetID("reset-all-asking");
  if (!storage->GetBool(asking_id, false)) {
    if (panel::button(i18n::tr("Reset all settings"))) storage->SetBool(asking_id, true);
    panel::tip(i18n::tr("Reset all settings"),
               i18n::tr("Every setting goes back to its default, except the interface language. Your "
                        "anime list accounts stay connected."),
               panel::Apply::Reload);
  } else {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    panel::wrapped(
        i18n::tr("Every setting except the interface language goes back to its default; your anime list "
                 "accounts stay connected. Undo brings the settings back until the panel closes."));
    ImGui::PopStyleColor();
    if (panel::button(i18n::tr("Yes, reset everything"))) {
      draft = reset_settings(draft, choices);
      reset_all = true;
      storage->SetBool(asking_id, false);
    }
    panel::same_line_if_fits(i18n::tr("Keep my settings"));
    if (panel::button(i18n::tr("Keep my settings"))) storage->SetBool(asking_id, false);
  }
  return before_wizard(draft, choices) || reset_all;
}

void statistics_page(PlaySettings& d) {
  section(i18n::tr("Progress bar"));
  panel::check(
      i18n::tr("Previews on the progress bar"), d.seek_previews, panel::defaults().seek_previews,
      {.body = i18n::tr("Shows a small picture of the video when the mouse is over the progress bar. "
                        "The picture is the nearest keyframe, a few seconds before or at the pointed "
                        "time. It uses one processor core while the mouse is over "
                        "the bar, nothing otherwise. Not for HDR videos. Recommended: off.")});
  section(i18n::tr("On-screen statistics"));
  const std::optional<std::string> key = key_name(core::Action::ToggleOsd);
  const std::string rate =
      key ? i18n::tr_format("The frame rate on screen, top left. {} shows every statistic. Recommended: off.",
                            *key)
          : std::string(i18n::tr("The frame rate on screen, top left. Recommended: off."));
  panel::check(i18n::tr("Show FPS"), d.stats.fps, panel::defaults().stats.fps, {.body = rate});
  const std::string all =
      key ? i18n::tr_format("All statistics ({})", *key) : std::string(i18n::tr("All statistics"));
  panel::check(all.c_str(), d.stats.all, panel::defaults().stats.all, {});
  // "All statistics" ticked, the detail is of no use: greyed, two checkboxes per row.
  ImGui::BeginDisabled(d.stats.all);
  if (panel::begin_grid("##stats")) {
    const StatsSettings& base = panel::defaults().stats;
    const std::array<std::tuple<const char*, bool*, bool>, 7> boxes{{
        {i18n::tr("Pipeline"), &d.stats.chain, base.chain},
        {i18n::tr("Frames"), &d.stats.frames, base.frames},
        {i18n::tr("Interpolation"), &d.stats.rife, base.rife},
        {i18n::tr("Tracks"), &d.stats.tracks, base.tracks},
        {i18n::tr("HDR output"), &d.stats.output, base.output},
        {i18n::tr("Exact position"), &d.stats.position, base.position},
        {i18n::tr("Video memory"), &d.stats.memory, base.memory},
    }};
    for (const auto& [label, value, reference] : boxes) {
      panel::cell();
      panel::check(label, *value, reference, {});
    }
    panel::end_grid();
  }
  ImGui::EndDisabled();
  panel::advanced_header();
  section(i18n::tr("Debugging"));
  panel::check(
      i18n::tr("Show held and cut pairs"), d.stats.pairs, panel::defaults().stats.pairs,
      {.body = i18n::tr(
           "Each pair judged a held drawing (blue) or a scene cut (red) tints the screen for a moment "
           "and goes to kirari.log, to check what the player detects. This session only. Recommended: "
           "off.")});
}

// --- Video > General ---

std::optional<CalibratedChain> auto_follows(const SettingsChoices& choices, const PlaySettings& d) {
  if (!choices.profile) return std::nullopt;
  CalibrationHost host = choices.calibration_host;
  host.kernel_check = d.kernel_check && choices.kernel_check_allowed;
  host.fast_precision = d.fast_precision;
  return followed_chain(*choices.profile, host);
}

std::string_view auto_stages_unavailable(const SettingsChoices& choices, const PlaySettings& d) {
  return panel::unless(
      !auto_plays_source(panel_machine(choices, d)),
      i18n::tr("At the Economy level, Auto plays the video at its own size and frame rate. \"Calibrate now\" "
               "measures whether this card can do more; the wizard (General > Application) also lets you "
               "choose what to measure."));
}

PlaySettings with_preset_chain(PlaySettings d, const SettingsChoices& choices) {
  const core::SourceInfo source{
      .width = choices.source_width, .height = choices.source_height, .fps = choices.source_fps};
  const ChainSettings chain = apply_preset(d, panel_machine(choices, d), source);
  return with_chain(std::move(d), chain);
}

bool video_general_page(PlaySettings& d, const SettingsChoices& choices, std::vector<Input>& actions,
                        std::optional<core::EngineId>& engine_draft,
                        const std::function<bool()>& calibration) {
  stages_note(choices, actions);
  // The preset over the whole width, its levels in view, then the output next to the engine and its
  // calibration. The colours are in Image, the FPS in General > On screen.
  bool applied = false;
  preset_section(d, choices);
  if (panel::begin_boxes()) {
    panel::next_box();
    output_section(d, choices);
    panel::next_box();
    engine_section(choices, engine_draft, d.gpu);
    applied = calibration();
    panel::end_boxes();
  }
  return applied;
}

// OLED screen care: true black and its threshold, bar hidden while paused, fixed cadence under VRR.
static void oled_section(PlaySettings& d, const SettingsChoices& choices);

bool display_section(PlaySettings& d, const SettingsChoices& choices, const std::function<bool()>& below) {
  // The image and what follows it on one side, the screen's care on the other, like Dolphin's boxes: alone,
  // the Display box (two rows) stayed half empty next to the OLED one.
  if (!panel::begin_boxes()) return false;
  panel::next_box();
  section(i18n::tr("Display"));
  const std::array<panel::Option<FinalScaler>, 3> scalers{{
      {FinalScaler::Default, i18n::tr("Standard##scaler"),
       i18n::tr("libplacebo's own filter: light and clean. Speed: no cost.")},
      {FinalScaler::EwaLanczos, i18n::tr("Sharp##scaler"),
       i18n::tr(
           "EWA Lanczos: sharper edges when the picture is enlarged. Speed: a few % of card time in 4K.")},
      {FinalScaler::EwaLanczosSharp, i18n::tr("Sharpest##scaler"),
       i18n::tr(
           "EWA Lanczos sharp: sharper still, with a slight risk of halos. Speed: a few % of card time in "
           "4K.")},
  }};
  panel::choice(
      i18n::tr("Scaler"), d.final_scaler, panel::defaults().final_scaler, std::span(scalers),
      {.body = i18n::tr("How the picture is stretched to the window. Recommended: the standard one.")});
  panel::check(
      i18n::tr("Debanding"), d.deband, panel::defaults().deband,
      {.body = i18n::tr("Smooths visible steps in skies and dark gradients. Speed: minor cost. Quality "
                        "impact: minor; can soften fine grain. Recommended: off.")});
  panel::check(i18n::tr("Trim black bars"), d.trim_bars, panel::defaults().trim_bars,
               {.body = i18n::tr("Leaves out the black bars that are part of the video, so that the picture "
                                 "fills more of an ultrawide screen or of the window. No change where the "
                                 "screen itself needs bars. The export keeps them. Speed: no cost. "
                                 "Recommended: off.")});
  const bool changed = below();
  panel::next_box();
  oled_section(d, choices);
  panel::end_boxes();
  return changed;
}

static void oled_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("OLED screen"));
  const std::array<panel::Option<OledBlack>, 3> blacks{{
      {OledBlack::Auto, i18n::tr("Auto"), i18n::tr("On when the display says it is an OLED, off otherwise.")},
      {OledBlack::On, i18n::tr("On"), i18n::tr("Always on, for an OLED the player does not recognize.")},
      {OledBlack::Off, i18n::tr("Off"), i18n::tr("Blacks as in the video.")},
  }};
  panel::choice(i18n::tr("True black"), d.oled_black, panel::defaults().oled_black, std::span(blacks),
                {.body = i18n::tr(
                     "On an OLED, near-black areas become truly black: deeper blacks, no grey glow. The very "
                     "darkest details can merge into black. Recommended: Auto.")});
  // True black only acts on an OLED (stated by the EDID, or forced by On): its threshold and the bar's care
  // are greyed elsewhere; fixed cadence is only of use with VRR.
  const bool oled =
      d.oled_black == OledBlack::On || (d.oled_black == OledBlack::Auto && choices.display_oled);
  // The threshold only shows where it acts.
  if (oled) {
    const double steps = panel::defaults().oled_black_steps;
    {
      const panel::BoldIf bold(d.oled_black_steps != steps);
      grade_slider(i18n::tr("Threshold (code steps)"), d.oled_black_steps, render::grade_limits::kBlackSteps);
    }
    panel::live_preview();
    panel::reset_on_right_click(d.oled_black_steps, steps);
  }
  panel::check(
      i18n::tr("Hide the bar when paused (burn-in)"), d.oled_care, panel::defaults().oled_care,
      {.body = i18n::tr("On an OLED display, the bar fades after 20 s of pause. Recommended: on."),
       .unavailable = panel::unless(oled || choices.display_oled, i18n::tr("the display is not an OLED"))});
  panel::check(
      i18n::tr("Steady frame rate (VRR flicker)"), d.steady_cadence, panel::defaults().steady_cadence,
      {.body = i18n::tr("On an OLED with VRR, keeps the refresh rate constant so dark scenes stop "
                        "flickering. Costs a little card work. Speed: one more composition per refresh. "
                        "Recommended: off; on if dark scenes flicker."),
       .unavailable = panel::unless(choices.display_vrr, i18n::tr("the display has no VRR"))});
  // The state, at the end of the box and in grey: what the player knows about the screen and what it does
  // with it.
  note((i18n::tr("Display: ") + choices.display_text).c_str());
  if (!choices.black_status.empty()) note(choices.black_status.c_str());
}

}  // namespace kirari::app::play
