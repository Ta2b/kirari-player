// The assistant's screens: tastes as sentences, each box with its tooltip (docs/menu-and-tooltips.md: what it
// does, what you see, the recommendation).
#include "app/play/ui/wizard_screens.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/screen/host_facts.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/field_room.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_system.h"
#include "core/clock.h"

namespace kirari::app::play {

namespace {

void wish(const char* label, bool& value, const char* body) {
  panel::check(label, value, true, {.body = body});
}

// A line of the result, wrapped: ImGui's own bulleted text stops at the window's edge.
void bullet(const std::string& text) {
  ImGui::Bullet();
  panel::wrapped(text);
}

}  // namespace

// --- Welcome ---

void draw_welcome(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Welcome"));
  panel::wrapped(view.gpu.c_str());
  note(view.tier_line);
  if (!view.display_line.empty()) note(view.display_line);
  // The interface language: the system's by default, confirmed here; applied live.
  const FieldRoom room({i18n::tr("Interface language")});
  if (interface_language_combo(i18n::tr("Interface language"), wizard.interface_language)) {
    const i18n::Language wanted = interface_language(wizard.interface_language);
    if (wanted != i18n::language()) {
      i18n::set_language(wanted);
      if (view.retranslate) view.retranslate(view);
    }
  }
  ImGui::Spacing();
  note(i18n::tr(
      "Kirari can then measure what this card plays smoothly, in one to two minutes, and keep the finest. "
      "Say what you like first, or keep the recommended settings."));
  const float tall = ImGui::GetFrameHeight() * 1.4F;
  if (ImGui::Button(i18n::tr("Customize"), {0.0F, tall})) next(wizard);
  panel::tip(i18n::tr("Customize"),
             i18n::tr("Three short screens of tastes, then how to fit this PC: calibrate it, take the "
                      "estimate for this card, or set it yourself. Recommended: if you know what you like."));
  panel::same_line_if_fits(i18n::tr("Keep the recommended settings"));
  if (ImGui::Button(i18n::tr("Keep the recommended settings"), {0.0F, tall})) keep_recommended(wizard);
  panel::tip(i18n::tr("Keep the recommended settings"),
             i18n::tr("The picture stages recommended for this card, then how to fit this PC: calibrate it, "
                      "take the estimate for this card, or set it yourself. Recommended. Settings (p) can "
                      "change everything later."));
}

// --- What you watch ---

void draw_watching(Wizard& wizard) {
  section(i18n::tr("Languages"));
  simple_languages(wizard.own_language, wizard.language_version, wizard.language_presets);
  ImGui::Checkbox(i18n::tr("Show the exact track choices"), &wizard.advanced_languages);
  // One choice per row: half of this screen does not hold a field and its name.
  panel::state().columns = 1;
  if (wizard.advanced_languages) track_choices(wizard.language_presets, wizard.language_version);
  section(i18n::tr("Openings and endings"));
  wish(i18n::tr("Offer to skip them"), wizard.skip_offer,
       i18n::tr("A Skip button while the opening or the ending plays. Recommended: on."));
  panel::check(i18n::tr("Look them up online too"), wizard.online_themes, false,
               {.body = i18n::tr("When the video does not mark the opening and ending, the series title goes "
                                 "to AniList, then its MyAnimeList number goes to AniSkip and AnimeThemes; "
                                 "the episode number and the video length go to AniSkip only. Recommended: "
                                 "off, nothing leaves the computer."),
                .unavailable = panel::unless(wizard.skip_offer, i18n::tr("skipping is off"))});
  section(i18n::tr("Episodes"));
  wish(i18n::tr("Play the next episode"), wizard.autoplay_next,
       i18n::tr("At the end of an episode, the next one in the folder starts after a short countdown. "
                "Recommended: on."));
}

// --- Your picture ---

void draw_picture(Wizard& wizard) {
  section(i18n::tr("Your picture"));
  note(i18n::tr("Tick what you like: Kirari then fits it to this PC, by a measure or by an estimate."));
  wish(i18n::tr("Sharper picture"), wizard.sharper,
       i18n::tr("Redraws the video at twice its size: firm lines and less blur on a big screen. "
                "Recommended: on."));
  if (wizard.sharper) {
    ImGui::Indent();
    const std::array<const char*, 2> names{i18n::tr("Natural"), i18n::tr("Sharper")};
    int chosen = wizard.natural_lines ? 0 : 1;
    {
      // Without a box, the buttons do not write their name (panel::left).
      const panel::BoldIf bold(chosen != 1);
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted(i18n::tr("Lines"));
    }
    ImGui::SameLine();
    if (panel::segmented(i18n::tr("Lines"), chosen, 1, names)) wizard.natural_lines = chosen == 0;
    const std::array<panel::ChoiceLine, 2> lines{{
        {.name = i18n::tr("Natural"), .text = i18n::tr("AnimeJaNai as trained: natural lines.")},
        {.name = i18n::tr("Sharper"),
         .text = i18n::tr("Crisper lines, a little harsher; a matter of taste. Recommended.")},
    }};
    panel::tip(i18n::tr("Lines"), i18n::tr("How the sharper picture draws lines. Both cost the same."),
               panel::Apply::Live, {}, lines);
    ImGui::Unindent();
  }
  wish(i18n::tr("Smoother motion"), wizard.smoother,
       i18n::tr("Adds frames in between, up to the rate of the display: pans and movement flow. Some "
                "prefer anime at its own rhythm. Recommended: on."));
  wish(i18n::tr("Steadier picture"), wizard.steadier,
       wizard.steady_recommended
           ? i18n::tr("Temporal stabilization: steadies lines and colours that tremble from one frame to the "
                      "next. Recommended on this card: on.")
           : i18n::tr("Temporal stabilization: steadies lines and colours that tremble from one frame to the "
                      "next. Without CUDA it costs this card much more: recommended off."));
  if (wizard.hdr_display)
    wish(i18n::tr("HDR colours"), wizard.hdr,
         i18n::tr("Brighter highlights and deeper colours on this HDR display, the same from one scene to "
                  "the next. Recommended: on."));
}

// --- Comfort ---

void draw_comfort(Wizard& wizard) {
  section(i18n::tr("Look"));
  {
    const FieldRoom room({i18n::tr("Theme"), i18n::tr("Accent colour")});
    theme_combo(wizard.theme);
    accent_combo(wizard.accent);
  }
  panel::check(i18n::tr("Reduce animations"), wizard.reduce_motion, false,
               {.body = i18n::tr("Menus, the bar and the cards appear and go at once, without fading or "
                                 "sliding. Recommended: off, unless motion on screen bothers you.")});
  section(i18n::tr("Updates"));
  // "Install automatically", chosen in the menu, stays as long as the box is not touched.
  bool wanted = wizard.update_mode != UpdateMode::Never;
  if (panel::check(
          i18n::tr("Keep Kirari up to date"), wanted, true,
          {.body = i18n::tr("Kirari checks for a new version in the background and offers it at the next "
                            "launch: Install now, Skip this version or Remind me later. Settings > General > "
                            "Application can also install updates without asking. Recommended: on.")}))
    wizard.update_mode = wanted ? UpdateMode::Ask : UpdateMode::Never;
  section(i18n::tr("Default player"));
#if defined(_WIN32)
  // No program can choose itself there (default_player.h).
  const char* const what = i18n::tr(
      "Videos open in Kirari on a double click. Windows asks you to confirm: at the end, its "
      "settings open, and \"Set default\" is at the top of the page. Kirari is added to \"Open "
      "with\" in any case. Recommended: your choice.");
#else
  const char* const what = i18n::tr(
      "Videos open in Kirari on a double click. Kirari is added to \"Open with\" in any case. "
      "Recommended: your choice.");
#endif
  panel::check(i18n::tr("Make it the default video player"), wizard.make_default, false, {.body = what});
}

// --- Fitting this PC ---

bool bench_running(const FirstRunView& view) {
  return view.bench && view.bench->progress().running;
}

bool way_to_choose(const FirstRunView& view) {
  if (current(view.wizard) != WizardStep::Bench || !bench_wanted(view.wizard)) return false;
  if (!view.bench) return true;
  const auto result = view.bench->result();
  return result && !*result;
}

void leave_bench(FirstRunView& view) {
  if (!view.bench || view.bench->finished()) return;
  view.bench->cancel();
  view.bench_stopping = true;
}

void back_on_bench(FirstRunView& view, bool stale) {
  const auto done = view.bench ? view.bench->result() : std::nullopt;
  if (done && (!*done || stale)) view.bench.reset();
}

bool bench_blocks_next(const FirstRunView& view) {
  if (current(view.wizard) != WizardStep::Bench) return false;
  // One of the three ways is a choice the user makes, after a failed measure too.
  return bench_running(view) || way_to_choose(view);
}

namespace {

// The battery is read again every five seconds while no measure runs: plugged in, the calibration button
// wakes up without leaving the screen.
constexpr std::int64_t kBatteryReadUs = 5'000'000;

void read_battery(FirstRunView& view) {
  const std::int64_t now = host_now_us();
  if (view.battery_read_us != 0 && now - view.battery_read_us < kBatteryReadUs) return;
  view.bench_on_battery = on_battery();
  view.battery_read_us = now;
}

// The measure, the primary way, or a second one when a profile measured for these choices is kept.
void draw_calibrate(FirstRunView& view, Wizard& wizard, bool primary, float tall) {
  ImGui::BeginDisabled(view.bench_on_battery);
  if (view.focus_way && primary && !view.bench_on_battery) ImGui::SetKeyboardFocusHere();
  const char* label = i18n::tr("Calibrate this PC");
  if (primary ? accent_button(label, tall) : ImGui::Button(label, {0.0F, tall})) {
    wizard.by_hand = false;
    view.bench_asked = true;
  }
  ImGui::EndDisabled();
  if (view.bench_on_battery)
    note(
        i18n::tr("On battery, the card is slowed down and the measure would be wrong: plug the PC in to "
                 "calibrate it, or choose another way."));
  else if (primary)
    note(
        i18n::tr("Recommended. Kirari plays a short test clip with what you ticked and keeps the finest "
                 "settings this PC holds without stutter: usually one to two minutes, up to about six on a "
                 "PC that is hard to measure. The window may flicker; you can stop at any time."));
  else
    note(i18n::tr(
        "Measures again with what you ticked and replaces the profile: usually one to two minutes, "
        "up to about six on a PC that is hard to measure. The window may flicker; you can stop at any "
        "time."));
}

// The way without a measure, named after what Auto then plays: the profile it already follows on this display
// (measured for these choices or not), otherwise the estimate.
void draw_no_measure(const FirstRunView& view, Wizard& wizard, float tall) {
  if (view.profile_kept) {
    if (accent_button(i18n::tr("Keep the calibrated profile"), tall)) take_estimate(wizard);
    note(i18n::tr(
        "Recommended. No measure: Auto keeps following the profile already measured on this display, "
        "at once. Calibrate now, in Video > General, measures whenever you like."));
  } else if (view.profile_followed) {
    if (ImGui::Button(i18n::tr("Keep the calibrated profile"), {0.0F, tall})) take_estimate(wizard);
    note(
        i18n::tr("No measure: Auto keeps following the profile already measured on this display, at once. It "
                 "was measured with a different stabilization setting: it may ask too much of this card, or "
                 "less than it can do. Calibrate now, in Video > General, measures whenever you like."));
  } else {
    if (ImGui::Button(i18n::tr("Use the estimated settings"), {0.0F, tall})) take_estimate(wizard);
    note(
        i18n::tr("No measure: Auto plays the settings estimated for this card, at once. Calibrate now, in "
                 "Video > General, measures whenever you like."));
  }
}

void draw_by_hand(Wizard& wizard, float tall) {
  if (ImGui::Button(i18n::tr("I'll set it myself"), {0.0F, tall})) set_by_hand(wizard);
  note(i18n::tr(
      "Kirari starts from the estimate for this card, as Custom settings it never changes by itself. "
      "Settings (p) > Video sets each stage."));
}

// The three ways, each one click: the measure stays on this screen, the two others move on. The measure is
// the primary way, unless Auto already follows a profile measured for these choices: measuring again is then
// the user's idea, not a recommendation.
void draw_ways(FirstRunView& view, Wizard& wizard) {
  note(
      i18n::tr("How should Kirari set the picture on this PC? Settings (p) > Video > General can change it "
               "later."));
  const bool keep = view.profile_kept;
  if (view.video_waiting)
    note(view.profile_followed
             ? i18n::tr("Your video starts when the wizard ends: Keep the calibrated profile gets there at "
                        "once.")
             : i18n::tr("Your video starts when the wizard ends: Use the estimated settings gets there at "
                        "once."));
  const float tall = ImGui::GetFrameHeight() * 1.4F;
  ImGui::Spacing();
  draw_calibrate(view, wizard, !keep, tall);
  ImGui::Spacing();
  if (view.focus_way && (keep || view.bench_on_battery)) ImGui::SetKeyboardFocusHere();
  draw_no_measure(view, wizard, tall);
  ImGui::Spacing();
  draw_by_hand(wizard, tall);
}

}  // namespace

void draw_bench(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Settings for this PC"));
  if (!bench_wanted(wizard)) {
    note(i18n::tr("Nothing to measure: neither a sharper picture nor smoother motion is ticked."));
    return;
  }
  if (!bench_running(view)) read_battery(view);
  if (view.bench_stopping) {
    // The stopped measure's trial player still holds the card: no new measure until it has ended.
    if (view.bench && !view.bench->finished()) {
      ImGui::BeginDisabled();
      ImGui::Button(i18n::tr("Stopping…"));
      ImGui::EndDisabled();
      return;
    }
    view.bench_stopping = false;
    view.bench.reset();
  }
  if (!view.bench) {
    draw_ways(view, wizard);
    return;
  }
  const auto result = view.bench->result();
  if (result && !*result) {
    // Failed: why in plain words, what it measured to copy into a report, and the three ways again.
    const std::string why = failure_words(result->error());
    note(i18n::tr_format("The measurement did not finish: {}", why));
    draw_copy_results(calibration_report(view.bench->attempt(view.card), why), view.report_copied);
    ImGui::Spacing();
    draw_ways(view, wizard);
    return;
  }
  const CalibrationProgress shown = view.bench->progress();
  draw_calibration_progress(shown);
  if (shown.running) {
    ImGui::Spacing();
    if (ImGui::Button(i18n::tr("Stop"))) {
      // Nothing written: back to the three ways once the trial in progress has ended.
      view.bench->cancel();
      view.bench_stopping = true;
      return;
    }
    panel::tip(
        i18n::tr("Stop"),
        i18n::tr("Stops measuring and saves nothing: the three ways come back, to calibrate later, take "
                 "the estimate or set it yourself."));
    return;
  }
  draw_measured(view, wizard);
}

void draw_measured(FirstRunView& view, Wizard& wizard) {
  note(i18n::tr("Done. The next screen shows what was kept."));
  ImGui::BeginDisabled(view.bench_on_battery);
  if (ImGui::Button(i18n::tr("Measure again"))) view.bench_asked = true;
  ImGui::EndDisabled();
  // Seen again with "Back", its result may not please: the ways that leave this measure out stay in reach.
  const float tall = ImGui::GetFrameHeight() * 1.4F;
  ImGui::Spacing();
  if (view.profile_followed) {
    if (ImGui::Button(i18n::tr("Keep the previous profile"), {0.0F, tall})) take_estimate(wizard);
    note(i18n::tr("Auto keeps following the profile this display already had, not this measure."));
  } else {
    draw_no_measure(view, wizard, tall);
  }
  ImGui::Spacing();
  draw_by_hand(wizard, tall);
}

// --- The result ---

void draw_result(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Your settings"));
  read_battery(view);  // plugged in on this screen: "Measure without stabilization" wakes up
  const auto result = view.bench && !skipped(wizard, WizardStep::Bench) ? view.bench->result() : std::nullopt;
  if (result && *result) {
    const MachineCalibration& calibration = **result;
    for (const StageVerdict& stage : stage_verdicts(calibration, view.bench->wish(), view.bench->steady(),
                                                    view.facts.hdr_display && view.bench->grade_played())) {
      ImGui::TextColored(stage.kept ? theme::colors().good : theme::colors().warn, "%s",
                         stage.kept ? i18n::tr("Kept") : i18n::tr("Removed"));
      ImGui::SameLine();
      ImGui::TextUnformatted(stage.name.c_str());
      if (!stage.detail.empty()) note(stage.detail);
    }
    // As on the calibration screen: measured on battery, nothing held, or what was lowered for speed.
    note(result_note(calibration));
    if (view.bench->steady() && stage_dropped(calibration, view.bench->wish())) {
      ImGui::BeginDisabled(view.bench_on_battery);  // no measure starts on battery
      const bool again = ImGui::Button(i18n::tr("Measure without stabilization"));
      ImGui::EndDisabled();
      if (again) {
        measure_without_steady(wizard);
        view.bench_asked = true;
      }
      note(
          i18n::tr("Stabilization costs the card a lot: without it, the stage removed above may fit. About "
                   "one more minute."));
    }
    ImGui::Spacing();
    draw_copy_results(calibration_report(calibration), view.report_copied);
  } else if (wizard.by_hand) {
    // The chain written depends on this display, not only on the level: Video shows it stage by stage.
    bullet(
        i18n::tr("Custom settings, from the estimate for this card: Kirari never changes them by itself "
                 "(Video > General)"));
    bullet(view.tier_line);
  } else if (view.profile_followed && bench_wanted(wizard)) {
    bullet(
        i18n::tr("Auto, calibrated: the profile measured on this display stays followed (Video > General)"));
    if (!view.profile_kept)
      note(
          i18n::tr("It was measured with a different stabilization setting. Calibrate now, in Video > "
                   "General, measures again with yours."));
  } else {
    bullet(view.tier_line);
    if (!view.tier_detail.empty()) note(view.tier_detail);
    if (bench_wanted(wizard))
      note(
          i18n::tr("Not calibrated: Auto plays the settings estimated for this card. Calibrate now, in "
                   "Video > General, measures whenever you like."));
  }
  const CalibrationWish wished = calibration_wish(wizard);
  if (!wished.span) bullet(i18n::tr("Sharper picture: off, as you chose"));
  if (!wished.rife) bullet(i18n::tr("Smoother motion: off, as you chose"));
  for (const std::string& line : wizard_summary(wizard)) bullet(line);
  // What keeps the engine recommended for this card away (an old driver, a missing module): said here, not
  // only in the log. The first line, the engines kept, says nothing new.
  const std::vector<std::string> engines = engines_summary(view.engines);
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  for (std::size_t i = 1; i < engines.size(); ++i) panel::wrapped(engines[i]);
  ImGui::PopStyleColor();
  note(
      i18n::tr("Everything can be changed later in Settings (p). To redo this: Run the wizard again, in "
               "General > Application."));
}

}  // namespace kirari::app::play
