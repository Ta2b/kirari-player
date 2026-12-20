// The assistant's screens: tastes as sentences, each box with its tooltip (docs/menu-and-tooltips.md: what it
// does, what you see, the recommendation).
#include "app/play/ui/wizard_screens.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_system.h"

namespace kirari::app::play {

namespace {

void wish(const char* label, bool& value, const char* body) {
  panel::check(label, value, true, {.body = body});
}

}  // namespace

// --- Bienvenue ---

void draw_welcome(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Welcome"));
  panel::wrapped(view.gpu.c_str());
  note(view.tier_line);
  if (!view.display_line.empty()) note(view.display_line);
  // The interface language: the system's by default, confirmed here; applied live.
  if (interface_language_combo(i18n::tr("Interface language"), wizard.interface_language)) {
    const i18n::Language wanted = interface_language(wizard.interface_language);
    if (wanted != i18n::language()) {
      i18n::set_language(wanted);
      if (view.retranslate) view.retranslate(view);
    }
  }
  ImGui::Spacing();
  note(i18n::tr(
      "Kirari can then measure what this card plays smoothly, in about a minute, and keep the finest. "
      "Say what you like first, or keep the recommended settings."));
  const float tall = ImGui::GetFrameHeight() * 1.4F;
  if (ImGui::Button(i18n::tr("Customize"), {0.0F, tall})) next(wizard);
  panel::tip(i18n::tr("Customize"),
             i18n::tr("Three short screens of tastes, then the calibration of this card, which you start. "
                      "Recommended: if you know what you like."));
  ImGui::SameLine();
  if (ImGui::Button(i18n::tr("Keep the recommended settings"), {0.0F, tall})) keep_recommended(wizard);
  panel::tip(i18n::tr("Keep the recommended settings"),
             i18n::tr("Every picture stage on, then the calibration of this card, which you start: nothing "
                      "to set. Recommended. Settings (p) can change everything later."));
}

// --- What you watch ---

void draw_watching(Wizard& wizard) {
  section(i18n::tr("Languages"));
  simple_languages(wizard.own_language, wizard.language_version, wizard.language_presets);
  ImGui::Checkbox(i18n::tr("Show the exact track choices"), &wizard.advanced_languages);
  if (wizard.advanced_languages) track_choices(wizard.language_presets, wizard.language_version);
  section(i18n::tr("Openings and endings"));
  wish(i18n::tr("Offer to skip them"), wizard.skip_offer,
       i18n::tr("A Skip button while the opening or the ending plays. Recommended: on."));
  panel::check(i18n::tr("Look them up online too"), wizard.online_themes, false,
               {.body = i18n::tr("When the video does not mark the opening and ending, the series title goes "
                                 "to AniList, then its MyAnimeList number, the episode number and the video "
                                 "length go to AniSkip and AnimeThemes. Recommended: off, nothing leaves the "
                                 "computer."),
                .unavailable = panel::unless(wizard.skip_offer, i18n::tr("skipping is off"))});
  section(i18n::tr("Episodes"));
  wish(i18n::tr("Play the next episode"), wizard.autoplay_next,
       i18n::tr("At the end of an episode, the next one in the folder starts after a short countdown. "
                "Recommended: on."));
}

// --- Votre image ---

void draw_picture(Wizard& wizard) {
  section(i18n::tr("Your picture"));
  note(i18n::tr("Tick what you like: Kirari then measures your card and keeps what it plays smoothly."));
  wish(i18n::tr("Sharper picture"), wizard.sharper,
       i18n::tr("Redraws the video at twice its size: firm lines and less blur on a big screen. "
                "Recommended: on."));
  if (wizard.sharper) {
    ImGui::Indent();
    const std::array<const char*, 2> names{i18n::tr("Natural"), i18n::tr("Sharper")};
    int chosen = wizard.natural_lines ? 0 : 1;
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
  wish(i18n::tr("Less flicker"), wizard.steadier,
       i18n::tr("Steadies lines and colours that tremble from one frame to the next. Recommended: on."));
  if (wizard.hdr_display)
    wish(i18n::tr("HDR colours"), wizard.hdr,
         i18n::tr("Brighter highlights and deeper colours on this HDR display, the same from one scene to "
                  "the next. Recommended: on."));
}

// --- Confort ---

void draw_comfort(const FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Look"));
  accent_combo(wizard.accent);
  panel::check(i18n::tr("Reduce animations"), wizard.reduce_motion, false,
               {.body = i18n::tr("Menus, the bar and the cards appear and go at once, without fading or "
                                 "sliding. Recommended: off, unless motion on screen bothers you.")});
  section(i18n::tr("Updates"));
  const std::string_view managed =
      panel::unless(!view.facts.updates_managed, i18n::tr("updated by your system"));
  bool notify = wizard.update_mode == UpdateMode::Notify;
  if (panel::check(i18n::tr("Tell me when a new version is out"), notify, true,
                   {.body = i18n::tr("A notification when a new version is out; you install it yourself. "
                                     "Recommended: on."),
                    .unavailable = managed}))
    wizard.update_mode = notify ? UpdateMode::Notify : UpdateMode::Never;
  section(i18n::tr("Default player"));
  panel::check(i18n::tr("Make it the default video player"), wizard.make_default, false,
               {.body = i18n::tr("Videos open in Kirari on a double click. Kirari is added to \"Open "
                                 "with\" in any case. Recommended: your choice.")});
}

// --- The bench ---

bool bench_running(const FirstRunView& view) {
  return view.bench && view.bench->progress().running;
}

bool bench_blocks_next(const FirstRunView& view) {
  if (current(view.wizard) != WizardStep::Bench) return false;
  if (bench_running(view)) return true;
  // Nothing measured yet: "Start the calibration" or "Skip", a choice the user makes.
  return !view.bench && bench_wanted(view.wizard) && !view.bench_on_battery;
}

void draw_bench(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Calibrate your card"));
  if (!bench_wanted(wizard)) {
    note(i18n::tr("Nothing to measure: neither a sharper picture nor smoother motion is ticked."));
    return;
  }
  if (!view.bench) {
    note(
        i18n::tr("Kirari plays a short test clip with what you ticked and keeps the finest settings this PC "
                 "holds without stutter. Usually one to two minutes, up to about six on a PC that is hard to "
                 "measure. The window may flicker, and you can stop at any time."));
    ImGui::Spacing();
    if (view.bench_on_battery)
      note(
          i18n::tr("On battery, the card is slowed down and the measure would be wrong: plug the PC in to "
                   "calibrate now, or skip and Kirari offers it at a later launch."));
    ImGui::BeginDisabled(view.bench_on_battery);
    if (ImGui::Button(i18n::tr("Start the calibration"))) view.bench_asked = true;
    ImGui::EndDisabled();
    note(
        i18n::tr("Skip: Auto plays the settings estimated for this card and offers the calibration at a "
                 "later launch."));
    return;
  }
  const CalibrationProgress shown = view.bench->progress();
  draw_calibration_progress(shown);
  if (shown.running) {
    ImGui::Spacing();
    if (ImGui::Button(i18n::tr("Stop"))) {
      view.bench->cancel();
      skip(wizard);
    }
    panel::tip(
        i18n::tr("Stop"),
        i18n::tr("Stops measuring: the settings estimated for this card are kept, and Kirari offers the "
                 "calibration at a later launch."));
    return;
  }
  const auto result = view.bench->result();
  if (result && *result)
    note(i18n::tr("Done. The next screen shows what was kept."));
  else
    note(i18n::tr("The measurement did not finish: the estimate for this card is kept (see log)."));
  ImGui::BeginDisabled(view.bench_on_battery);
  if (ImGui::Button(i18n::tr("Measure again"))) view.bench_asked = true;
  ImGui::EndDisabled();
}

// --- The result ---

void draw_result(FirstRunView& view, Wizard& wizard) {
  section(i18n::tr("Your settings"));
  const auto result = view.bench && !skipped(wizard, WizardStep::Bench) ? view.bench->result() : std::nullopt;
  if (result && *result) {
    const MachineCalibration& calibration = **result;
    for (const StageVerdict& stage : stage_verdicts(calibration, view.bench->wish(), view.bench->steady(),
                                                    view.facts.hdr_display && wizard.hdr)) {
      ImGui::TextColored(stage.kept ? panel::kGood : panel::kWarn, "%s",
                         stage.kept ? i18n::tr("Kept") : i18n::tr("Removed"));
      ImGui::SameLine();
      ImGui::TextUnformatted(stage.name.c_str());
      if (!stage.detail.empty()) note(stage.detail);
    }
    if (view.bench->steady() && stage_dropped(calibration.chosen, view.bench->wish())) {
      if (ImGui::Button(i18n::tr("Measure without stability"))) {
        wizard.steadier = false;
        const auto bench = std::ranges::find(wizard.steps, WizardStep::Bench);
        wizard.at = static_cast<std::size_t>(bench - wizard.steps.begin());
        view.bench_asked = true;
      }
      note(
          i18n::tr("Stability costs the card a lot: without it, the stage removed above may fit. About one "
                   "more minute."));
    }
  } else {
    ImGui::BulletText("%s", view.tier_line.c_str());
    if (!view.tier_detail.empty()) note(view.tier_detail);
    if (bench_wanted(wizard))
      note(
          i18n::tr("Not calibrated: Auto plays the settings estimated for this card and offers the "
                   "calibration at a later launch."));
  }
  const CalibrationWish wished = calibration_wish(wizard);
  if (!wished.span) ImGui::BulletText("%s", i18n::tr("Sharper picture: off, as you chose"));
  if (!wished.rife) ImGui::BulletText("%s", i18n::tr("Smoother motion: off, as you chose"));
  for (const std::string& line : wizard_summary(wizard)) ImGui::BulletText("%s", line.c_str());
  note(i18n::tr("Everything can be changed later in Settings (p). To redo this: kirari --first-run."));
}

}  // namespace kirari::app::play
