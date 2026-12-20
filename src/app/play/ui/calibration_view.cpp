// The calibration screen's drawing and words (calibration_view.h): one centred window, its three stages.
#include "app/play/ui/calibration_view.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

#include <imgui.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

// --- Words ---

std::string chain_words(const ChainCandidate& chain) {
  std::string out;
  if (chain.span && chain.rife)
    out = i18n::tr_format("Sharper from {}p, smoother motion", chain.height);
  else if (chain.span)
    out = i18n::tr_format("Sharper from {}p", chain.height);
  else if (chain.rife)
    out = i18n::tr("Smoother motion, the picture at its own size");
  else
    out = i18n::tr("The video as it is");
  if (chain.finer) out += i18n::tr(", finest models");
  return out;
}

namespace {

std::string display_words(int height, double hz) {
  if (height <= 0) return {};
  return hz > 0.0 ? i18n::tr_format("{}p, {:.0f} Hz", height, hz) : i18n::tr_format("{}p", height);
}

// What changed in the user's choices since the measure, in a few words each.
std::string changed_choices(const MachineCalibration& measured, const WantedMeasure& wanted) {
  std::vector<std::string> parts;
  const CalibrationWish tried = tried_stages(measured);
  if (tried.span != wanted.wish.span)
    parts.emplace_back(wanted.wish.span ? i18n::tr("sharper picture ticked")
                                        : i18n::tr("sharper picture unticked"));
  if (tried.rife != wanted.wish.rife)
    parts.emplace_back(wanted.wish.rife ? i18n::tr("smoother motion ticked")
                                        : i18n::tr("smoother motion unticked"));
  if (measured.steady && *measured.steady != wanted.steady)
    parts.emplace_back(wanted.steady ? i18n::tr("less flicker turned on")
                                     : i18n::tr("less flicker turned off"));
  else if (measured.steady && wanted.steady && measured.steady_full != wanted.steady_full)
    parts.emplace_back(wanted.steady_full ? i18n::tr("stabilization at full size")
                                          : i18n::tr("stabilization at half size"));
  std::string out;
  for (const std::string& part : parts) out += (out.empty() ? "" : ", ") + part;
  return out;
}

std::string driver_change(const MachineCalibration& measured, const CalibrationHost& host) {
  const auto before = driver_major(measured.driver);
  const auto now = driver_major(host.driver);
  if (!before || !now)
    return i18n::tr("The graphics driver changed since the last measure: the card's speed may have moved.");
  return i18n::tr_format(
      "The graphics driver changed since the last measure (branch {} instead of {}): the card's speed may "
      "have moved.",
      *now, *before);
}

}  // namespace

std::string profile_reason(ProfileState state, const std::optional<MachineCalibration>& measured,
                           const CalibrationHost& host, const WantedMeasure& wanted) {
  switch (state) {
    case ProfileState::Fresh:
      return {};
    case ProfileState::Missing: {
      const std::string display = display_words(host.display_height, host.display_hz);
      if (display.empty()) return i18n::tr("Kirari has not measured this PC yet.");
      return i18n::tr_format("Kirari has not measured this PC on this display yet ({}).", display);
    }
    case ProfileState::OldVersion:
      return i18n::tr(
          "Kirari was updated and its engines compute differently: the last measure no longer applies.");
    case ProfileState::OtherCard:
      return i18n::tr_format("The graphics card changed since the last measure: {} instead of {}.", host.gpu,
                             measured ? measured->gpu : std::string());
    case ProfileState::OtherEngine:
      // From the engine of the measure (calibration_use): a CUDA asked for that falls back to Vulkan plays
      // through Vulkan, whatever settings.toml says.
      return measured && (measured->engine == "cuda" || measured->requested_engine == "cuda")
                 ? i18n::tr(
                       "Kirari now plays through Vulkan instead of CUDA: the measure made with CUDA no "
                       "longer applies.")
                 : i18n::tr(
                       "Kirari now plays through CUDA instead of Vulkan: the measure made with Vulkan no "
                       "longer applies.");
    case ProfileState::OnBattery:
      return i18n::tr("The last measure ran on battery, with a slowed-down card.");
    case ProfileState::DriverChanged:
      return measured ? driver_change(*measured, host) : std::string();
    case ProfileState::OtherChoices: {
      const std::string changed = measured ? changed_choices(*measured, wanted) : std::string();
      if (changed.empty()) return i18n::tr("Your choices changed since the last measure.");
      return i18n::tr_format("Your choices changed since the last measure: {}.", changed);
    }
  }
  return {};
}

std::string profile_line(const MachineCalibration& calibration) {
  std::string chain = chain_words(calibration.chosen);
  if (calibration.chosen.rife)
    chain += std::format(" ({})", rife_label(calibration.models.rife.empty() ? std::string(kLightRifeModel)
                                                                             : calibration.models.rife));
  if (calibration.steady.value_or(false)) chain += i18n::tr(", less flicker");
  return i18n::tr_format("{} · {} · display {}: {}", calibration.date,
                         calibration.gpu.empty() ? i18n::tr("Unknown graphics card") : calibration.gpu,
                         display_words(calibration.display_height, calibration.display_hz), chain);
}

const char* later_words(const CalibrationView& view) {
  if (!view.at_startup) return i18n::tr("Later: Kirari keeps its current settings.");
  if (view.video_waiting)
    return view.never_again
               ? i18n::tr(
                     "Later: the video starts with the current settings, and Kirari no longer asks at "
                     "startup.")
               : i18n::tr(
                     "Later: the video starts with the current settings, and Kirari asks again at the "
                     "next launch.");
  return view.never_again
             ? i18n::tr("Later: Kirari keeps its current settings and no longer asks at startup.")
             : i18n::tr("Later: Kirari keeps its current settings and asks again at the next launch.");
}

// --- Drawing ---

namespace {

// The main button, in the accent colour like the assistant's.
bool primary(const char* label, float tall) {
  ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                        inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
  ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
  const bool pressed = ImGui::Button(label, {0.0F, tall});
  ImGui::SetItemDefaultFocus();  // on the keyboard, Enter goes from the main button
  ImGui::PopStyleColor(4);
  return pressed;
}

// A trial line: its chain, its verdict and what it reached.
void trial_line(const CandidateTrial& trial) {
  const bool read = trial.lost_percent >= 0.0 && trial.target_fps > 0.0;
  ImGui::TextColored(trial.holds ? panel::kGood : panel::kWarn, "%s",
                     trial.holds ? i18n::tr("Holds") : i18n::tr("Does not hold"));
  ImGui::SameLine();
  const std::string reached = read ? i18n::tr_format("{} · {:.1f} frames per second for {:.0f}",
                                                     chain_words(trial.chain), trial.fps, trial.target_fps)
                                   : i18n::tr_format("{} · did not play", chain_words(trial.chain));
  ImGui::TextUnformatted(reached.c_str());
}

bool escape_pressed() {
  return ImGui::IsKeyPressed(ImGuiKey_Escape, false);
}

void draw_ask(CalibrationView& view, float tall) {
  if (!view.why.empty()) {
    ImGui::TextWrapped("%s", view.why.c_str());
    ImGui::Spacing();
  }
  note(i18n::tr(
      "Kirari plays a short test clip with several settings and keeps the finest this PC holds "
      "without stutter. Usually one to two minutes, up to about six on a PC that is hard to measure. "
      "Your videos are not touched, and you can stop at any time."));
  note(i18n::tr("For an exact measure, close games and other heavy applications first."));
  ImGui::Spacing();
  ImGui::TextUnformatted(i18n::tr("What Kirari measures:"));
  ImGui::Checkbox(i18n::tr("Sharper picture"), &view.sharper);
  ImGui::Checkbox(i18n::tr("Smoother motion"), &view.smoother);
  ImGui::Checkbox(i18n::tr("Less flicker"), &view.steadier);
  ImGui::Spacing();
  const bool nothing = !view.sharper && !view.smoother;
  if (nothing) note(i18n::tr("Tick a sharper picture or smoother motion: nothing else is measured."));
  note(later_words(view));
  ImGui::Spacing();
  ImGui::BeginDisabled(nothing);
  if (primary(i18n::tr("Calibrate now"), tall)) view.start = true;
  ImGui::EndDisabled();
  ImGui::SameLine();
  // Escape answers like any dialog's Cancel: the choice that changes nothing.
  if (ImGui::Button(i18n::tr("Later"), {0.0F, tall}) || escape_pressed()) view.later = true;
  if (view.at_startup) {
    ImGui::Spacing();
    ImGui::Checkbox(i18n::tr("Don't offer again at startup"), &view.never_again);
    if (view.never_again)
      note(i18n::tr("Video > General > Calibration can still calibrate, and offer it again."));
  }
}

void draw_running(CalibrationView& view, float tall) {
  draw_calibration_progress(view.progress);
  ImGui::Spacing();
  if (ImGui::Button(i18n::tr("Stop"), {0.0F, tall})) view.stop = true;
  ImGui::SameLine();
  note(i18n::tr("Nothing is saved: the settings stay as they were."));
}

void draw_done(CalibrationView& view, float tall) {
  ImGui::TextColored(view.failed ? panel::kWarn : panel::kGood, "%s", view.headline.c_str());
  ImGui::Spacing();
  for (const StageVerdict& stage : view.verdicts) {
    ImGui::TextColored(stage.kept ? panel::kGood : panel::kWarn, "%s",
                       stage.kept ? i18n::tr("Kept") : i18n::tr("Removed"));
    ImGui::SameLine();
    ImGui::TextUnformatted(stage.name.c_str());
    if (!stage.detail.empty()) note(stage.detail);
  }
  if (!view.note.empty()) {
    ImGui::Spacing();
    note(view.note);
  }
  if (!view.failed)
    note(
        i18n::tr("Everything stays editable in the settings: Video > General > Calibration brings this "
                 "profile back."));
  ImGui::Spacing();
  // Escape leaves by the choice that keeps the user's own settings; the running measure has no such key, so
  // that an Escape meant for full screen does not throw minutes of measure away.
  if (view.custom) {
    if (primary(i18n::tr("Apply the calibrated profile"), tall)) view.close = true;
    ImGui::SameLine();
    if (ImGui::Button(i18n::tr("Keep my settings"), {0.0F, tall}) || escape_pressed()) view.keep_mine = true;
  } else if (primary(i18n::tr("Continue"), tall) || escape_pressed()) {
    view.close = true;
  }
  if (view.offer_without_steady) {
    ImGui::SameLine();
    if (ImGui::Button(i18n::tr("Measure without stability"), {0.0F, tall})) view.without_steady = true;
    note(
        i18n::tr("Stability costs the card a lot: without it, the stage removed above may fit. About one "
                 "more minute."));
  }
}

}  // namespace

void draw_calibration_progress(const CalibrationProgress& progress) {
  ImGui::PushStyleColor(ImGuiCol_PlotHistogram, theme::accent());
  ImGui::ProgressBar(std::clamp(progress.fraction, 0.0F, 1.0F), {-1.0F, 0.0F}, "");  // the time says it
  ImGui::PopStyleColor();
  // Past the usual duration: the time spent, and what "Stop" keeps.
  const int minutes = progress.elapsed_s / 60;
  const int seconds = progress.elapsed_s % 60;
  std::string spent;
  if (!progress.running)
    spent = i18n::tr_format("{}:{:02} spent", minutes, seconds);
  else if (progress.elapsed_s < static_cast<int>(kUsualCalibrationSeconds))
    spent = i18n::tr_format("{}:{:02} spent · usually one to two minutes", minutes, seconds);
  else
    spent = i18n::tr_format("{}:{:02} spent · longer on this PC; Stop keeps your settings", minutes, seconds);
  ImGui::TextUnformatted(spent.c_str());
  if (progress.trying)
    note(i18n::tr_format("Trying: {}", chain_words(*progress.trying)));
  else if (progress.running)
    note(i18n::tr("Preparing the test clip"));
  if (!progress.note.empty()) note(progress.note);
  for (const CandidateTrial& trial : progress.trials) trial_line(trial);
}

void draw_calibration(CalibrationView& view, float scale) {
  const ImGuiIO& io = ImGui::GetIO();
  const float pad = 24.0F * scale;
  // A fixed width, the height of what the stage shows: the trial lines lengthen it as they come.
  const float width = std::min(680.0F * scale, io.DisplaySize.x - (2.0F * pad));
  ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5F, io.DisplaySize.y * 0.5F}, ImGuiCond_Always, {0.5F, 0.5F});
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, io.DisplaySize.y - (2.0F * pad)});
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings;
  const char* title = view.stage == CalibrationStage::Ask ? i18n::tr("Calibrate Kirari for this PC?")
                      : view.stage == CalibrationStage::Running
                          ? i18n::tr("Calibrating Kirari for this PC")
                          : i18n::tr("Calibration of Kirari for this PC");
  // One window whatever the stage: the title changes, not the window (###).
  if (ImGui::Begin(std::format("{}###calibration", title).c_str(), nullptr, kFlags)) {
    const float tall = ImGui::GetFrameHeight() * 1.4F;
    switch (view.stage) {
      case CalibrationStage::Ask:
        draw_ask(view, tall);
        break;
      case CalibrationStage::Running:
        draw_running(view, tall);
        break;
      case CalibrationStage::Done:
        draw_done(view, tall);
        break;
    }
  }
  ImGui::End();
}

}  // namespace kirari::app::play
