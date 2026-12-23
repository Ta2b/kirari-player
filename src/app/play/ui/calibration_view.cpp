// The calibration screen's drawing and words (calibration_view.h): one centred window, its three stages.
#include "app/play/ui/calibration_view.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

#include <imgui.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/system/updater.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/visible_error.h"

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
    parts.emplace_back(wanted.steady ? i18n::tr("stabilization turned on")
                                     : i18n::tr("stabilization turned off"));
  else if (measured.steady && wanted.steady && measured.steady_full != wanted.steady_full)
    parts.emplace_back(wanted.steady_full ? i18n::tr("stabilization at full size")
                                          : i18n::tr("stabilization at half size"));
  if (measured.engine != "cuda" && measured.kernel_check != wanted.kernel_check)
    parts.emplace_back(wanted.kernel_check ? i18n::tr("kernel check turned on")
                                           : i18n::tr("kernel check turned off"));
  if (measured.engine != "cuda" && measured.fast_precision != wanted.fast_precision)
    parts.emplace_back(wanted.fast_precision ? i18n::tr("precision back to Balance")
                                             : i18n::tr("precision set to Quality"));
  std::string out;
  for (const std::string& part : parts) out += (out.empty() ? "" : ", ") + part;
  return out;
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
      // An update or its undoing: the measure is from another version, newer or older.
      return i18n::tr(
          "The last measure was made by another version of Kirari, whose engines compute differently: it "
          "no longer applies.");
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
    case ProfileState::OtherChoices: {
      const std::string changed = measured ? changed_choices(*measured, wanted) : std::string();
      if (changed.empty()) return i18n::tr("Your choices changed since the last measure.");
      return i18n::tr_format("Your choices changed since the last measure: {}.", changed);
    }
  }
  return {};
}

namespace {

// What a calibration kept, with its RIFE model and the stabilization played.
std::string kept_words(const MachineCalibration& calibration) {
  std::string chain = chain_words(calibration.chosen);
  if (calibration.chosen.rife)
    chain += std::format(" ({})", rife_label(calibration.models.rife.empty() ? std::string(kLightRifeModel)
                                                                             : calibration.models.rife));
  if (calibration.steady.value_or(false)) chain += i18n::tr(", stabilization");
  return chain;
}

std::string gpu_words(const MachineCalibration& calibration) {
  return calibration.gpu.empty() ? std::string(i18n::tr("Unknown graphics card")) : calibration.gpu;
}

}  // namespace

std::string profile_line(const MachineCalibration& calibration) {
  return i18n::tr_format("{} · {} · display {}: {}", calibration.date, gpu_words(calibration),
                         display_words(calibration.display_height, calibration.display_hz),
                         kept_words(calibration));
}

double shown_loss_percent(const CandidateTrial& trial) {
  return trial.lost_per_image >= 0.0 ? 100.0 * trial.lost_per_image : trial.lost_percent;
}

double shown_low_fps(const CandidateTrial& trial) {
  return std::min(trial.low_fps, trial.target_fps);
}

std::string calibration_report(const MachineCalibration& calibration, std::string_view failure) {
  const auto branch = driver_major(calibration.driver);
  const std::string driver =
      branch ? i18n::tr_format("driver branch {}", *branch) : std::string(i18n::tr("driver unknown"));
  const std::string engine = calibration.engine == "cuda"     ? std::string("CUDA")
                             : calibration.engine == "vulkan" ? std::string("Vulkan")
                                                              : std::string(i18n::tr("engine unknown"));
  std::string out = i18n::tr_format("Copied from Kirari {} · measured on {} (measure version {})\n",
                                    installed_version(), calibration.date, calibration.version);
  std::string display = display_words(calibration.display_height, calibration.display_hz);
  if (display.empty()) display = i18n::tr("unknown");
  out += i18n::tr_format("{} · {} · {} · display {}{}\n", gpu_words(calibration), driver, engine, display,
                         calibration.on_battery ? i18n::tr(" · on battery") : "");
  out += failure.empty() ? i18n::tr_format("Kept: {}\n\n", kept_words(calibration))
                         : i18n::tr_format("Did not finish: {}\n\n", failure);
  out += i18n::tr("| Settings tried | Frames per second | 1 % low | Frames lost | Target | Verdict |\n");
  out += "|---|---|---|---|---|---|\n";
  for (const CandidateTrial& trial : calibration.tried) {
    const bool read = trial.lost_percent >= 0.0 && trial.target_fps > 0.0;
    std::string verdict = trial.holds ? i18n::tr("holds") : i18n::tr("does not hold");
    if (!read)
      verdict = i18n::tr("did not play");
    else if (!trial.unplayed.empty())
      verdict = i18n::tr_format("could not run in full ({})", unplayed_words(trial));
    out += read ? std::format("| {} | {:.1f} | {:.1f} | {:.1f} % | {:.0f} | {} |\n", chain_words(trial.chain),
                              trial.fps, shown_low_fps(trial), shown_loss_percent(trial), trial.target_fps,
                              verdict)
                : std::format("| {} | | | | | {} |\n", chain_words(trial.chain), verdict);
  }
  return out;
}

std::string failure_words(const Refusal& refusal) {
  if (refusal.key == kTrialSilentKey)
    return i18n::tr("a test player stopped without measuring (details in the log)");
  if (refusal.key == kTrialTimedOutKey)
    return i18n::tr("a test player took too long to start: the card may still be preparing its engines");
  if (refusal.key == kMotionUnseenKey)
    return i18n::tr("this display shows no frame in between, there is nothing to measure");
  return visible_error(refusal);
}

bool profile_saved(const CalibrationView& view) {
  return !view.failed && !view.not_saved;
}

bool apply_offered(const CalibrationView& view) {
  return view.custom && profile_saved(view);
}

std::string result_headline(const MachineCalibration& calibration) {
  if (calibration.on_battery) return i18n::tr("Measured on battery: the profile is not saved");
  if (calibration.unsaved) return i18n::tr("Measured, but the profile could not be saved");
  return i18n::tr("Calibration profile saved for this display");
}

std::string result_note(const MachineCalibration& calibration) {
  if (calibration.on_battery)
    return i18n::tr(
        "The PC ran on battery during the measure, which slows the card down: this profile is not saved and "
        "Auto keeps what it played. Measure again on mains power.");
  if (calibration.unsaved)
    return i18n::tr(
        "The profile of this display could not be written (disk full, or a folder that cannot be written?): "
        "Auto keeps what it played. Measure again once this is fixed.");
  if (!calibration.chosen.span && !calibration.chosen.rife)
    return i18n::tr(
        "Nothing held on this PC: Kirari plays the videos as they are, without upscaling or "
        "interpolation.");
  return calibration_notice(calibration);
}

void draw_copy_results(const std::string& report, bool& copied) {
  if (ImGui::Button(i18n::tr("Copy the results"))) {
    ImGui::SetClipboardText(report.c_str());
    copied = true;
  }
  note(copied ? i18n::tr("Copied: paste them in a message, a forum post or a bug report.")
              : i18n::tr("Each trial and its frame rates, as a table to share. Nothing is sent anywhere."));
}

// --- Drawing ---

namespace {

// The main button, in the accent colour like the assistant's.
bool primary(const char* label, float tall) {
  const bool pressed = accent_button(label, tall);
  ImGui::SetItemDefaultFocus();  // on the keyboard, Enter goes from the main button
  return pressed;
}

// A trial line: its chain, its verdict and what it reached.
void trial_line(const CandidateTrial& trial) {
  const bool read = trial.lost_percent >= 0.0 && trial.target_fps > 0.0;
  // A trial that left a part of its chain out: neither the card nor its frame rate is the reason.
  const std::string part = read ? unplayed_words(trial) : std::string();
  const char* verdict = trial.holds ? i18n::tr("Holds") : i18n::tr("Does not hold");
  if (!read)
    verdict = i18n::tr("Did not play");
  else if (!part.empty())
    verdict = i18n::tr("Incomplete");
  ImGui::TextColored(trial.holds ? panel::kGood : panel::kWarn, "%s", verdict);
  ImGui::SameLine();
  std::string reached = chain_words(trial.chain);
  if (!part.empty())
    reached = i18n::tr_format("{} · could not run in full ({})", reached, part);
  else if (read)
    reached =
        i18n::tr_format("{} · {:.1f} frames per second for {:.0f}", reached, trial.fps, trial.target_fps);
  // Wrapped: in French or at a large scale, a long chain went past the fixed-width window.
  ImGui::PushTextWrapPos(0.0F);
  ImGui::TextUnformatted(reached.c_str());
  ImGui::PopTextWrapPos();
}

bool escape_pressed() {
  return ImGui::IsKeyPressed(ImGuiKey_Escape, false);
}

void draw_running(CalibrationView& view, float tall) {
  draw_calibration_progress(view.progress);
  ImGui::Spacing();
  if (view.stopping) {
    ImGui::BeginDisabled();
    ImGui::Button(i18n::tr("Stopping…"), {0.0F, tall});
    ImGui::EndDisabled();
  } else if (ImGui::Button(i18n::tr("Stop"), {0.0F, tall})) {
    view.stop = true;
  }
  ImGui::SameLine();
  note(i18n::tr("Stop saves nothing: the settings stay as they were."));
  note(i18n::tr("For an exact measure, leave games and other heavy applications closed until the end."));
}

void draw_done(CalibrationView& view, float tall) {
  ImGui::PushStyleColor(ImGuiCol_Text, view.failed ? panel::kWarn : panel::kGood);
  panel::wrapped(view.headline);
  ImGui::PopStyleColor();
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
  if (profile_saved(view))
    note(
        i18n::tr("Everything stays editable in the settings: Video > General > Calibration brings this "
                 "profile back."));
  ImGui::Spacing();
  // Escape leaves by the choice that keeps the user's own settings; the running measure has no such key, so
  // that an Escape meant for full screen does not throw minutes of measure away.
  if (apply_offered(view)) {
    if (primary(i18n::tr("Apply the calibrated profile"), tall)) view.close = true;
    panel::same_line_if_fits(i18n::tr("Keep my settings"));
    if (ImGui::Button(i18n::tr("Keep my settings"), {0.0F, tall}) || escape_pressed()) view.keep_mine = true;
  } else if (primary(i18n::tr("Continue"), tall) || escape_pressed()) {
    view.close = true;
  }
  if (view.offer_without_steady) {
    panel::same_line_if_fits(i18n::tr("Measure without stabilization"));
    ImGui::BeginDisabled(view.on_battery);  // no measure starts on battery
    if (ImGui::Button(i18n::tr("Measure without stabilization"), {0.0F, tall})) view.without_steady = true;
    ImGui::EndDisabled();
    note(
        i18n::tr("Stabilization costs the card a lot: without it, the stage removed above may fit. About one "
                 "more minute."));
  }
  if (!view.report.empty()) {
    ImGui::Spacing();
    draw_copy_results(view.report, view.copied);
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
  panel::wrapped(spent);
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
  const char* title = view.stage == CalibrationStage::Running ? i18n::tr("Calibrating Kirari for this PC")
                                                              : i18n::tr("Calibration of Kirari for this PC");
  // One window whatever the stage: the title changes, not the window (###).
  if (ImGui::Begin(std::format("{}###calibration", title).c_str(), nullptr, kFlags)) {
    const float tall = ImGui::GetFrameHeight() * 1.4F;
    switch (view.stage) {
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
