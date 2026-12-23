// Video > General > Calibration (settings_calibration.h): the profile's state and its buttons, and under
// Advanced the table of its trials, coloured by their margin.
#include "app/play/ui/menu/settings_calibration.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <utility>

#include <imgui.h>

#include "app/play/bench/calibration_offer.h"
#include "app/play/i18n/i18n.h"
#include "app/play/screen/host_facts.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_pages.h"
#include "core/clock.h"
#include "media/bench_clip.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Battery ---

namespace {

// The battery is read again every five seconds: the box is drawn at each frame while the menu is open.
constexpr std::int64_t kBatteryReadUs = 5'000'000;

void read_battery(CalibrationNote& calibration) {
  const std::int64_t now = host_now_us();
  if (calibration.battery_read_us != 0 && now - calibration.battery_read_us < kBatteryReadUs) return;
  calibration.on_battery = on_battery();
  calibration.battery_read_us = now;
}

}  // namespace

// --- Table rows ---

TrialRating trial_rating(const CandidateTrial& trial, bool recommended) {
  if (trial.lost_percent < 0.0 || trial.target_fps <= 0.0) return TrialRating::Poor;
  if (!trial.unplayed.empty()) return TrialRating::Incomplete;
  const double fps = trial.fps / trial.target_fps;
  const double low = trial.low_fps / trial.target_fps;
  if (trial.holds) {
    if (recommended || (fps >= 0.98 && low >= 0.85 && trial.lost_percent <= 0.5)) return TrialRating::Good;
    return TrialRating::Fair;
  }
  return trial.lost_percent <= 10.0 && fps >= 0.85 ? TrialRating::Fair : TrialRating::Poor;
}

namespace {

ImVec4 color_of(TrialRating rating) {
  switch (rating) {
    case TrialRating::Good:
      return panel::kGood;
    case TrialRating::Fair:
      return ImVec4{1.0F, 0.62F, 0.25F, 1.0F};
    case TrialRating::Incomplete:
      return panel::kNote;
    case TrialRating::Poor:
      break;
  }
  return ImVec4{1.0F, 0.38F, 0.38F, 1.0F};
}

// The reduction before SPAN: the working height, "no" when the image keeps its size (without SPAN, or at
// least the sequence's height).
std::string downscale_text(const ChainCandidate& chain) {
  if (!chain.span || chain.height <= 0 || chain.height >= media::BenchClipSpec{}.height)
    return i18n::tr("no");
  return std::format("{}p", chain.height);
}

}  // namespace

// --- The section ---

bool calibration_section(PlaySettings& d, const SettingsChoices& choices, CalibrationNote& calibration,
                         std::vector<Input>& actions) {
  section(i18n::tr("Calibration"));
  read_battery(calibration);
  const std::optional<MachineCalibration>& profile = choices.profile;
  const WantedMeasure wanted = wanted_of(d);
  const ProfileState state = profile_state(profile, choices.calibration_host, wanted);
  bool applied = false;
  if (!profile) {
    note(i18n::tr("Not calibrated on this display yet: Auto plays the settings estimated for this card."));
  } else {
    panel::wrapped(profile_line(*profile));
    if (state == ProfileState::Fresh)
      ImGui::TextColored(panel::kGood, "%s", i18n::tr("Up to date"));
    else
      note(profile_reason(state, profile, choices.calibration_host, wanted));
    if (d.preset == Preset::Auto && !auto_follows(choices, d))
      note(i18n::tr("Meanwhile, Auto plays the settings estimated for this card."));
    // A profile Auto no longer follows (another card, engine or version, measured on battery) would bring
    // back the estimate, not what it says: "Calibrate now" instead.
    if (d.preset != Preset::Auto && auto_follows(choices, calibrated_profile(d, *profile))) {
      note(i18n::tr("Your own settings play: the profile stays saved."));
      panel::note_row(i18n::tr("Back to the calibrated profile"));
      if (panel::button(i18n::tr("Back to the calibrated profile"))) {
        d = with_preset_chain(calibrated_profile(d, *profile), choices);
        applied = true;
      }
      panel::tip(i18n::tr("Back to the calibrated profile"),
                 i18n::tr("Auto again, with the choices this profile was measured with. Your own settings "
                          "are replaced."),
                 panel::Apply::Reload);
    }
  }
  ImGui::BeginDisabled(calibration.on_battery);
  if (panel::button(i18n::tr("Calibrate now"))) actions.emplace_back(StartCalibration{});
  ImGui::EndDisabled();
  panel::tip(i18n::tr("Calibrate now"),
             i18n::tr("Kirari plays a short test clip with several settings and keeps the finest this PC "
                      "holds without stutter: usually one to two minutes, up to about six on a PC that is "
                      "hard to measure. It measures the settings in use, without the FPS limit: changes not "
                      "applied yet are discarded. Playback closes meanwhile, then resumes at the same spot."),
             panel::Apply::Live,
             panel::unless(!calibration.on_battery,
                           i18n::tr("On battery, the card is slowed down: plug the PC in to calibrate.")));
  if (profile && !profile->tried.empty()) {
    const std::string report = calibration_report(*profile);
    bool copied = calibration.copied == report;
    draw_copy_results(report, copied);
    if (copied) calibration.copied = report;
  }
  return applied;
}

CalibrationModels trial_models(const ChainCandidate& chain, const MachineCalibration& profile,
                               const SettingsChoices& choices) {
  if (chain.finer == profile.chosen.finer) return profile.models;
  const bool matrices = !choices.slow_networks;
  const auto tier = static_cast<Tier>(std::clamp(choices.estimated_tier, 0, kTierCount - 1));
  return chain.finer ? finer_models(matrices) : calibration_models(tier, matrices);
}

bool calibration_trials(PlaySettings& d, const SettingsChoices& choices) {
  if (!choices.profile || choices.profile->tried.empty()) return false;
  section(i18n::tr("Calibration trials"));
  panel::note_row(i18n::tr("Calibration trials"));
  bool applied = false;
  const MachineCalibration& r = *choices.profile;
  note(i18n::tr_format("SPAN: {} in FP16 · RIFE: {}",
                       model_label(r.models.span.empty() ? std::string(kDefaultModelFile) : r.models.span),
                       rife_label(r.models.rife.empty() ? std::string(kLightRifeModel) : r.models.rife)));
  constexpr ImGuiTableFlags kFlags =
      ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_PadOuterX;
  if (ImGui::BeginTable("##bench", 6, kFlags)) {
    ImGui::TableSetupColumn(i18n::tr("Downscale"), ImGuiTableColumnFlags_WidthStretch, 1.2F);
    ImGui::TableSetupColumn(i18n::tr("Upscale"), ImGuiTableColumnFlags_WidthStretch, 1.0F);
    ImGui::TableSetupColumn("RIFE", ImGuiTableColumnFlags_WidthStretch, 1.0F);
    ImGui::TableSetupColumn("FPS", ImGuiTableColumnFlags_WidthStretch, 1.4F);
    ImGui::TableSetupColumn(i18n::tr("1% low"), ImGuiTableColumnFlags_WidthStretch, 1.0F);
    ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableHeadersRow();
    int row = 0;
    for (const CandidateTrial& trial : r.tried) {
      ImGui::PushID(row++);
      const bool recommended = trial.chain == r.chosen;
      const TrialRating rating = trial_rating(trial, recommended);
      const ImVec4 color = color_of(rating);
      ImGui::TableNextRow();
      ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0,
                             ImGui::GetColorU32(ImVec4{color.x, color.y, color.z, 0.14F}));
      const auto cell = [&](const std::string& text) {
        ImGui::TableNextColumn();
        ImGui::TextColored(color, "%s", text.c_str());
      };
      const bool incomplete = rating == TrialRating::Incomplete;
      const bool rendered = trial.lost_percent >= 0.0 && !incomplete;
      cell(downscale_text(trial.chain));
      const auto stage = [&](bool on) {
        return !on ? i18n::tr("off") : trial.chain.finer ? i18n::tr("on, finer") : i18n::tr("on");
      };
      cell(stage(trial.chain.span));
      cell(stage(trial.chain.rife));
      cell(rendered ? std::format("{:.1f} / {:.0f}", i18n::LocalDecimal{trial.fps}, trial.target_fps)
                    : std::string(incomplete ? i18n::tr("Incomplete") : "-"));
      cell(rendered ? std::format("{:.1f}", i18n::LocalDecimal{shown_low_fps(trial)}) : std::string("-"));
      if (ImGui::IsItemHovered() && rendered)
        ImGui::SetTooltip("%s",
                          french_spaces(i18n::tr_format("{:.1f} % lost", shown_loss_percent(trial))).c_str());
      ImGui::TableNextColumn();
      if (ImGui::SmallButton(i18n::tr("Apply"))) {
        d = candidate_settings(trial.chain, std::move(d), trial_models(trial.chain, r, choices));
        applied = true;
      }
      if (recommended) panel::badge(i18n::tr("Recommended"), panel::kGood);
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  note(
      i18n::tr("Green: recommended, with margin. Orange: holds just barely, or misses a little. Red: this "
               "machine cannot keep up."));
  if (const std::string left_out = unplayed_parts(r); !left_out.empty())
    note(i18n::tr_format("Incomplete: could not run in full on this PC ({}).", left_out));
  panel::tip(
      i18n::tr("Interpolation runs in Auto mode. The working resolution goes up to the 1080p of the "
               "test sequence; SPAN doubles it."));
  return applied;
}

}  // namespace kirari::app::play
