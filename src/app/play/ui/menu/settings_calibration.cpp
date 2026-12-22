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

// --- Profile ---

namespace {

// The battery is read again every five seconds: the box is drawn at each frame while the menu is open.
constexpr std::int64_t kBatteryReadUs = 5'000'000;

}  // namespace

void read_profile(const SettingsChoices& choices, CalibrationNote& calibration) {
  if (const std::int64_t now = host_now_us();
      calibration.battery_read_us == 0 || now - calibration.battery_read_us >= kBatteryReadUs) {
    calibration.on_battery = on_battery();
    calibration.battery_read_us = now;
  }
  const CalibrationHost& host = choices.calibration_host;
  std::string here = display_key(host.display_height, host.display_hz);
  if (calibration.read_for == here) return;
  calibration.read_for = std::move(here);
  calibration.copied = false;
  calibration.profile.reset();
  if (auto loaded = load_calibration_at(choices.settings_dir, host.display_height, host.display_hz))
    calibration.profile = std::move(*loaded);
}

// --- Table rows ---

namespace {

// A row's colour: green, the machine keeps up with margin (the recommended one always is); orange, it barely
// keeps up or barely misses; red, it does not keep up.
enum class Rating : std::uint8_t { Good, Fair, Poor };

Rating rate(const CandidateTrial& trial, bool recommended) {
  if (trial.lost_percent < 0.0 || trial.target_fps <= 0.0) return Rating::Poor;
  const double fps = trial.fps / trial.target_fps;
  const double low = trial.low_fps / trial.target_fps;
  if (trial.holds) {
    if (recommended || (fps >= 0.98 && low >= 0.85 && trial.lost_percent <= 0.5)) return Rating::Good;
    return Rating::Fair;
  }
  return trial.lost_percent <= 10.0 && fps >= 0.85 ? Rating::Fair : Rating::Poor;
}

ImVec4 color_of(Rating rating) {
  switch (rating) {
    case Rating::Good:
      return panel::kGood;
    case Rating::Fair:
      return ImVec4{1.0F, 0.62F, 0.25F, 1.0F};
    case Rating::Poor:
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
  read_profile(choices, calibration);
  const std::optional<MachineCalibration>& profile = calibration.profile;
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
    // A profile Auto no longer follows (another card, engine or version, measured on battery) would bring
    // back the estimate, not what it says: "Calibrate now" instead.
    const bool followed = calibration_use(*profile, choices.calibration_host) == CalibrationUse::Followed;
    if (d.preset == Preset::Auto && !followed)
      note(i18n::tr("Meanwhile, Auto plays the settings estimated for this card."));
    if (d.preset != Preset::Auto && followed) {
      note(i18n::tr("Your own settings play: the profile stays saved."));
      if (ImGui::Button(i18n::tr("Back to the calibrated profile"))) {
        d = with_preset_chain(calibrated_profile(d, *profile), choices);
        applied = true;
      }
      panel::tip(i18n::tr("Back to the calibrated profile"),
                 i18n::tr("Auto again, with the choices this profile was measured with. Your own settings "
                          "are replaced."),
                 panel::Apply::Reload);
    }
  }
  ImGui::BeginDisabled(calibration.on_battery || choices.preparing);
  if (ImGui::Button(i18n::tr("Calibrate now"))) {
    actions.emplace_back(StartCalibration{});
    calibration.read_for.clear();  // read again once the calibration screen closes
  }
  ImGui::EndDisabled();
  panel::tip(i18n::tr("Calibrate now"),
             i18n::tr("Kirari plays a short test clip with several settings and keeps the finest this PC "
                      "holds without stutter: usually one to two minutes, up to about six on a PC that is "
                      "hard to measure. It measures the settings in use, without the FPS limit: changes not "
                      "applied yet are discarded. Playback closes meanwhile, then resumes at the same spot."),
             panel::Apply::Live,
             panel::unless(!calibration.on_battery,
                           i18n::tr("On battery, the card is slowed down: plug the PC in to calibrate.")));
  if (profile && !profile->tried.empty()) draw_copy_results(calibration_report(*profile), calibration.copied);
  return applied;
}

bool calibration_trials(PlaySettings& d, const SettingsChoices& choices, CalibrationNote& calibration) {
  read_profile(choices, calibration);
  if (!calibration.profile || calibration.profile->tried.empty()) return false;
  section(i18n::tr("Calibration trials"));
  bool applied = false;
  const MachineCalibration& r = *calibration.profile;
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
    // Each row with the models it was played with: family 2's (finer) the Quality ones, the others the
    // level's. The profile keeps the chosen row's.
    const bool matrices = !choices.slow_networks;
    const auto tier = static_cast<Tier>(std::clamp(choices.machine_tier, 0, kTierCount - 1));
    const auto models_of = [&](const ChainCandidate& chain) {
      if (chain.finer == r.chosen.finer) return r.models;
      return chain.finer ? finer_models(matrices) : calibration_models(tier, matrices);
    };
    int row = 0;
    for (const CandidateTrial& trial : r.tried) {
      ImGui::PushID(row++);
      const bool recommended = trial.chain == r.chosen;
      const ImVec4 color = color_of(rate(trial, recommended));
      ImGui::TableNextRow();
      ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0,
                             ImGui::GetColorU32(ImVec4{color.x, color.y, color.z, 0.14F}));
      const auto cell = [&](const std::string& text) {
        ImGui::TableNextColumn();
        ImGui::TextColored(color, "%s", text.c_str());
      };
      const bool rendered = trial.lost_percent >= 0.0;
      cell(downscale_text(trial.chain));
      const auto stage = [&](bool on) {
        return !on ? i18n::tr("off") : trial.chain.finer ? i18n::tr("on, finer") : i18n::tr("on");
      };
      cell(stage(trial.chain.span));
      cell(stage(trial.chain.rife));
      cell(rendered ? std::format("{:.1f} / {:.0f}", i18n::LocalDecimal{trial.fps}, trial.target_fps)
                    : std::string("-"));
      cell(rendered ? std::format("{:.1f}", i18n::LocalDecimal{trial.low_fps}) : std::string("-"));
      if (ImGui::IsItemHovered() && rendered)
        ImGui::SetTooltip("%s", french_spaces(i18n::tr_format("{:.1f} % lost", trial.lost_percent)).c_str());
      ImGui::TableNextColumn();
      if (ImGui::SmallButton(i18n::tr("Apply"))) {
        d = candidate_settings(trial.chain, std::move(d), models_of(trial.chain));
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
  panel::tip(
      i18n::tr("Interpolation runs in Auto mode. The working resolution goes up to the 1080p of the "
               "test sequence; SPAN doubles it."));
  return applied;
}

}  // namespace kirari::app::play
