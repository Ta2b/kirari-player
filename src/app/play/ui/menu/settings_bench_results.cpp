// "Bench results" (settings_bench_results.h): the bench run again on its thread, then the table of the chains
// tried, coloured by their margin.
#include "app/play/ui/menu/settings_bench_results.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <system_error>
#include <utility>

#include <imgui.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/thread.h"
#include "media/bench_clip.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

MachineNote::~MachineNote() {
  if (stop) stop->request_stop();  // the trials depend on the player that opens this panel
}

namespace {

// --- Bench run again ---

// The bench run again from the panel, on its thread: the same trials as the assistant.
void start_bench(const SettingsChoices& choices, const PlaySettings& base, MachineNote& bench) {
  bench.fraction = std::make_shared<std::atomic<float>>(0.0F);
  bench.stop = std::make_shared<std::stop_source>();
  bench.problem.clear();
  const std::filesystem::path data = choices.settings_dir;
  std::error_code error;
  const BenchPlan plan{
      .executable = choices.place.executable,
      .video = choices.bench_clip,
      .work_dir = calibration_work_dir(data),
      .data = data,
      .display_width = choices.display_width > 0 ? choices.display_width : choices.display_height * 16 / 9,
      .display_height = choices.display_height,
      .display_hdr = choices.hdr_output,
      .display_hz = choices.display_hz,
      .matrices = !choices.slow_networks,
      .requested_engine =
          choices.calibration_host.asks_cuda.value_or(choices.calibration_host.on_cuda) ? "cuda" : "vulkan"};
  const int height = choices.display_height > 0 ? choices.display_height : 1080;
  const auto tier = static_cast<Tier>(std::clamp(choices.estimated_tier, 0, kTierCount - 1));
  bench.pending = start_task<MachineCalibration>(
      "calibration",
      [plan, base, height, tier,
       wish = CalibrationWish{.span = base.auto_sharper, .rife = base.auto_smoother},
       fraction = bench.fraction, stop = bench.stop]() -> std::expected<MachineCalibration, Refusal> {
        try {
          return calibrate_machine(
              plan, base, height, tier, stop->get_token(), [fraction](float f) { fraction->store(f); }, wish);
        } catch (const std::exception& thrown) {  // a thread that throws must not take the player down
          return std::unexpected(Refusal{RefusalCode::ThreadFailed, thrown.what()});
        }
      });
}

// --- Table rows ---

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
  if (!chain.span || chain.height <= 0 || chain.height >= media::BenchClipSpec{}.height) return "no";
  return std::format("{}p", chain.height);
}

// Under the table's header: the models the trials played, and why the Auto does not follow the measurement
// when that is the case (older version, battery, another engine, another card or screen), or that the driver
// has changed since.
void measure_notes(const MachineCalibration& r, const CalibrationHost& host, const PlaySettings& d) {
  note(i18n::tr_format("SPAN: {} in FP16 · RIFE: {}",
                       model_label(r.models.span.empty() ? std::string(kDefaultModelFile) : r.models.span),
                       rife_label(r.models.rife.empty() ? std::string(kLightRifeModel) : r.models.rife)));
  switch (calibration_use(r, host)) {
    case CalibrationUse::OldVersion:
      note(i18n::tr("Measured by an older version: Auto keeps its estimate. Run the calibration again."));
      break;
    case CalibrationUse::OnBattery:
      note(i18n::tr("Measured on battery: Auto keeps its estimate. Run the calibration again plugged in."));
      break;
    case CalibrationUse::OtherEngine:
      note(i18n::tr("Measured with another engine: Auto keeps its estimate. Run the calibration again."));
      break;
    case CalibrationUse::OtherMachine:
      note(i18n::tr(
          "Measured on another card or display: Auto keeps its estimate. Run the calibration again."));
      break;
    case CalibrationUse::Followed:
      // The Auto stages or the stability changed since: Auto measures again (outside Auto, nothing is).
      if (d.preset == Preset::Auto &&
          (tried_stages(r) != CalibrationWish{.span = d.auto_sharper, .rife = d.auto_smoother} ||
           stability_differs(r, d.temporal_fix != TemporalFix::Off, d.temporal_fix_full)))
        note(i18n::tr(
            "Measured for other Auto stages or stability: Auto measures again before the next video, "
            "on mains power."));
      else if (calibration_driver_changed(r, host))
        note(i18n::tr(
            "The graphics driver changed since this measure: run the calibration again to refresh it."));
      break;
  }
}

// The bench run again is finished: its result in the table, and the chain the Auto follows from it, at once.
void collect_bench(const SettingsChoices& choices, MachineNote& bench) {
  if (!bench.pending || bench.pending->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto done = bench.pending->get();
  bench.pending.reset();
  if (done) {
    bench.result = std::move(*done);
    bench.fresh = followed_chain(*bench.result, choices.calibration_host);
  } else if (done.error().code != RefusalCode::Cancelled) {
    log_channel("app")->warn("bench: {} {}", name(done.error().code), done.error().detail);
    bench.problem = visible_error(done.error());
  }
}

}  // namespace

// --- The section ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool bench_results_section(PlaySettings& d, const SettingsChoices& choices, MachineNote& bench,
                           std::vector<Input>& actions) {
  section(i18n::tr("Calibration"));
  bool applied = false;
  if (!bench.read) {
    bench.read = true;
    if (auto loaded = load_calibration_at(choices.settings_dir, choices.calibration_host.display_height,
                                          choices.calibration_host.display_hz))
      bench.result = std::move(*loaded);
  }
  collect_bench(choices, bench);
  if (bench.running()) {
    note(i18n::tr("Testing settings on a very demanding sequence: a few minutes."));
    ImGui::ProgressBar(bench.fraction ? bench.fraction->load() : 0.0F, {-1.0F, 0.0F});
    if (ImGui::Button(i18n::tr("Cancel##calibration"))) bench.stop->request_stop();
    return false;
  }
  if (!bench.problem.empty()) note(i18n::tr_format("The calibration failed: {}", bench.problem));
  if (!bench.result) {
    note(i18n::tr("No calibration yet: the settings are an estimate from the card."));
  } else {
    const MachineCalibration& r = *bench.result;
    note(i18n::tr_format("{} · {} · display {}p", r.gpu.empty() ? i18n::tr("Unknown graphics card") : r.gpu,
                         r.date, r.display_height));
    measure_notes(r, choices.calibration_host, d);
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
        cell(trial.chain.span ? "on" : "off");  // the requested words, in both languages
        cell(trial.chain.rife ? "on" : "off");
        cell(rendered ? std::format("{:.1f} / {:.0f}", i18n::LocalDecimal{trial.fps}, trial.target_fps)
                      : std::string("-"));
        cell(rendered ? std::format("{:.1f}", i18n::LocalDecimal{trial.low_fps}) : std::string("-"));
        if (ImGui::IsItemHovered() && rendered)
          ImGui::SetTooltip("%s",
                            french_spaces(i18n::tr_format("{:.1f} % lost", trial.lost_percent)).c_str());
        ImGui::TableNextColumn();
        if (ImGui::SmallButton(i18n::tr("Apply"))) {
          d = candidate_settings(trial.chain, std::move(d), r.models);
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
    panel::tip(i18n::tr(
        "Interpolation runs in Auto Instant mode. The working resolution goes up to the 1080p of the "
        "test sequence; SPAN doubles it."));
  }
  if (ImGui::Button(bench.result ? i18n::tr("Run the calibration again") : i18n::tr("Run the calibration"))) {
    if (choices.source_file.empty()) {
      start_bench(choices, d, bench);
    } else {
      // During playback: it closes first, its video memory does not skew the measurement.
      actions.emplace_back(StartCalibration{});
      bench.read = false;  // calibration.toml read again on return
    }
  }
  panel::tip(bench.result ? i18n::tr("Run the calibration again") : i18n::tr("Run the calibration"),
             i18n::tr("Measures which settings this machine holds; Auto then follows them. Playback closes "
                      "meanwhile, then resumes at the same spot."));
  return applied;
}

}  // namespace kirari::app::play
