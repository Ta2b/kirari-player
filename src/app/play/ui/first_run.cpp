// The assistant's engines (first_run.h): engine lines, facts about the card and the driver, settings that
// follow from the choice, labels and summary of the assistant.
#include "app/play/ui/first_run.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/hdr_output.h"
#include "core/engines.h"
#include "core/text.h"

namespace kirari::app::play {

// --- Shared drawing ---

namespace {

constexpr ImVec4 kNote{0.66F, 0.68F, 0.74F, 1.0F};
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

}  // namespace

void note(const std::string& text) {
  ImGui::PushStyleColor(ImGuiCol_Text, kNote);
  panel::wrapped(text.c_str());
  ImGui::PopStyleColor();
}

void section(const char* title) {
  ImGui::Spacing();
  ImGui::PushStyleColor(ImGuiCol_Text, theme::kHeading);
  ImGui::TextUnformatted(title);
  ImGui::PopStyleColor();
  ImGui::Separator();
}

bool accent_button(const char* label, float tall) {
  ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                        inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
  ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
  const bool pressed = ImGui::Button(label, {0.0F, tall});
  ImGui::PopStyleColor(4);
  return pressed;
}

// --- Engines offered and chosen ---

namespace {

// The preferred ones that follow from the chosen engines: the fastest for the networks.
void prefer_chosen(core::Settings& settings) {
  const core::EngineId networks =
      chosen(settings, core::EngineId::Cuda) ? core::EngineId::Cuda : core::EngineId::Vulkan;
  const auto usage = [](core::Usage u) { return static_cast<std::size_t>(u); };
  settings.preferred[usage(core::Usage::Upscale)] = networks;
  settings.preferred[usage(core::Usage::Interpolate)] = networks;
}

}  // namespace

bool chosen(const core::Settings& settings, core::EngineId id) {
  return std::ranges::contains(settings.chosen_engines, id);
}

std::vector<std::filesystem::path> backends_within(std::span<const std::filesystem::path> candidates,
                                                   const core::Settings& engines) {
  // Each library of an optional engine is only tried when chosen; Vulkan, always.
  std::vector<std::filesystem::path> out;
  for (const std::filesystem::path& path : candidates) {
    const std::optional<core::EngineId> id = engine_of_library(path);
    if (id && (*id == core::EngineId::Vulkan || chosen(engines, *id))) out.push_back(path);
  }
  return out;
}

// --- The card and its driver ---

namespace {

// A dedicated NVIDIA or AMD card whose host-visible window is known.
bool rebar_known(const GpuFacts& gpu) {
  constexpr std::uint64_t kDedicated = 3 * kGiB;  // below, shared memory or a card of no interest
  return (gpu.vendor == GpuVendor::Nvidia || gpu.vendor == GpuVendor::Amd) && gpu.vram_bytes >= kDedicated &&
         gpu.host_visible_vram_bytes > 0;
}

bool rebar_wide(const GpuFacts& gpu) {
  return gpu.host_visible_vram_bytes >= gpu.vram_bytes / 4 * 3;
}

}  // namespace

bool rebar_inactive(const GpuFacts& gpu) {
  return rebar_known(gpu) && !rebar_wide(gpu);
}

std::string rebar_text(const GpuFacts& gpu) {
  if (!rebar_known(gpu)) return {};
  const bool wide = rebar_wide(gpu);
  const double size = static_cast<double>(gpu.host_visible_vram_bytes);
  const std::string text = gpu.host_visible_vram_bytes >= kGiB
                               ? i18n::tr_format("{} GB", std::lround(size / static_cast<double>(kGiB)))
                               : i18n::tr_format("{} MB", std::lround(size / (1024.0 * 1024.0)));
  return std::format("{}, {}", wide ? i18n::tr("active") : i18n::tr("inactive"), text);
}

std::string gpu_line(const GpuFacts& gpu) {
  std::string line = gpu.name.empty() ? std::string(i18n::tr("Unknown GPU")) : gpu.name;
  if (gpu.vram_bytes > 0) {
    line +=
        " · " + i18n::tr_format("{} GB", static_cast<int>(std::lround(static_cast<double>(gpu.vram_bytes) /
                                                                      static_cast<double>(kGiB))));
  }
  if (const std::string rebar = rebar_text(gpu); !rebar.empty()) line += " · Resizable BAR " + rebar;
  if (gpu.tensor_cores) line += i18n::tr(" · Tensor cores");
  if (gpu.wmma) line += i18n::tr(" · matrix units (WMMA)");
  return line;
}

std::string cuda_driver_problem(const GpuFacts& gpu) {
  if (gpu.vendor != GpuVendor::Nvidia) return {};
  // NVK runs Vulkan, not CUDA, which needs NVIDIA's driver.
  if (gpu.mesa_nvk) return i18n::tr("CUDA needs the NVIDIA driver (nvidia or nvidia-open)");
  const auto version = nvidia_driver(gpu);
  if (!version || *version >= kCudaDriverMinimum) return {};
  return i18n::tr_format("NVIDIA driver {}.{:02} is too old: CUDA needs {}.{:02} or newer", version->first,
                         version->second, kCudaDriverMinimum.first, kCudaDriverMinimum.second);
}

// --- Screen view and settings that follow from it ---

FirstRunView first_run_view(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& current) {
  FirstRunView view{.gpu = gpu_line(gpu)};
  for (const core::EngineOffer& offer : core::recommend_engines(system_of(gpu, here.os))) {
    EngineRow row{.offer = offer};
    switch (offer.id) {
      case core::EngineId::Vulkan:
        row.usable = true;
        row.status = i18n::tr("bundled with the player");
        break;
      case core::EngineId::Cuda:
        row.usable = here.on_cuda;
        row.status = here.on_cuda ? i18n::tr("bundled with the player") : i18n::tr("not in this build");
        if (std::string problem = cuda_driver_problem(gpu); row.usable && !problem.empty()) {
          row.usable = false;
          row.waits_for_driver = true;
          row.status = std::move(problem);
        }
        break;
    }
    // The engine chooses itself: the one recommend_engines preselects for this card at the first launch, then
    // the one the Engine box keeps (using_engine).
    const bool wanted = current.first_run_done ? chosen(current, offer.id) : offer.preselected;
    row.chosen = offer.id == core::EngineId::Vulkan || (wanted && (row.usable || row.waits_for_driver));
    view.engines.push_back(std::move(row));
  }
  // The engine that will play, not the one installed: Vulkan chosen in the Engine box runs it unfused.
  view.facts.steady_recommended = plays_on_cuda(gpu, here, settings_after(view, current));
  return view;
}

void follow_display(FirstRunView& view, HdrMode mode, bool forced_sdr, std::optional<double> peak_nits) {
  view.facts.hdr_display = hdr_wanted(mode, forced_sdr, peak_nits);
  view.wizard.hdr_display = view.facts.hdr_display;
}

core::Settings settings_after(const FirstRunView& view, core::Settings settings) {
  // Run again, the assistant keeps the engine of the Engine box (using_engine) when it stays chosen: Vulkan
  // picked on an RTX is not turned back into CUDA, which prefer_chosen would do.
  const bool again = settings.first_run_done;
  const auto before = settings.preferred;
  const std::vector<core::EngineId> chosen_before = std::exchange(settings.chosen_engines, {});
  settings.first_run_done = true;
  settings.installed_engines.clear();
  for (const EngineRow& row : view.engines) {
    // An engine the driver refuses for now stays chosen: not written off as Vulkan for good.
    if (row.waits_for_driver && row.chosen) settings.chosen_engines.push_back(row.offer.id);
    if (!row.usable) continue;
    settings.installed_engines.push_back(row.offer.id);
    if (row.chosen || row.offer.id == core::EngineId::Vulkan) settings.chosen_engines.push_back(row.offer.id);
  }
  if (again) {
    // Nor an engine this machine cannot play today (the RTX no longer renders): Vulkan plays meanwhile
    // (engine_to_open), as before the assistant.
    for (const core::EngineId id : chosen_before) {
      const bool offered = std::ranges::any_of(
          view.engines, [id](const EngineRow& row) { return row.offer.id == id && row.usable; });
      if (!offered && !chosen(settings, id)) settings.chosen_engines.push_back(id);
    }
  }
  // settings.toml refuses a preferred engine that is not listed as installed (validate_settings).
  for (const core::EngineId id : settings.chosen_engines)
    if (!std::ranges::contains(settings.installed_engines, id)) settings.installed_engines.push_back(id);
  prefer_chosen(settings);
  if (!again) return settings;
  for (const core::Usage u : {core::Usage::Upscale, core::Usage::Interpolate}) {
    const std::optional<core::EngineId>& kept = before[static_cast<std::size_t>(u)];
    if (kept && chosen(settings, *kept)) settings.preferred[static_cast<std::size_t>(u)] = kept;
  }
  return settings;
}

bool plays_on_cuda(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& engines) {
  return here.on_cuda &&
         engines.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda &&
         gpu.tensor_cores && cuda_driver_problem(gpu).empty();
}

std::optional<core::EngineId> engine_to_open(const GpuFacts& gpu, const EnginesHere& here,
                                             const core::Settings& engines) {
  const std::optional<core::EngineId> preferred =
      engines.preferred[static_cast<std::size_t>(core::Usage::Upscale)];
  return !preferred || plays_on_cuda(gpu, here, engines) ? preferred : core::EngineId::Vulkan;
}

Tier wizard_tier(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& engines) {
  return estimate_for_engine(gpu, plays_on_cuda(gpu, here, engines));
}

PlaySettings within_engines(PlaySettings settings, const core::Settings& engines,
                            std::vector<std::string>& notes) {
  const bool inference = chosen(engines, core::EngineId::Cuda) || chosen(engines, core::EngineId::Vulkan);
  // Anime4K needs no network engine (anime4k_choice.h): its upscaling stays.
  const bool shaders = anime4k_size(settings.model).has_value();
  if (!inference && ((settings.upscale && !shaders) || settings.rife_factor >= 2)) {
    settings.upscale = settings.upscale && shaders;
    settings.rife_factor = 0;
    settings.rife_factor_den = 1;
    notes.emplace_back(i18n::tr("neither CUDA nor Vulkan chosen: no SPAN or RIFE"));
  }
  return settings;
}

std::string chosen_line(const core::Settings& engines) {
  std::string line;
  for (const core::EngineId id : engines.chosen_engines)
    line += line.empty() ? std::string(engine_label(id)) : ", " + std::string(engine_label(id));
  return line;
}

// --- Labels and summary ---

std::string_view engine_label(core::EngineId id) {
  switch (id) {
    case core::EngineId::Vulkan:
      return "Vulkan";
    case core::EngineId::Cuda:
      return "CUDA";
  }
  return "?";
}

std::vector<std::string> engines_summary(const std::vector<EngineRow>& rows) {
  std::string kept;
  std::vector<std::string> refused;
  for (const EngineRow& row : rows) {
    const std::string_view label = engine_label(row.offer.id);
    // The engine recommended for this card unticked on the screen: playback would take the other one without
    // saying so.
    if (row.usable && !row.chosen && row.offer.recommended && row.offer.id != core::EngineId::Vulkan)
      refused.push_back(i18n::tr_format(
          "{}: recommended for this card but not selected. Playback will use a slower engine.", label));
    // The recommended engine this machine cannot take: its reason (driver too old, module missing) is read
    // here.
    if (!row.usable && !row.status.empty() && row.offer.id != core::EngineId::Vulkan && row.offer.recommended)
      refused.push_back(
          row.waits_for_driver && row.chosen
              ? i18n::tr_format("{} is not available yet: {}. Kirari takes it once the driver is updated.",
                                label, row.status)
              : i18n::tr_format("{} is not available here: {}", label, row.status));
    if (!row.chosen || !row.usable) continue;
    kept += (kept.empty() ? "" : ", ") + std::string(label);
  }
  std::vector<std::string> out;
  out.push_back(i18n::tr_format("Engines: {}", kept));
  out.insert(out.end(), refused.begin(), refused.end());
  return out;
}

}  // namespace kirari::app::play
