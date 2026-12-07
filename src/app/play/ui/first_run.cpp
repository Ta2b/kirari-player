// Les moteurs de l'assistant (first_run.h) : lignes des moteurs, faits de la carte et du pilote, réglages qui
// découlent du choix, libellés et résumé de l'assistant.
#include "app/play/ui/first_run.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include <imgui.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/menu/panel_style.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/auto_config.h"
#include "core/engines.h"
#include "core/text.h"

namespace kirari::app::play {

// --- Dessin partagé ---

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

// --- Moteurs proposés et choisis ---

namespace {

// Les préférés qui découlent des moteurs choisis : le plus rapide pour les réseaux.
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
  // Chaque bibliothèque d'un moteur facultatif ne s'essaie que choisie ; Vulkan, toujours.
  std::vector<std::filesystem::path> out;
  for (const std::filesystem::path& path : candidates) {
    const std::optional<core::EngineId> id = engine_of_library(path);
    if (id && (*id == core::EngineId::Vulkan || chosen(engines, *id))) out.push_back(path);
  }
  return out;
}

// --- La carte et son pilote ---

namespace {

// Une carte dédiée NVIDIA ou AMD dont la fenêtre visible de l'hôte est connue.
bool rebar_known(const GpuFacts& gpu) {
  constexpr std::uint64_t kDedicated = 3 * kGiB;  // en dessous, mémoire partagée ou carte sans intérêt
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
  // A37-11 : NVK fait tourner Vulkan, pas CUDA, qui demande le pilote de NVIDIA.
  if (gpu.mesa_nvk) return i18n::tr("CUDA needs the NVIDIA driver (nvidia or nvidia-open)");
  const auto version = nvidia_driver(gpu);
  if (!version || *version >= kCudaDriverMinimum) return {};
  return i18n::tr_format("NVIDIA driver {}.{:02} is too old: CUDA needs {}.{:02} or newer", version->first,
                         version->second, kCudaDriverMinimum.first, kCudaDriverMinimum.second);
}

// --- Vue de l'écran et réglages qui en découlent ---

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
          row.status = std::move(problem);
        }
        break;
    }
    // Le moteur se choisit seul : celui que recommend_engines présélectionne pour cette carte au premier
    // lancement, ensuite celui que l'encadré Moteur garde (using_engine).
    const bool wanted = current.first_run_done ? chosen(current, offer.id) : offer.preselected;
    row.chosen = offer.id == core::EngineId::Vulkan || (wanted && row.usable);
    view.engines.push_back(std::move(row));
  }
  return view;
}

core::Settings settings_after(const FirstRunView& view, core::Settings settings) {
  settings.first_run_done = true;
  settings.chosen_engines.clear();
  settings.installed_engines.clear();
  for (const EngineRow& row : view.engines) {
    if (!row.usable) continue;
    settings.installed_engines.push_back(row.offer.id);
    if (row.chosen || row.offer.id == core::EngineId::Vulkan) settings.chosen_engines.push_back(row.offer.id);
  }
  prefer_chosen(settings);
  return settings;
}

PlaySettings within_engines(PlaySettings settings, const core::Settings& engines,
                            std::vector<std::string>& notes) {
  const bool inference = chosen(engines, core::EngineId::Cuda) || chosen(engines, core::EngineId::Vulkan);
  // Anime4K ne demande aucun moteur de réseau (anime4k_choice.h) : son agrandissement reste.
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

// --- Libellés et résumé ---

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
    // Le moteur recommandé pour cette carte décoché à l'écran : la lecture prendrait l'autre sans le
    // dire (A25-02).
    if (row.usable && !row.chosen && std::ranges::contains(row.offer.badges, core::Badge::Recommended) &&
        row.offer.id != core::EngineId::Vulkan)
      refused.push_back(i18n::tr_format(
          "{}: recommended for this card but not selected. Playback will use a slower engine.", label));
    // Le moteur recommandé que ce poste ne peut pas prendre : sa raison (pilote trop ancien, module absent)
    // se lit ici (A25-13).
    if (!row.usable && !row.status.empty() && row.offer.id != core::EngineId::Vulkan &&
        std::ranges::contains(row.offer.badges, core::Badge::Recommended))
      refused.push_back(i18n::tr_format("{} is not available here: {}", label, row.status));
    if (!row.chosen || !row.usable) continue;
    kept += (kept.empty() ? "" : ", ") + std::string(label);
  }
  std::vector<std::string> out;
  out.push_back(i18n::tr_format("Engines: {}", kept));
  out.insert(out.end(), refused.begin(), refused.end());
  return out;
}

// --- Dessin de l'écran ---

void draw_first_run(FirstRunView& view, float scale) {
  draw_wizard(view, scale);
}

}  // namespace kirari::app::play
