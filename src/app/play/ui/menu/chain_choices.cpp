// The menu's choices drawn from an open chain; the contract is in chain_choices.h.
#include "app/play/ui/menu/chain_choices.h"

#include <filesystem>
#include <utility>
#include <vector>

#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/span_variants.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_stats.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/model_lookup.h"
#include "app/play/screen/display_contract.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/model_choice.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

std::function<void(SettingsChoices&, const PlaySettings&)> motion_models_refresh(const PlayOptions& options,
                                                                                 const PlayerPaths& paths,
                                                                                 const GpuFacts& gpu,
                                                                                 bool gmfss_supported,
                                                                                 GmfssMenuProbe probe) {
  return [options, paths, preference = rife_preference(gpu), gmfss_supported, probe = std::move(probe)](
             SettingsChoices& choices, const PlaySettings& running) mutable {
    auto found = choose_rife_model(options, paths.home, running, preference, paths.models);
    std::optional<ModelChoice> rife;
    if (found) rife = std::move(*found);
    const auto dirs = motion_model_dirs(paths, rife, options.gmfss_dir);
    const auto drba = find_distil_drba(dirs);
    const GmfssAvailability gmfss = gmfss_supported ? probe.read(dirs) : GmfssAvailability{};
    choices.rife_available = rife || drba;
    choices.distil_drba_available = drba.has_value();
    choices.gmfss_available = gmfss.available;
    choices.default_rife_model = rife ? std::move(rife->default_name) : std::string();
    choices.rife_models = rife ? std::move(rife->available) : std::vector<std::string>{};
    choices.rife_folder = dirs.empty() ? std::string() : core::to_utf8(dirs.front());
  };
}

namespace {

// What the loaded engine computes for SPAN's notches: native SPAN, INT8 under Vulkan.
TierEngine span_engine(const Player& p, const ChainEngines& c) {
  if (!c.backend) return {};
  const gpu::BackendCaps caps = c.backend->capabilities();
  return {.native = caps.span_fp16_cutlass,
          .int8 = caps.name == "vulkan" && caps.int8,
          .int8_dir = paths::derived_models(p.paths)};
}

// The chain moved to Vulkan by the kernel verdict or a kept crash: said in the panel, with "Retry".
std::string with_cuda_note(std::string note, bool cuda_set_aside) {
  if (!cuda_set_aside) return note;
  if (!note.empty()) note += ' ';
  note += i18n::tr("Our CUDA kernels are set aside for this chain on this card (see log): Vulkan plays it.");
  return note;
}

}  // namespace

SettingsChoices chain_choices(Player& p, const ChainEngines& c, int auto_peak, bool source_hdr) {
  const media::TrackInfo& video = p.video;
  const double source_fps = fps_of(video.frame_rate);
  const PlaceboScreen& out = p.screen;
  const bool rife_loaded = c.interpolates();
  const std::optional<DrbaModel> drba_file = find_distil_drba(c.model_places);
  const bool gmfss_supported = c.backend && c.backend->capabilities().gmfss;
  GmfssMenuProbe probe;
  const GmfssAvailability gmfss = gmfss_supported ? probe.read(c.model_places) : GmfssAvailability{};
  // The machine's models, whether SPAN runs or not: a disabled upscaling does not empty the menu.
  const std::optional<ModelChoice>& span = c.model ? c.model : c.span_list;
  return SettingsChoices{
      .models = span ? span->available : std::vector<std::string>{},
      .default_model = span ? span->default_name : std::string(),
      .source_width = video.width,
      .source_height = video.height,
      .source_fps = source_fps,
      .source_hdr = source_hdr,
      .source_rate = video.frame_rate,
      .display_hz = display_period_us(out.window()) > 0
                        ? 1e6 / static_cast<double>(display_period_us(out.window()))
                        : 0.0,
      .display_vrr = p.display && p.display->vrr.value_or(false),
      .display_vrr_armed = p.display ? p.display->vrr_armed : std::nullopt,
      .display_oled = p.display && p.display->oled,
      .rife_available = c.rife_model.has_value() || c.drba_found,
      .span_tiers = span ? span_tiers(span->path, span_engine(p, c)) : TierSupport{},
      .distil_drba_available = c.drba_found,
      .gmfss_available = gmfss.available,
      .gmfss_loaded = c.gmfss_use != GmfssUse::Off,
      .gmfss_only_auto_cap = gmfss_auto_cap(c, 0, source_fps),
      .rife_loaded = rife_loaded,
      .opened = c.opened,
      .rife_models = c.rife_choice ? c.rife_choice->available : std::vector<std::string>{},
      .default_rife_model = c.rife_choice ? c.rife_choice->default_name : std::string(),
      .rife_folder = c.model_places.empty() ? std::string() : core::to_utf8(c.model_places.front()),
      .refresh_motion_models =
          motion_models_refresh(p.options, p.paths, gpu_facts(p.screen), gmfss_supported, std::move(probe)),
      .hdr_output = p.screen.hdr_output(),
      .auto_peak = auto_peak,
      .engine_in_use = engine_of_library(p.library->path()),
      .engine_note =
          fallback_note(p.engines, p.library->path(), gpu_facts(p.screen), p.library->passed_over_code()),
      .display_text =
          p.display ? describe(*p.display) : std::string(i18n::tr("EDID unreadable: OLED unknown")),
      .source_file = p.options.file,
      .display_height = display_height(out.window()),
      .stage_note = with_cuda_note(stage_panel_note(c.stage_notes), p.cuda_set_aside)};
}

}  // namespace kirari::app::play
