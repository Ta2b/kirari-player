// GMFSS Fortuna Union in the chain (upscale_gmfss.cpp): its two graphs found next to RIFE, fixed to
// playback's padded planes, built then loaded at the work size. On an engine that has its kernels
// (BackendCaps::gmfss): CUDA, native, and Vulkan, whole. A refusal leaves RIFE alone, the reason in the log,
// remembered for the session.
#include <algorithm>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/motion_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/paths.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_split.h"

namespace kirari::app::play {
namespace {

// Durations announced at the first preparation, for lack of a measured preparation (build_history.h replaces
// them afterwards): measured on an RTX 4070 Ti (720p work) with the former TensorRT builder, pair 1280x768 in
// 179 s, fusion 640x384 in 218 s.
constexpr double kGmfssPairFirstBuildS = 170.0;    // 179 s at 1280x768, brought down to 1280x720
constexpr double kGmfssFusionFirstBuildS = 220.0;  // at 640x384, under kReferencePixels: as is

// A consistent pair of manifests, for the native kernels. motion_720p: GMFlow estimates the motion as if the
// work were in 720p (360p for 1080p work, never under 360p), in multiples of 32; 0 × 0 up to 720p work, where
// the motion is already in 360p.
struct MotionSize {
  int height = 0, width = 0;
};

MotionSize gmfss_motion_size(const PlaySettings& settings, WorkSize work, int fusion_height,
                             int fusion_width) {
  if (!settings.motion_720p || work.height <= kRifeMotionHeight) return {};
  const double ratio = static_cast<double>(kRifeMotionHeight) / work.height;
  const auto multiple = [](double v) { return std::max(32, static_cast<int>(std::lround(v / 32.0)) * 32); };
  return {.height = std::min(fusion_height, multiple(fusion_height * ratio)),
          .width = std::min(fusion_width, multiple(fusion_width * ratio))};
}

std::expected<void, Refusal> select_gmfss_manifests(GmfssModels& models, int height, int width,
                                                    MotionSize motion = {}) {
  if (auto pair = onnx::derive_gmfss_pair(models.pair, height, width, motion.height, motion.width))
    models.pair = std::move(*pair);
  else
    return std::unexpected(std::move(pair.error()));
  if (auto fusion = onnx::derive_gmfss_fused(models.fusion, height, width))
    models.fusion = std::move(*fusion);
  else
    return std::unexpected(std::move(fusion.error()));
  return {};
}

struct GmfssNetworks {
  std::unique_ptr<gpu::Engine> pair;
  std::unique_ptr<gpu::Engine> fusion;
};
using GmfssLoad = std::expected<std::optional<GmfssNetworks>, Refusal>;

GmfssLoad build_gmfss_networks(Player& p, const gpu::BackendInit& init, gpu::Backend& backend,
                               const GmfssModels& models, const kernels::RifeGeometry& g, bool direct) {
  const auto build = [&](const std::filesystem::path& model, const gpu::Shape& shape, std::string name,
                         gpu::Lane lane, double first_s) {
    return prepare_engine(p, init, backend, model, shape,
                          EngineLabel{.name = std::move(name),
                                      .model = core::to_utf8(model.stem()),
                                      .width = static_cast<int>(shape.dims[3]),
                                      .height = static_cast<int>(shape.dims[2]),
                                      .first_build_s = direct ? 1.0 : first_s},
                          lane);
  };
  auto pair =
      build(models.pair, gpu::Shape{.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}},
            i18n::tr("GMFSS (pair)"), gpu::Lane::Pair, kGmfssPairFirstBuildS);
  if (!pair) return std::unexpected(std::move(pair.error()));
  if (!*pair) return std::nullopt;
  auto fusion = build(models.fusion, gpu::Shape{.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                      i18n::tr("GMFSS (fusion)"), gpu::Lane::Interpolate, kGmfssFusionFirstBuildS);
  if (!fusion) return std::unexpected(std::move(fusion.error()));
  if (!*fusion) return std::nullopt;
  return GmfssNetworks{.pair = std::move(**pair), .fusion = std::move(**fusion)};
}

void configure_gmfss(ChainEngines& c, WorkSize size) {
  const auto log = log_channel("app");
  c.gmfss_use = GmfssUse::Only;
  log->info("GMFSS union: every instant at {}x{}", size.width, size.height);
}

}  // namespace

int gmfss_auto_cap(const ChainEngines& c, int cap, double source_fps) {
  // GMFSS at every instant: ×2 (measured on an RTX 4070 Ti).
  if (c.gmfss_use != GmfssUse::Only || source_fps <= 0.0) return cap;
  const int most = gmfss_frame_limit(source_fps);
  return cap > 0 ? std::min(cap, most) : most;
}

GmfssUse gmfss_wanted(const PlaySettings& settings) {
  if (settings.rife_factor < 2) return GmfssUse::Off;
  return settings.motion_engine == MotionEngine::Gmfss ? GmfssUse::Only : GmfssUse::Off;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<bool, StageFailure> load_gmfss(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                             const PlaySettings& settings, InnerFallbacks& inner,
                                             const std::string& library) {
  const GmfssUse use = gmfss_wanted(settings);
  if (use == GmfssUse::Off) return true;
  const auto log = log_channel("app");
  const char* const without = "RIFE instead";
  const gpu::BackendCaps caps = c.backend->capabilities();
  if (!caps.gmfss) {
    log->warn("GMFSS union: engine {} does not run it, {}", c.backend_name, without);
    if (p.notice.empty()) p.notice = i18n::ui_tr("GMFSS unavailable: RIFE plays instead");
    return true;
  }
  // The native kernels (".gmfssfused", ".gmfsspair" manifests) only exist under CUDA: Vulkan builds both
  // whole graphs.
  const bool on_cuda = caps.name == "cuda";
  // An old export can remain in a personal folder ahead of the package's new models.
  std::string dropped;
  const auto usable = find_usable_gmfss(c.model_places, dropped);
  if (!usable) {
    log->warn("GMFSS union refused ({}): {}", usable.error().detail, without);
    if (p.notice.empty()) p.notice = i18n::ui_tr("GMFSS: model not found, RIFE plays instead");
    return true;
  }
  if (!dropped.empty())
    log->warn("GMFSS union: {}; {} instead", dropped, core::to_utf8(usable->pair.filename()));
  const GmfssModels& chosen = *usable;
  const WorkSize size = c.work;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kGmfssAlign);
  const bool cuda_direct = on_cuda;
  std::string key =
      inner_key(cuda_direct ? "gmfss-cuda" : "gmfss", library, chosen.pair, g.padded_width, g.padded_height);
  // Reduced motion only exists in native CUDA: Vulkan keeps the graph's GMFlow, at its size.
  MotionSize motion = gmfss_motion_size(settings, size, g.padded_height / 2, g.padded_width / 2);
  if (motion.height > 0 && !cuda_direct) {
    log->info("GMFSS union: motion at 720p only in direct native CUDA, motion at half the work size");
    motion = {};
  }
  if (motion.height > 0) {
    key += std::format("|motion {}x{}", motion.width, motion.height);
    log->info("GMFSS union: motion estimated at {}x{} (fusion at {}x{})", motion.width, motion.height,
              g.padded_width / 2, g.padded_height / 2);
  }
  if (inner.refused(ChainStage::Motion, key, StagePart::Gmfss) != nullptr) {
    log->info("GMFSS union refused earlier in the session: {}", without);
    return true;
  }
  const auto refused = [&](const Refusal& refusal) -> std::expected<bool, StageFailure> {
    if (!engine_may_retry(refusal))
      return std::unexpected(StageFailure{.refusal = refusal, .stage = ChainStage::Motion});
    log->warn("GMFSS union refused ({}): {}", refusal.detail, without);
    inner.failed(ChainStage::Motion, key, refusal, StagePart::Gmfss);
    return true;
  };
  auto fixed = static_gmfss(chosen, g.padded_width, g.padded_height, paths::derived_models(p.paths));
  if (!fixed) return refused(fixed.error());
  const auto attempt = [&](bool native) -> GmfssLoad {
    if (!native) return build_gmfss_networks(p, init, *c.backend, *fixed, g, false);
    GmfssModels cut = *fixed;
    if (auto manifests = select_gmfss_manifests(cut, g.padded_height / 2, g.padded_width / 2, motion);
        !manifests)
      return std::unexpected(std::move(manifests.error()));
    return build_gmfss_networks(p, init, *c.backend, cut, g, cuda_direct);
  };
  // Under CUDA, the native kernels only, without falling back on the whole graphs; a refusal leaves RIFE in
  // its place, its reason in the log. Vulkan builds both whole graphs.
  auto loaded = attempt(cuda_direct);
  if (!loaded) return refused(loaded.error());
  if (!*loaded) return false;
  c.gmfss_pair = std::move((**loaded).pair);
  c.gmfss_fusion = std::move((**loaded).fusion);
  c.gmfss_motion_720p = motion.height > 0;
  // The reference builds the whole graphs; the motion at 720p has no Vulkan counterpart.
  if (cuda_direct)
    c.native_networks.push_back(
        {.role = NativeRole::Gmfss,
         .model = fixed->pair,
         .fusion = fixed->fusion,
         .size = size,
         .geometry = g,
         .unjudged = motion.height > 0 ? std::format("motion at {}x{}, without a Vulkan counterpart",
                                                     motion.width, motion.height)
                                       : std::string()});
  configure_gmfss(c, size);
  return true;
}

std::expected<bool, StageFailure> load_motion(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                              const PlaySettings& settings, InnerFallbacks& inner,
                                              const std::string& library) {
  const GmfssUse use = gmfss_wanted(settings);
  if (use == GmfssUse::Only) {
    auto gmfss = load_gmfss(p, init, c, settings, inner, library);
    if (!gmfss || !*gmfss) return gmfss;
  }
  auto rife = load_rife(p, init, c, settings, inner, library);
  if (!rife || !*rife) return rife;
  return true;
}

}  // namespace kirari::app::play
