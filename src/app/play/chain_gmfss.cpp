// GMFSS Fortuna Union dans la chaîne (upscale_gmfss.cpp) : ses deux graphes trouvés à côté de RIFE, fixés aux
// plans remplis de la lecture, construits puis chargés. Le mélange (niveau Élevé : RIFE 4.26 et GMFSS au
// milieu des paires fortes) à la taille où RIFE mesure ; GMFSS seul à la taille de travail. TensorRT
// seulement (BackendCaps::gmfss : GMFlow et ses transformeurs). Un refus laisse RIFE seul, la raison au
// journal, retenu pour la séance (C08-12).
#include <algorithm>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "app/play/chain_setup.h"
#include "app/play/gmfss_fallback.h"
#include "app/play/gmfss_model.h"
#include "app/play/i18n.h"
#include "app/play/paths.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_pair_split.h"

namespace kirari::app::play {
namespace {

// Premières constructions mesurées dans le lecteur sur une RTX 4070 Ti (travail 720p) :
// paire 1280x768 en 179 s, fusion 640x384 en 218 s (trtexec, mêmes réglages).
constexpr double kGmfssPairFirstBuildS = 170.0;    // 179 s à 1280x768, ramenés à 1280x720
constexpr double kGmfssFusionFirstBuildS = 220.0;  // à 640x384, sous kReferencePixels : telle quelle

// Une paire de manifestes cohérente, ou les deux ONNX entiers au repli.
std::expected<void, Refusal> select_gmfss_manifests(GmfssModels& models, int height, int width) {
  if (auto pair = prepare::derive_gmfss_pair(models.pair, models.pair, height, width))
    models.pair = std::move(*pair);
  else
    return std::unexpected(std::move(pair.error()));
  if (auto fusion = prepare::derive_gmfss_fused(models.fusion, height, width))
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
  // Les deux graphes sans pavage L2 ni niveau 5 (gpu::ModelSpec::tuned).
  const auto build = [&](const std::filesystem::path& model, const gpu::Shape& shape, std::string name,
                         gpu::Lane lane, double first_s) {
    return prepare_engine(p, init, backend, model, shape,
                          EngineLabel{.name = std::move(name),
                                      .model = core::to_utf8(model.stem()),
                                      .width = static_cast<int>(shape.dims[3]),
                                      .height = static_cast<int>(shape.dims[2]),
                                      .first_build_s = direct ? 1.0 : first_s,
                                      .tuned = false},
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

void configure_gmfss(ChainEngines& c, const PlaySettings& settings, const PlayOptions& options,
                     const GmfssModels& chosen, WorkSize size, GmfssUse use) {
  const auto log = log_channel("app");
  c.gmfss_use = use;
  // Très élevé par le mélange : chaque paire qui bouge (seuil 0).
  c.gmfss_px =
      settings.motion_engine == MotionEngine::Gmfss ? 0.0F : static_cast<float>(settings.gmfss_motion);
  c.gmfss_half_loaded = !chosen.half_pair.empty() && chosen.pair == chosen.half_pair;
  GmfssCost cost = gmfss_cost(size, c.gmfss_half_loaded);
  if (const auto& budget = options.gmfss_budget) {
    cost = {.total_us = budget->pair_us + budget->key_us, .pair_us = budget->pair_us};
    log->info("GMFSS : budget d'essai paire {:.2f} ms et clé {:.2f} ms ({}×{})",
              static_cast<double>(budget->pair_us) / 1000.0, static_cast<double>(budget->key_us) / 1000.0,
              size.width, size.height);
  }
  c.gmfss_cost_us = cost.total_us;
  c.gmfss_pair_us = cost.pair_us;
  log->info("GMFSS union : {} en {}x{}",
            use == GmfssUse::Only ? "à chaque instant"
            : c.gmfss_px == 0.0F  ? "au milieu de chaque paire"
                                  : "au milieu des paires fortes",
            size.width, size.height);
}

}  // namespace

GmfssCost gmfss_cost(WorkSize size, bool half) {
  // Mesuré sur une RTX 4070 Ti à 1280x720 : paire 35 ms (12 au demi-flot), fusion 12 ms, splats 3,3 ms ;
  // à l'échelle des pixels.
  constexpr double kReference = 1280.0 * 720.0;
  const double scale = static_cast<double>(size.width) * static_cast<double>(size.height) / kReference;
  const auto us = [scale](double ms) { return static_cast<std::int64_t>(std::llround(ms * 1000.0 * scale)); };
  const double pair_ms = half ? 12.0 : 35.0;
  return {.total_us = us(pair_ms + 12.0 + 3.3), .pair_us = us(pair_ms)};
}

int gmfss_auto_cap(const ChainEngines& c, int cap, double source_fps) {
  // GMFSS à chaque instant : ×2, ×2,5 avec le demi-flot chargé (mesuré sur une RTX 4070 Ti).
  // Le mélange (Élevé, Très élevé) vise l'écran : les clés GMFSS servent de sources à RIFE, qui fait
  // toutes les autres images ; le crédit de temps décide des clés, une paire sans crédit reste à RIFE seul.
  if (c.gmfss_use != GmfssUse::Only || source_fps <= 0.0) return cap;
  const int most = gmfss_frame_limit(source_fps, c.gmfss_half_loaded);
  return cap > 0 ? std::min(cap, most) : most;
}

GmfssUse gmfss_wanted(const PlaySettings& settings) {
  if (settings.rife_factor < 2) return GmfssUse::Off;
  // Très élevé : le milieu de chaque paire par la chaîne du mélange (RIFE en secours), ou la fusion à chaque
  // instant sans RIFE (gmfss_every_instant).
  if (settings.motion_engine == MotionEngine::Gmfss)
    return settings.gmfss_every_instant ? GmfssUse::Only : GmfssUse::Middle;
  return settings.motion_engine == MotionEngine::Rife && settings.gmfss_middle ? GmfssUse::Middle
                                                                               : GmfssUse::Off;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<bool, StageFailure> load_gmfss(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                             const PlaySettings& settings, InnerFallbacks& inner,
                                             const std::string& library) {
  const GmfssUse use = gmfss_wanted(settings);
  if (use == GmfssUse::Off) return true;
  const auto log = log_channel("app");
  const char* const without = use == GmfssUse::Only ? "RIFE à la place" : "RIFE seul";
  if (use == GmfssUse::Middle && !c.rife_motion) {
    log->warn("GMFSS au milieu des paires fortes : RIFE mouvement absent, {}", without);
    return true;
  }
  if (!c.backend->capabilities().gmfss) {
    log->warn("GMFSS union : le moteur {} ne le fait pas tourner (TensorRT seulement), {}", c.backend_name,
              without);
    return true;
  }
  // Un ancien export peut rester dans un dossier personnel devant les modèles neufs du paquet.
  std::string dropped;
  const auto usable = find_usable_gmfss(c.model_places, settings.gmfss_half_flow, dropped);
  if (!usable) {
    log->warn("GMFSS union refusé ({}) : {}", usable.error().detail, without);
    return true;
  }
  if (settings.gmfss_half_flow && usable->half_pair.empty())
    log->warn("GMFSS union : {} introuvable, la paire au flot entier", kGmfssHalfPairFile);
  if (!dropped.empty())
    log->warn("GMFSS union : {} ; {} à sa place", dropped, core::to_utf8(usable->pair.filename()));
  const GmfssModels& chosen = *usable;
  const WorkSize size = use == GmfssUse::Only ? c.work : c.rife_size;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kGmfssAlign);
  const bool cuda_direct = settings.experimental.rife_cuda_direct;
  const std::string key =
      inner_key(cuda_direct ? "gmfss-cuda" : "gmfss", library, chosen.pair, g.padded_width, g.padded_height);
  if (inner.refused(ChainStage::Motion, key) != nullptr) {
    log->info("GMFSS union refusé plus tôt dans la séance : {}", without);
    return true;
  }
  const auto refused = [&](const Refusal& refusal) -> std::expected<bool, StageFailure> {
    if (!gmfss_may_retry(refusal))
      return std::unexpected(StageFailure{.refusal = refusal, .stage = ChainStage::Motion});
    log->warn("GMFSS union refusé ({}) : {}", refusal.detail, without);
    inner.failed(ChainStage::Motion, key, refusal);
    return true;
  };
  auto fixed = static_gmfss(chosen, g.padded_width, g.padded_height, paths::derived_models(p.paths));
  if (!fixed) return refused(fixed.error());
  const std::size_t loaded_before = p.loaded_engines.size();
  const auto attempt = [&](bool native) -> GmfssLoad {
    if (!native) return build_gmfss_networks(p, init, *c.backend, *fixed, g, false);
    GmfssModels cut = *fixed;
    if (auto manifests = select_gmfss_manifests(cut, g.padded_height / 2, g.padded_width / 2); !manifests)
      return std::unexpected(std::move(manifests.error()));
    return build_gmfss_networks(p, init, *c.backend, cut, g, cuda_direct);
  };
  auto loaded =
      gmfss_with_whole_fallback(cuda_direct || p.options.gmfss_native, attempt, [&](const Refusal& failure) {
        // La paire native éventuellement chargée est morte avant le repli : pas de badge actif pour elle.
        p.loaded_engines.resize(loaded_before);
        log->warn("GMFSS union natif indisponible ({}) : mêmes graphes GMFSS sous TensorRT", failure.detail);
      });
  if (!loaded || !*loaded) p.loaded_engines.resize(loaded_before);
  if (!loaded) return refused(loaded.error());
  if (!*loaded) return false;
  c.gmfss_pair = std::move((**loaded).pair);
  c.gmfss_fusion = std::move((**loaded).fusion);
  configure_gmfss(c, settings, p.options, chosen, size, use);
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
  if (use == GmfssUse::Middle) return load_gmfss(p, init, c, settings, inner, library);
  return true;
}

}  // namespace kirari::app::play
