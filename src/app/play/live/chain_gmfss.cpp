// GMFSS Fortuna Union dans la chaîne (upscale_gmfss.cpp) : ses deux graphes trouvés à côté de RIFE, fixés aux
// plans remplis de la lecture, construits puis chargés à la taille de travail. Sur un moteur qui a ses
// noyaux (BackendCaps::gmfss) : TensorRT, natif ou entier, et Vulkan, entier. Un refus laisse RIFE seul, la
// raison au journal, retenu pour la séance (C08-12).
#include <algorithm>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "app/play/engines/gmfss_fallback.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/motion_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/paths.h"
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
// motion_720p : GMFlow estime le mouvement comme si le travail était en 720p (360p en 1080p de travail,
// jamais sous 360p), en multiples de 32 ; 0 × 0 jusqu'à 720p de travail, où le mouvement est déjà en 360p.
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
  if (auto pair =
          prepare::derive_gmfss_pair(models.pair, models.pair, height, width, motion.height, motion.width))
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

void configure_gmfss(ChainEngines& c, WorkSize size) {
  const auto log = log_channel("app");
  c.gmfss_use = GmfssUse::Only;
  log->info("GMFSS union : à chaque instant en {}x{}", size.width, size.height);
}

}  // namespace

int gmfss_auto_cap(const ChainEngines& c, int cap, double source_fps) {
  // GMFSS à chaque instant : ×2 (mesuré sur une RTX 4070 Ti).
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
  const char* const without = "RIFE à la place";
  const gpu::BackendCaps caps = c.backend->capabilities();
  if (!caps.gmfss) {
    log->warn("GMFSS union : le moteur {} ne le fait pas tourner, {}", c.backend_name, without);
    return true;
  }
  // Les noyaux natifs (manifestes « .gmfssfused », « .gmfsspair ») n'existent que sous TensorRT : Vulkan
  // construit les deux graphes entiers.
  const bool tensorrt = caps.name == "tensorrt";
  // Un ancien export peut rester dans un dossier personnel devant les modèles neufs du paquet.
  std::string dropped;
  const auto usable = find_usable_gmfss(c.model_places, dropped);
  if (!usable) {
    log->warn("GMFSS union refusé ({}) : {}", usable.error().detail, without);
    return true;
  }
  if (!dropped.empty())
    log->warn("GMFSS union : {} ; {} à sa place", dropped, core::to_utf8(usable->pair.filename()));
  const GmfssModels& chosen = *usable;
  const WorkSize size = c.work;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kGmfssAlign);
  const bool cuda_direct = tensorrt && settings.experimental.rife_cuda_direct;
  std::string key =
      inner_key(cuda_direct ? "gmfss-cuda" : "gmfss", library, chosen.pair, g.padded_width, g.padded_height);
  // Le mouvement réduit n'existe qu'en CUDA natif direct : TensorRT garde le GMFlow du graphe, à sa taille.
  MotionSize motion = gmfss_motion_size(settings, size, g.padded_height / 2, g.padded_width / 2);
  if (motion.height > 0 && !cuda_direct) {
    log->info(
        "GMFSS union : mouvement en 720p seulement en CUDA natif direct, mouvement à la moitié du travail");
    motion = {};
  }
  if (motion.height > 0) {
    key += std::format("|mouvement {}x{}", motion.width, motion.height);
    log->info("GMFSS union : mouvement estimé en {}x{} (fusion en {}x{})", motion.width, motion.height,
              g.padded_width / 2, g.padded_height / 2);
  }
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
    if (auto manifests = select_gmfss_manifests(cut, g.padded_height / 2, g.padded_width / 2, motion);
        !manifests)
      return std::unexpected(std::move(manifests.error()));
    return build_gmfss_networks(p, init, *c.backend, cut, g, cuda_direct);
  };
  // « Toujours utiliser CUDA natif » : ni essai ni repli sur les graphes entiers de TensorRT ; un refus
  // laisse RIFE à la place, sa raison au journal.
  auto loaded =
      cuda_direct ? attempt(true)
                  : gmfss_with_whole_fallback(
                        tensorrt && p.options.gmfss_native, attempt, [&](const Refusal& failure) {
                          // La paire native éventuellement chargée est morte avant le repli : pas de badge
                          // actif pour elle.
                          p.loaded_engines.resize(loaded_before);
                          log->warn("GMFSS union natif indisponible ({}) : mêmes graphes GMFSS sous TensorRT",
                                    failure.detail);
                        });
  if (!loaded || !*loaded) p.loaded_engines.resize(loaded_before);
  if (!loaded) return refused(loaded.error());
  if (!*loaded) return false;
  c.gmfss_pair = std::move((**loaded).pair);
  c.gmfss_fusion = std::move((**loaded).fusion);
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
