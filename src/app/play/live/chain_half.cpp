// L'échelle par paire (PlaySettings::pair_scale) : le second RIFE mouvement, à demi-taille, que l'étage gpu
// prend pour les paires à mouvement fort (upscale_half.cpp).
#include <string>
#include <utility>

#include "app/play/engines/motion_model.h"
#include "app/play/live/chain_setup.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// Facultatif, comme le RIFE des paires calmes : un refus (découpe, construction, mémoire) laisse la lecture à
// pleine taille, la raison au journal. Le fusionné d'abord quand le RIFE principal l'est, sinon la variante
// mouvement entière.
std::expected<bool, StageFailure> load_half_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                 const PlaySettings& settings, InnerFallbacks& inner,
                                                 const std::string& library,
                                                 const std::filesystem::path& models_dir, bool cuda_direct) {
  if (!settings.pair_scale || !c.rife_motion || !c.rife_model) return true;
  const auto log = log_channel("app");
  // Sous 720 lignes, la demi-taille estimerait le mouvement sous 360p (kHalfMotionMinHeight).
  if (c.rife_size.height < kHalfMotionMinHeight) {
    log->info("échelle par paire écartée : mouvement en {}p, la demi-taille descendrait sous 360p",
              c.rife_size.height);
    return true;
  }
  const WorkSize half{.width = pair_scale_side(c.rife_size.width),
                      .height = pair_scale_side(c.rife_size.height)};
  const kernels::RifeGeometry g = kernels::rife_geometry(half.width, half.height, c.rife_align);
  // C08-12 : refusé plus tôt dans la séance à cette taille, la construction (jusqu'à une minute) ne se refait
  // pas à chaque réouverture.
  const std::string key = inner_key(cuda_direct ? "rife-half-cuda" : "rife-half", library, *c.rife_model,
                                    g.padded_width, g.padded_height);
  if (inner.refused(ChainStage::Motion, key) != nullptr) return true;
  std::optional<std::unique_ptr<gpu::Engine>> engine;
  if (c.rife_fused) {
    auto fused = prepare_rife_fused(p, init, *c.backend, *c.rife_model, models_dir, g,
                                    prepare::RifeFusedOutput::Motion);
    if (!fused && !engine_may_retry(fused.error()))
      return std::unexpected(StageFailure{.refusal = std::move(fused.error()), .stage = ChainStage::Motion});
    if (fused) {
      if (!*fused) return false;
      engine = std::move(**fused);
    } else if (cuda_direct) {
      log->warn("échelle par paire ignorée : {}", fused.error().detail);
      inner.failed(ChainStage::Motion, key, fused.error());
      return true;
    } else {
      log->warn("RIFE à demi-taille : fusionné indisponible ({}), RIFE entier", fused.error().detail);
    }
  }
  if (!engine) {
    auto derived = motion_model(*c.rife_model, models_dir);
    if (!derived) {
      if (!engine_may_retry(derived.error()))
        return std::unexpected(
            StageFailure{.refusal = std::move(derived.error()), .stage = ChainStage::Motion});
      log->warn("échelle par paire ignorée : {}", derived.error().detail);
      return true;
    }
    auto loaded = prepare_engine(p, init, *c.backend, *derived,
                                 gpu::Shape{.dims = {1, c.rife_planes, g.padded_height, g.padded_width}},
                                 EngineLabel{.name = "RIFE demi-taille",
                                             .model = core::to_utf8(derived->stem()),
                                             .width = g.padded_width,
                                             .height = g.padded_height},
                                 gpu::Lane::Interpolate);
    if (!loaded) {
      if (!engine_may_retry(loaded.error()))
        return std::unexpected(
            StageFailure{.refusal = std::move(loaded.error()), .stage = ChainStage::Motion});
      log->warn("échelle par paire ignorée : {}", loaded.error().detail);
      inner.failed(ChainStage::Motion, key, loaded.error());
      return true;
    }
    if (!*loaded) return false;
    engine = std::move(**loaded);
  }
  c.rife_motion_half = std::move(*engine);
  c.rife_half_size = half;
  log->info("échelle par paire : mouvement fort estimé en {}x{} (au lieu de {}x{})", half.width, half.height,
            c.rife_size.width, c.rife_size.height);
  return true;
}

}  // namespace kirari::app::play
