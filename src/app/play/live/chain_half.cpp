// L'échelle par paire (PlaySettings::pair_scale) : le second RIFE mouvement, à demi-taille, que l'étage gpu
// prend pour les paires à mouvement fort (upscale_half.cpp).
#include <string>
#include <utility>

#include "app/play/engines/motion_model.h"
#include "app/play/live/chain_setup.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"

namespace kirari::app::play {

// Facultatif, comme le RIFE des paires calmes : un refus (découpe, construction, mémoire) laisse la lecture à
// pleine taille, la raison au journal. Le fusionné en mouvement, comme le RIFE principal (CUDA seulement :
// ailleurs rife_motion reste vide).
std::expected<bool, StageFailure> load_half_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                 const PlaySettings& settings, InnerFallbacks& inner,
                                                 const std::string& library,
                                                 const std::filesystem::path& models_dir) {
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
  const std::string key =
      inner_key("rife-half-cuda", library, *c.rife_model, g.padded_width, g.padded_height);
  if (inner.refused(ChainStage::Motion, key) != nullptr) return true;
  auto fused =
      prepare_rife_fused(p, init, *c.backend, *c.rife_model, models_dir, g, onnx::RifeFusedOutput::Motion);
  if (!fused) {
    if (!engine_may_retry(fused.error()))
      return std::unexpected(StageFailure{.refusal = std::move(fused.error()), .stage = ChainStage::Motion});
    log->warn("échelle par paire ignorée : {}", fused.error().detail);
    inner.failed(ChainStage::Motion, key, fused.error());
    return true;
  }
  if (!*fused) return false;
  c.rife_motion_half = std::move(**fused);
  c.rife_half_size = half;
  log->info("échelle par paire : mouvement fort estimé en {}x{} (au lieu de {}x{})", half.width, half.height,
            c.rife_size.width, c.rife_size.height);
  return true;
}

}  // namespace kirari::app::play
