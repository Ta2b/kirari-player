// The per-pair scale (PlaySettings::pair_scale): the second motion RIFE, at half size, which the gpu stage
// takes for pairs with strong motion (upscale_half.cpp).
#include <string>
#include <utility>

#include "app/play/engines/motion_model.h"
#include "app/play/live/chain_setup.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"

namespace kirari::app::play {

// Optional: a refusal (split, build, memory) leaves playback at full size, the reason in the log. The fused
// one in motion, like the main RIFE (CUDA only: elsewhere rife_motion stays empty).
std::expected<bool, StageFailure> load_half_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                 const PlaySettings& settings, InnerFallbacks& inner,
                                                 const std::string& library,
                                                 const std::filesystem::path& models_dir) {
  if (!settings.pair_scale || !c.rife_motion || !c.rife_model) return true;
  const auto log = log_channel("app");
  // Under 720 rows, half size would estimate the motion under 360p (kHalfMotionMinHeight).
  if (c.rife_size.height < kHalfMotionMinHeight) {
    log->info("per-pair scale set aside: motion at {}p, the half size would go below 360p",
              c.rife_size.height);
    return true;
  }
  const WorkSize half{.width = pair_scale_side(c.rife_size.width),
                      .height = pair_scale_side(c.rife_size.height)};
  const kernels::RifeGeometry g = kernels::rife_geometry(half.width, half.height);
  // Refused earlier in the session at this size, the build (up to a minute) is not redone at each reopening.
  const std::string key =
      inner_key("rife-half-cuda", library, *c.rife_model, g.padded_width, g.padded_height);
  if (inner.refused(ChainStage::Motion, key) != nullptr) return true;
  auto fused =
      prepare_rife_fused(p, init, *c.backend, *c.rife_model, models_dir, g, onnx::RifeFusedOutput::Motion);
  if (!fused) {
    if (!engine_may_retry(fused.error()))
      return std::unexpected(StageFailure{.refusal = std::move(fused.error()), .stage = ChainStage::Motion});
    log->warn("per-pair scale ignored: {}", fused.error().detail);
    inner.failed(ChainStage::Motion, key, fused.error());
    return true;
  }
  if (!*fused) return false;
  c.rife_motion_half = std::move(**fused);
  c.rife_half_size = half;
  c.native_networks.push_back({.role = NativeRole::RifeHalf,
                               .model = *c.rife_model,
                               .size = half,
                               .geometry = g,
                               .motion = true,
                               .output = onnx::RifeFusedOutput::Motion});
  log->info("per-pair scale: strong motion estimated at {}x{} (instead of {}x{})", half.width, half.height,
            c.rife_size.width, c.rife_size.height);
  return true;
}

}  // namespace kirari::app::play
