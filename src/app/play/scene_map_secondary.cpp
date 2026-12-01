// Adaptateur du détecteur expérimental : activé uniquement par --debug --scene-parallax.
#include <algorithm>
#include <cmath>
#include <memory>

#include "app/play/scene_map.h"
#include "kernels/ref/scene_secondary.h"

namespace kirari::app::play {
namespace {

class ParallaxDetector final : public SceneMap::SecondaryDetector {
 public:
  void reset() override {
    history_.clear();
    candidate_.reset();
  }
  std::optional<kernels::SceneCameraRequest> request(const kernels::SceneFlowTiles& tiles,
                                                     const kernels::ref::SceneCamera& primary,
                                                     const kernels::SceneMotion& motion) override {
    candidate_ = kernels::ref::scene_secondary_request(tiles, primary, motion, history_);
    if (!candidate_) return std::nullopt;
    return candidate_->request;
  }
  std::optional<kernels::SceneDecorPlane> verify(const kernels::SceneFlowTiles& tiles,
                                                 const kernels::SceneCameraRequest&,
                                                 const kernels::SceneCameraRefined& refined) override {
    if (!candidate_) return std::nullopt;
    const auto plane = kernels::ref::scene_secondary_verify(tiles, *candidate_, refined, history_);
    candidate_.reset();
    return plane;
  }

 private:
  kernels::ref::SceneSecondaryHistory history_;
  std::optional<kernels::ref::SceneSecondaryCandidate> candidate_;
};

}  // namespace

std::unique_ptr<SceneMap::SecondaryDetector> SceneMap::parallax_detector() {
  return std::make_unique<ParallaxDetector>();
}

void SceneMap::clear_secondary() {
  secondary_pending_.reset();
  secondary_last_.reset();
  if (secondary_) secondary_->reset();
}

void SceneMap::request_secondary(gpu::KernelOps& ops, const Pending& pair,
                                 const kernels::SceneMotion& motion) {
  if (!secondary_ || !secondary_on_) return;
  if (pair.across_cut || pair.shot != shot_ || pair.epoch != last_epoch_ || motion.cut_likely ||
      motion.fade || !motion.camera_refined) {
    clear_secondary();
    return;
  }
  poll_secondary(ops);
  if (secondary_pending_ ||
      (secondary_last_ &&
       (secondary_last_->right != pair.left || secondary_last_->shot != pair.shot ||
        secondary_last_->epoch != pair.epoch || secondary_last_->tiles.flow_width != pair.tiles->flow_width ||
        secondary_last_->tiles.flow_height != pair.tiles->flow_height ||
        secondary_last_->tiles.divisor != pair.tiles->divisor ||
        secondary_last_->tiles.cols != pair.tiles->cols || secondary_last_->tiles.rows != pair.tiles->rows)))
    clear_secondary();
  const auto request = secondary_->request(*pair.tiles, pair.camera, motion);
  if (!request) return;
  const auto ticket = ops.scene_camera_start(pair.ticket, *request);
  if (!ticket || *ticket == 0) {
    if (!ticket && ticket.error().code != RefusalCode::SequenceOrder) secondary_on_ = false;
    clear_secondary();  // indisponible : la caméra globale reste utilisable
    return;
  }
  secondary_pending_ = SecondaryWork{.refine = *ticket,
                                     .shot = pair.shot,
                                     .left = pair.left,
                                     .right = pair.right,
                                     .epoch = pair.epoch,
                                     .tiles = *pair.tiles,
                                     .request = *request};
  secondary_last_ = secondary_pending_;
  ++secondary_started_;
}

void SceneMap::poll_secondary(gpu::KernelOps& ops) {
  if (!secondary_pending_) return;
  const auto taken = ops.scene_camera_take(secondary_pending_->refine);
  if (taken && !*taken) return;  // une seule interrogation, jamais d'attente
  if (!taken) {
    if (taken.error().code != RefusalCode::SequenceOrder) secondary_on_ = false;
    clear_secondary();
    return;
  }
  SecondaryWork work = std::move(*secondary_pending_);
  secondary_pending_.reset();
  if (restart_ || work.shot != shot_ || work.epoch != last_epoch_) return;
  if ((**taken).tiles.size() != work.tiles.tiles.size()) {
    clear_secondary();
    return;
  }
  ++secondary_checked_;
  const auto plane = secondary_->verify(work.tiles, work.request, **taken);
  if (!plane) return;  // le détecteur peut encore accumuler ses témoins temporels
  const bool valid = plane->decor.size() == work.tiles.tiles.size() && std::isfinite(plane->residual) &&
                     plane->residual >= 0.0F &&
                     std::ranges::all_of(plane->camera, [](double v) { return std::isfinite(v); }) &&
                     std::ranges::all_of(plane->decor, [](std::uint8_t v) { return v <= 1; });
  if (!valid) {
    clear_secondary();
    return;
  }
  if (latest_ && !latest_decided_ && latest_->left == work.left && latest_->right == work.right &&
      latest_->epoch == work.epoch && !latest_->motion.cut_likely && !latest_->motion.fade) {
    latest_->motion.secondary_decor = *plane;
    ++secondary_attached_;
  } else {
    ++secondary_late_;
  }
}

}  // namespace kirari::app::play
