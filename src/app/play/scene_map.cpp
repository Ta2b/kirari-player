// La carte de la scène dans l'étage gpu (scene_map.h).
#include "app/play/scene_map.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

#include "app/play/scene_map_wait.h"
#include "core/log.h"
#include "kernels/ref/scene_camera.h"

namespace kirari::app::play {
namespace {

double since_us(std::chrono::steady_clock::time_point from) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
}

// L'affinage parti de la caméra du plan est gardé si sa vérification sur l'image (SceneCamera::check, pixels
// du flux) reste sous kEarlyFloor, ou sous kEarlyFactor fois celle de la dernière caméra affinée du plan sans
// passer kEarlyCeiling, et s'il reste à kEarlyGap pixels du flux de la caméra de NVOF de sa paire, aux coins
// (garde contre une vérification faite sur trop peu de texture). Rejeu de dix extraits (carte_rejeu, 1 479
// départs) : 1 346 gardés, dont 3 vérifiés à plus de 0,05 pixel au-delà de l'affinage parti de NVOF. L'écart
// seul à la caméra de NVOF (2 pixels) en gardait 1 416, dont 46 ainsi faux (un départ qui glisse vers une
// autre solution, souvent une image sur trois sur un dessin animé en trois), et écartait des départs justes
// là où NVOF biaise la caméra de 2 à 9 pixels (panoramique3).
constexpr double kEarlyFloor = 0.05;
constexpr double kEarlyFactor = 2.0;
constexpr double kEarlyCeiling = 0.15;
constexpr double kEarlyGap = 16.0;

// La vérification que l'affinage parti de la caméra du plan ne doit pas dépasser ; check : celle de la
// dernière caméra affinée du plan (négative : aucune).
double early_limit(double check) {
  return check < 0.0 ? kEarlyFloor : std::clamp(kEarlyFactor * check, kEarlyFloor, kEarlyCeiling);
}

// L'affinage parti de la caméra du plan, posé sur tried, est-il gardé ? nvof : la caméra de NVOF de la paire.
bool early_kept(const kernels::ref::SceneCamera& tried, const kernels::ref::SceneCamera& nvof, double limit,
                int flow_width, int flow_height) {
  return tried.refined && tried.check >= 0.0 && tried.check <= limit &&
         kernels::ref::scene_camera_gap(tried.model, nvof.model, flow_width, flow_height) <= kEarlyGap;
}

}  // namespace

void SceneMap::stop(const Refusal& refusal, const char* where) {
  on_ = false;
  clear_secondary();
  pending_.clear();
  late_.clear();
  guess_.reset();
  latest_.reset();
  last_refined_.reset();
  log_channel("gpu")->info("carte de la scène éteinte pour la lecture ({} : {})", where, refusal.detail);
}

void SceneMap::reset_input_history() {
  clear_secondary();
  pending_.clear();
  late_.clear();
  latest_.reset();
  latest_decided_ = false;
  last_refined_.reset();
  guess_.reset();
  history_.clear();
  last_left_.reset();
  last_right_.reset();
  last_shape_.reset();
  restart_ = true;
}

void SceneMap::invalidate_input() {
  if (!on_) return;
  reset_input_history();
  ++input_changes_;
}

void SceneMap::start(gpu::KernelOps& ops, const gpu::Tensor& a, const gpu::Tensor& b, SourceId left,
                     SourceId right, std::uint32_t epoch) {
  if (!on_) return;
  if (last_epoch_ != epoch) {
    reset_input_history();
    last_epoch_ = epoch;
  }
  poll(ops);
  if (!on_) return;
  const bool follows = last_right_ && *last_right_ == left && last_epoch_ == epoch;
  const bool shaped = std::ranges::all_of(a.shape.dims, [](std::int64_t d) { return d > 0; });
  const bool resized = shaped && last_shape_ && *last_shape_ != a.shape;
  const bool restart = restart_ || !follows || resized;
  if (restart) clear_secondary();
  const auto asked = std::chrono::steady_clock::now();
  auto ticket = ops.scene_flow_start(a, b, restart);
  start_us_ += since_us(asked);
  if (!ticket) {
    stop(ticket.error(), "scene_flow_start");
    return;
  }
  if (*ticket == 0) {  // NVOF occupé : paire sautée, la suivante ne la suit pas (last_right_ inchangé)
    ++busy_;
    clear_secondary();
    return;
  }
  // Le backend garde kSceneFlowReadbacks paires : la nouvelle a pris la place de la plus ancienne.
  if (pending_.size() >= gpu::kSceneFlowReadbacks) {
    pending_.erase(pending_.begin());
    clear_secondary();
    ++lost_;
  }
  if (restart) {
    ++shot_;
    last_refined_.reset();
  }
  pending_.push_back(
      {.ticket = *ticket, .left = left, .right = right, .epoch = epoch, .restart = restart, .shot = shot_});
  request_early(ops, pending_.back());
  last_left_ = left;
  last_right_ = right;
  last_epoch_ = epoch;
  if (shaped) last_shape_ = a.shape;
  restart_ = false;
  ++started_;
}

void SceneMap::stop_refine(const Refusal& refusal, const char* where) {
  refine_ = false;
  log_channel("gpu")->info(
      "affinage de la caméra de la carte éteint pour la lecture ({} : {}) : la caméra de "
      "NVOF reste",
      where, refusal.detail);
}

bool SceneMap::take_tiles(gpu::KernelOps& ops) {
  Pending& pair = pending_.front();
  auto taken = ops.scene_flow_take(pair.ticket);
  if (!taken) {
    if (taken.error().code != RefusalCode::SequenceOrder) {
      stop(taken.error(), "scene_flow_take");
      return false;
    }
    clear_secondary();
    pending_.erase(pending_.begin());  // périmée : perdue
    ++lost_;
    return false;
  }
  if (!*taken) return false;  // pas encore finie
  pair.tiles = std::move(**taken);
  ++read_;
  const auto asked = std::chrono::steady_clock::now();
  pair.camera = kernels::ref::scene_camera_of(*pair.tiles);
  map_us_ += since_us(asked);
  // La caméra du plan pour la paire suivante, en attendant l'affinage de celle-ci ; la vérification de la
  // dernière caméra affinée du plan reste.
  if (pair.camera.fit) {
    const double check = guess_ && guess_->shot == pair.shot ? guess_->check : -1.0;
    guess_ = Guess{.shot = pair.shot, .camera = pair.camera, .check = check};
  }
  return true;
}

void SceneMap::request_early(gpu::KernelOps& ops, Pending& pair) {
  if (!refine_ || pair.restart || !guess_ || guess_->shot != pair.shot) return;
  const double limit = early_limit(guess_->check);
  const std::optional<kernels::SceneCameraRequest> request =
      kernels::ref::scene_camera_request(guess_->camera);
  if (!request) return;
  auto ticket = ops.scene_camera_start(pair.ticket, *request);
  if (!ticket) {
    // Seul le départ anticipé peut encore porter la grille d'avant. Les tuiles relues feront une
    // nouvelle demande exacte ; tout autre refus, et ShapeInvalid sur cette demande exacte, reste fatal.
    if (ticket.error().code == RefusalCode::ShapeInvalid) {
      guess_.reset();
      clear_secondary();
      return;
    }
    stop_refine(ticket.error(), "scene_camera_start");
    return;
  }
  if (*ticket == 0) return;  // relectures toutes en vol : il partira des tuiles relues
  pair.refine = *ticket;
  pair.early_limit = limit;
  ++refine_early_;
}

void SceneMap::request_refine(gpu::KernelOps& ops, Pending& pair) {
  if (!refine_) return;
  const std::optional<kernels::SceneCameraRequest> request = kernels::ref::scene_camera_request(pair.camera);
  if (!request) return;
  auto ticket = ops.scene_camera_start(pair.ticket, *request);
  if (!ticket) {
    stop_refine(ticket.error(), "scene_camera_start");
    return;
  }
  if (*ticket == 0) {
    ++refine_missed_;
    return;
  }
  pair.refine = *ticket;
}

bool SceneMap::collect_refine(gpu::KernelOps& ops, Pending& pair) {
  auto taken = ops.scene_camera_take(pair.refine);
  if (!taken) {
    if (taken.error().code == RefusalCode::SequenceOrder) {
      ++refine_missed_;
    } else {
      stop_refine(taken.error(), "scene_camera_take");
    }
    pair.refine = 0;
    return true;
  }
  if (!*taken) return false;
  pair.refine = 0;
  const Late where = late_of(pair);
  if (!apply_refined(pair.camera, **taken, std::exchange(pair.early_limit, 0.0), where)) {
    request_refine(ops, pair);  // depuis la caméra de NVOF, comme sans caméra du plan
    return pair.refine == 0;
  }
  if (pair.camera.refined)
    guess_ = Guess{.shot = pair.shot, .camera = pair.camera, .check = pair.camera.check};
  return true;
}

bool SceneMap::apply_refined(kernels::ref::SceneCamera& camera, const kernels::SceneCameraRefined& refined,
                             double limit, const Late& where) {
  if (limit > 0.0) {
    kernels::ref::SceneCamera tried = camera;
    kernels::ref::scene_camera_apply(tried, refined);
    if (!early_kept(tried, camera, limit, where.flow_width, where.flow_height)) {
      ++refine_off_;
      return false;
    }
    camera = std::move(tried);
  } else {
    kernels::ref::scene_camera_apply(camera, refined);
  }
  if (!camera.refined) return true;
  // La vérification du plan suit, pour l'affinage de la paire suivante (guess_ porte déjà une caméra de NVOF
  // plus récente quand cet affinage arrive en retard).
  if (guess_ && guess_->shot == where.shot && camera.check >= 0.0) guess_->check = camera.check;
  ++refined_;
  const kernels::ref::SceneCameraWork work =
      kernels::ref::scene_camera_work(camera, where.flow_width, where.flow_height, where.divisor);
  // L'affinage d'un plan coupé peut finir après sa décision ou même après le démarrage du plan suivant.
  // Le compter ne doit jamais ressusciter sa caméra pour les calques du nouveau plan.
  if (!restart_ && where.shot == shot_) {
    last_refined_ = Refined{.left = where.left,
                            .right = where.right,
                            .camera = work.camera,
                            .residual = work.residual,
                            .residual_tiles = work.residual_tiles};
  }
  return true;
}

void SceneMap::poll_late(gpu::KernelOps& ops) {
  while (on_ && refine_ && !late_.empty()) {
    Late& late = late_.front();
    auto taken = ops.scene_camera_take(late.refine);
    if (!taken) {
      if (taken.error().code != RefusalCode::SequenceOrder) stop_refine(taken.error(), "scene_camera_take");
      late_.erase(late_.begin());
      continue;
    }
    if (!*taken) return;  // les suivants sont derrière lui sur la file de NVOF
    if (apply_refined(late.camera, **taken, late.early_limit, late)) ++refine_after_;
    late_.erase(late_.begin());
  }
}

SceneMap::Late SceneMap::late_of(const Pending& pair) {
  return Late{.early_limit = pair.early_limit,
              .shot = pair.shot,
              .left = pair.left,
              .right = pair.right,
              .camera = pair.camera,
              .flow_width = pair.tiles ? pair.tiles->flow_width : 0,
              .flow_height = pair.tiles ? pair.tiles->flow_height : 0,
              .divisor = pair.tiles ? pair.tiles->divisor : 1};
}

void SceneMap::keep_late(Pending& pair) {
  ++refine_late_;
  // Le backend garde un affinage par paire en vol : au-delà, le plus ancien est périmé.
  if (late_.size() >= gpu::kSceneFlowReadbacks) late_.erase(late_.begin());
  late_.push_back(late_of(pair));
  late_.back().refine = std::exchange(pair.refine, 0);
}

void SceneMap::finish(gpu::KernelOps& ops, Pending& pair) {
  if (!pair.tiles) {  // jamais : poll et settle ne finissent qu'une paire relue
    pending_.erase(pending_.begin());
    return;
  }
  if (pair.restart) history_.clear();  // les classes d'un autre plan ne disent rien ici
  const auto asked = std::chrono::steady_clock::now();
  std::vector<std::uint8_t> effect_brightening;
  kernels::SceneMotion motion =
      kernels::ref::scene_motion_of(*pair.tiles, history_, pair.camera, &effect_brightening);
  map_us_ += since_us(asked);
  if (pair.across_cut && !motion.cut_likely) kernels::ref::mark_cut(motion);
  if (motion.cut_likely) {
    effect_brightening.clear();
    ++cuts_;
    restart_ = true;  // NVOF ne trouve rien à suivre : la paire suivante repart sans indices
    last_refined_.reset();
    guess_.reset();
  }
  if (motion.fade) ++fades_;
  if (motion.camera_fit) ++camera_fits_;
  std::vector<std::uint8_t> photo_edge_a;
  if (roundtrip_ && motion.camera_refined && !motion.cut_likely && !motion.fade &&
      pair.camera.checks.size() == motion.tiles.size()) {
    constexpr float kArea = kernels::kSceneTileFlowPixels * kernels::kSceneTileFlowPixels;
    // Banc du retour : des bords nets restent après l'affine sur la même paire. La carte en production
    // utilise d'autres seuils (scene_pixel_moving et kMovingShare) et garde ses décisions.
    constexpr float kSharpShare = 0.025F;
    photo_edge_a.reserve(pair.camera.checks.size());
    for (const auto& check : pair.camera.checks) {
      photo_edge_a.push_back(check.pixels >= kernels::scene::kCheckCover * kArea &&
                             check.sharp >= kSharpShare);
    }
  }
  request_secondary(ops, pair, motion);
  latest_decided_ = false;
  latest_ = Latest{.left = pair.left,
                   .right = pair.right,
                   .ticket = pair.ticket,
                   .epoch = pair.epoch,
                   .flow_width = pair.tiles->flow_width,
                   .flow_height = pair.tiles->flow_height,
                   .divisor = pair.tiles->divisor,
                   .motion = std::move(motion),
                   .photo_edge_a = std::move(photo_edge_a),
                   .effect_brightening = std::move(effect_brightening)};
  pending_.erase(pending_.begin());
  poll_secondary(ops);
}

void SceneMap::poll(gpu::KernelOps& ops, const PairKey* stop_after) {
  poll_secondary(ops);
  poll_late(ops);  // d'abord les plus anciens : last_refined() garde le plus récent
  if (stop_after && latest_ && stop_after->matches(*latest_)) return;
  while (on_ && !pending_.empty()) {
    Pending& pair = pending_.front();
    if (!pair.tiles) {
      const std::size_t before = pending_.size();
      if (!take_tiles(ops)) {
        if (on_ && pending_.size() < before) continue;  // perdue : la suivante
        return;                                         // pas encore finie : les suivantes non plus
      }
      if (pair.refine == 0) request_refine(ops, pair);
    }
    if (pair.refine != 0 && !collect_refine(ops, pair)) return;  // caméra encore en affinage
    const bool reached = stop_after && stop_after->matches(pair);
    finish(ops, pair);
    if (reached) return;
  }
}

void SceneMap::settle(gpu::KernelOps& ops, SourceId left, SourceId right, std::uint32_t epoch,
                      const PairKey* stop_after) {
  const auto wanted = [&](const Pending& p) {
    return p.left == left && p.right == right && p.epoch == epoch;
  };
  if (!std::ranges::any_of(pending_, wanted)) return;
  while (on_ && !pending_.empty() && pending_.front().tiles) {
    const bool reached = wanted(pending_.front());
    if (pending_.front().refine != 0) keep_late(pending_.front());
    finish(ops, pending_.front());
    if (reached) return;
    poll(ops, stop_after);  // les suivantes, peut-être déjà relues
    if (stop_after && latest_ && stop_after->matches(*latest_)) return;
  }
}

std::optional<kernels::SceneMotion> SceneMap::for_pair(gpu::KernelOps& ops, SourceId left, SourceId right,
                                                       std::uint32_t epoch, ScenePairRead* read,
                                                       std::int64_t wait_us) {
  if (read != nullptr) *read = {};
  if (!on_) return std::nullopt;
  const PairKey key{left, right, epoch};
  const auto pending_exact = [&] {
    return std::ranges::find_if(pending_, [&](const Pending& p) { return key.matches(p); });
  };
  const auto attached_exact = [&] { return latest_ && key.matches(*latest_); };
  if (wait_us > 0) {
    using Clock = std::chrono::steady_clock;
    using Microseconds = std::chrono::microseconds;
    const auto started = Clock::now();
    const auto deadline = started + Microseconds(std::min<std::int64_t>(wait_us, kSceneWaitMaxUs));
    poll(ops, &key);
    if (on_ && !attached_exact() && pending_exact() != pending_.end()) {
      const auto waiting = Clock::now();
      while (on_ && !attached_exact() && pending_exact() != pending_.end() && Clock::now() < deadline) {
        if (read != nullptr) ++read->wait_polls;
        poll(ops, &key);
        if (!on_ || attached_exact() || pending_exact() == pending_.end()) break;
        const auto at = Clock::now();
        if (at < deadline) std::this_thread::sleep_until(std::min(at + Microseconds(100), deadline));
      }
      if (read != nullptr) {
        read->waited_us = std::chrono::duration_cast<Microseconds>(Clock::now() - waiting).count();
        read->wait_expired =
            on_ && !attached_exact() && pending_exact() != pending_.end() && Clock::now() >= deadline;
      }
    }
    // Si le flot est prêt mais l'affinage encore en vol, le repli historique fixe la caméra NVOF.
    settle(ops, left, right, epoch, &key);
    if (read != nullptr)
      read->admission_us = std::chrono::duration_cast<Microseconds>(Clock::now() - started).count();
  } else {
    poll(ops);
    settle(ops, left, right, epoch);
  }
  if (!attached_exact()) {
    const auto pending = pending_exact();
    if (pending != pending_.end()) ++missed_;
    if (read != nullptr) {
      read->state = pending != pending_.end() ? ScenePairRead::State::Pending : ScenePairRead::State::Missing;
      read->ticket = pending != pending_.end() ? pending->ticket : 0;
    }
    return std::nullopt;
  }
  ++attached_;
  Latest& latest = *latest_;
  if (read != nullptr) {
    read->state = ScenePairRead::State::Attached;
    read->ticket = latest.ticket;
  }
  if (roundtrip_ && !latest.motion.cut_likely && !latest.motion.fade && !latest.motion.roundtrip) {
    auto measured = ops.scene_roundtrip_take(latest.ticket);
    if (measured && *measured &&
        (**measured).matches(latest.ticket, latest.flow_width, latest.flow_height, latest.divisor)) {
      latest.motion.roundtrip = std::move(**measured);
      latest.motion.roundtrip_photo_edge_a = std::move(latest.photo_edge_a);
      ++roundtrip_kept_;
    }
  }
  latest_decided_ = true;
  return latest_->motion;
}

std::optional<SceneMap::Refined> SceneMap::previous_refined(SourceId left, std::uint32_t epoch) const {
  if (!on_ || restart_ || last_epoch_ != epoch || !last_refined_ || last_refined_->right != left)
    return std::nullopt;
  return last_refined_;
}

void SceneMap::cut(SourceId left, SourceId right, std::uint32_t epoch) {
  clear_secondary();
  restart_ = true;
  last_refined_.reset();
  guess_.reset();
  if (latest_ && latest_->left == left && latest_->right == right && latest_->epoch == epoch &&
      !latest_->motion.cut_likely) {
    kernels::ref::mark_cut(latest_->motion);
    latest_->effect_brightening.clear();
    ++cuts_;
  }
  for (Pending& pair : pending_) {
    if (pair.left == left && pair.right == right && pair.epoch == epoch) pair.across_cut = true;
  }
}

void SceneMap::log_summary() const {
  if (input_changes_ != 0)
    log_channel("gpu")->info("carte de la scène : {} recettes anticipées invalidées", input_changes_);
  if (started_ == 0) return;
  log_channel("gpu")->info(
      "carte de la scène : {} paires lancées, {} relues, {} posées sur leur paire ; {} sautées (NVOF "
      "occupé), "
      "{} relues trop tard, {} perdues ; caméra ajustée sur {}, affinée sur {} ({} affinages trop tard, dont "
      "{} relus ensuite, {} pas lancés ; {} lancés derrière le flux depuis la caméra du plan, {} écartés), "
      "{} "
      "coupes probables, {} fondus ; hôte : {:.0f} µs pour lancer une paire, {:.0f} µs pour tirer une carte, "
      "en moyenne",
      started_, read_, attached_, busy_, missed_, lost_, camera_fits_, refined_, refine_late_, refine_after_,
      refine_missed_, refine_early_, refine_off_, cuts_, fades_,
      start_us_ / static_cast<double>(started_ + busy_),
      read_ > 0 ? map_us_ / static_cast<double>(read_) : 0.0);
  if (secondary_)
    log_channel("gpu")->info(
        "plans rigides locaux (essai) : {} affinages lancés, {} relus et vérifiés ; {} cartes enrichies, "
        "{} preuves relues après la décision de leur paire",
        secondary_started_, secondary_checked_, secondary_attached_, secondary_late_);
  if (roundtrip_)
    log_channel("gpu")->info("carte de la scène : {} retours NVOF posés sur leur paire", roundtrip_kept_);
}

}  // namespace kirari::app::play
