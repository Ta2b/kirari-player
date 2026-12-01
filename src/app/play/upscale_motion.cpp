// RIFE dans l'étage gpu (upscale_stage.h) : l'image de RIFE à chaque instant, ou sa variante
// mouvement, warpée à la sortie (kernels/spec/warp.h). Variante mouvement : une passe au milieu de
// la paire, dont le mouvement maximal dit si elle suffit à toute la paire ; sinon une passe à
// chaque instant. Sans « garder les poses », une paire à un seul instant hors du milieu n'a que la passe
// de cet instant. Quand la paire précédente bougeait fort, la passe au milieu est sautée : RIFE
// tourne d'emblée à chaque instant (×3 : deux passes au lieu de trois), et le mouvement maximal du
// premier instant, mis à l'échelle du milieu et relu sans attente à la paire suivante, dit si elle
// reprend la passe au milieu. De même, le mouvement maximal du milieu se relit à la paire suivante
// (NL3) : la paire en cours se décide sur la mesure de la précédente, sans que l'hôte attende le GPU.
// Seule la première paire d'un plan (ou après un saut) attend sa propre mesure.
#include <algorithm>
#include <array>
#include <chrono>
#include <utility>

#include "app/play/upscale_stage.h"
#include "gpu/rife_features.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

namespace {

// Le mouvement d'une passe de RIFE à l'instant même de la sortie (mode direct, paire forte) : le warp le lit
// tel quel, et le mouvement d'ensemble le prend à cet instant (kernels/spec/warp_pan.h).
gpu::Motion at_instant(const gpu::Motion& motion) {
  gpu::Motion read = motion;
  read.at_instant = true;
  return read;
}

}  // namespace

std::expected<void, Refusal> UpscaleStage::enqueue_rife(gpu::Engine& engine, std::span<gpu::Tensor> results) {
  return enqueue_on(engine, rife_in(), rife_in_images_[rife_pair_], rife_encoded_, results);
}

std::expected<void, Refusal> UpscaleStage::enqueue_on(gpu::Engine& engine, const gpu::Tensor& input,
                                                      const std::array<std::uint64_t, 2>& images,
                                                      RifeEncoded& last, std::span<gpu::Tensor> results) {
  // Le numéro d'une image ne revient jamais : des numéros égaux sont les mêmes pixels, dans le même tampon
  // d'entrée pour l'instant seul. Un autre moteur entre-temps (variante des paires calmes) a son propre
  // encodage : rien n'est annoncé.
  auto request = gpu::RifeFeatureRequest::NewPair;
  if (!setup_.rife_encode_all && images[0] != 0 && images[1] != 0 && last.engine == &engine) {
    if (last.buffer == rife_pair_ && last.images == images) {
      request = gpu::RifeFeatureRequest::SamePair;
      engine.next_times_only();
      ++encodes_kept_;
    } else if (last.images[1] == images[0]) {
      request = gpu::RifeFeatureRequest::Following;
      engine.next_pair_follows();
      ++encodes_followed_;
    } else {
      ++encodes_after_gap_;  // la paire d'avant n'a pas eu de passe (dessin tenu, instant sauté)
    }
  } else {
    ++encodes_cold_;
  }
  if (auto* reuse = dynamic_cast<gpu::RifeFeatureHints*>(&engine)) {
    const bool eligible =
        !setup_.rife_encode_all && cadence_ && cadence_factor_ == Factor{8, 1} && images[0] && images[1];
    reuse->next_rife_features(eligible ? request : gpu::RifeFeatureRequest::Disabled);
  }
  const std::array inputs{input};
  auto queued = blame_stage(setup_.backend->enqueue(engine, inputs, results), kMotionRefusalKey);
  last = queued ? RifeEncoded{.engine = &engine, .buffer = rife_pair_, .images = images} : RifeEncoded{};
  return queued;
}

std::expected<void, Refusal> UpscaleStage::interpolate_image(float t) {
  if (gmfss_only()) return run_gmfss(t, middle());  // GMFSS seul, comme RIFE image
  if (auto ok = fill_rife_input(t); !ok) return ok;
  std::array results{rife_out_->tensor()};
  if (auto ok = enqueue_rife(*setup_.rife, results); !ok) return ok;
  return setup_.backend->kernels()->rife_crop(rife_out_->tensor(), middle());
}

std::expected<void, Refusal> UpscaleStage::run_motion(float t, const gpu::Tensor& flow,
                                                      const gpu::Tensor& mask, bool calm) {
  if (auto ok = fill_rife_input(t); !ok) return ok;
  std::array results{flow, mask};
  ++rife_runs_;
  const bool light = calm && setup_.rife_motion_calm != nullptr;
  if (light) ++calm_runs_;
  gpu::Engine& engine = light ? *setup_.rife_motion_calm : *setup_.rife_motion;
  // P6.15 : la passe précédente était le milieu de la paire d'avant, sur ce moteur, et la paire est calme.
  const bool mid = t == 0.5F;
  if (setup_.rife_warm && mid && calm && warm_from_ == &engine && engine.next_warm()) ++warm_runs_;
  warm_from_ = mid ? &engine : nullptr;
  return enqueue_rife(engine, results);
}

gpu::Motion UpscaleStage::mid_motion(std::uint32_t index) const {
  const MotionBuffers& mid = mids_[index];
  // RIFE estime à sa taille, dans ses plans remplis ; le warp met le mouvement à l'échelle.
  const kernels::RifeGeometry g =
      kernels::rife_geometry(setup_.rife_width, setup_.rife_height, setup_.rife_align);
  return {.flow = mid.flow->tensor(),
          .mask = mid.mask->tensor(),
          .area = kernels::Window{
              .x = g.left, .y = g.top, .width = setup_.rife_width, .height = setup_.rife_height}};
}

void UpscaleStage::forget_motion() {
  strong_motion_ = false;
  pair_motion_ = 0.0F;
  motion_measured_ = false;
  motion_.known = false;  // une mesure encore en vol ne vaut plus
  warm_from_ = nullptr;   // ni les blocs grossiers d'une autre scène (P6.15)
  rife_encoded_ = {};     // ni l'encodage des images d'avant la coupe ou le saut
  half_.encoded = {};
  triage_.reset();  // ni le doute de la carte (rife_triage.h)
}

std::expected<void, Refusal> UpscaleStage::settle_motion() {
  if (motion_.ticket == 0) return {};
  const std::uint64_t ticket = std::exchange(motion_.ticket, 0);
  auto biggest = setup_.backend->kernels()->flow_max_take(ticket);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  motion_measured_ = motion_.known;
  if (motion_.known) {
    pair_motion_ = *biggest * motion_.scale;
    strong_motion_ = pair_motion_ >= kernels::single_run_motion(setup_.rife_height);
  }
  return {};
}

std::expected<bool, Refusal> UpscaleStage::measure_first_pair(const gpu::Motion& middle, float t) {
  // C09-04 : la première paire d'un plan (après une coupe ou un saut) n'a pas de paire d'avant pour décider :
  // sa propre mesure est attendue, comme sans poses, s'il reste un instant hors du milieu. Une attente de
  // l'hôte par plan, SPAN de b enfilé avant elle quand le warp le suit.
  if (!flow_max_async_ || motion_measured_ || (intermediates_ <= 1 && t == 0.5F)) return false;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  auto ticket = ops.flow_max_start(middle);
  if (!ticket) return false;
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return std::unexpected(std::move(ok.error()));
  }
  auto biggest = ops.flow_max_take(*ticket);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  pair_motion_ = *biggest;
  strong_motion_ = pair_motion_ >= kernels::single_run_motion(setup_.rife_height);
  return true;
}

std::expected<void, Refusal> UpscaleStage::blend(const gpu::Tensor& a, const gpu::Tensor& b,
                                                 const gpu::Motion& motion, float t, const Target& out,
                                                 bool layered) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Tri des paires (rife_triage.h) : le mouvement fondu là où la carte doute. Le masque du fondu : 1 − t pour
  // un mouvement lu à l'instant, 0,5 pour celui du milieu (kernels/spec/motion_doubt.h).
  gpu::Motion read = triage_.doubted(*setup_.backend, motion, motion.at_instant ? 1.0F - t : 0.5F);
  read.warp = setup_.warp;
  read.pan_lock = setup_.pan_lock;
  if (out.ring != nullptr) return ops.warp_blend_ring(a, b, read, t, *out.ring);
  if (layered) {
    const auto fused = layers_.warp_pair(ops, a, b, *out.tensor, read, nullptr, t, false,
                                         setup_.warp == kernels::RifeWarp::CatmullRom, out.layer_ring);
    if (!fused) return std::unexpected(fused.error());
    if (*fused) return {};
  }
  if (auto ok = ops.warp_blend(a, b, read, t, *out.tensor); !ok || !layered) return ok;
  // Calques (layer_stage.h) : le décor repris de a et b au seul mouvement de caméra ; sans carte, rien. Pas
  // pour DistilDRBA (a et b inversés après ½) ni GMFSS (a et b des clés intermédiaires).
  return layers_.compose_pair(ops, a, b, *out.tensor, t, setup_.warp == kernels::RifeWarp::CatmullRom);
}

std::expected<void, Refusal> UpscaleStage::blend_poses(const gpu::Tensor& a, const gpu::Tensor& b,
                                                       const gpu::Motion& motion, const gpu::Motion* previous,
                                                       float t, const Target& out) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  gpu::Motion read = triage_.doubted(*setup_.backend, motion, 0.5F);  // avec les poses : toujours du milieu
  read.warp = setup_.warp;
  if (out.ring != nullptr) return ops.warp_blend_poses_ring(a, b, read, previous, t, *out.ring);
  const auto fused = layers_.warp_pair(ops, a, b, *out.tensor, read, previous, t, true,
                                       setup_.warp == kernels::RifeWarp::CatmullRom, out.layer_ring);
  if (!fused) return std::unexpected(fused.error());
  if (*fused) return {};
  if (auto ok = ops.warp_blend_poses(a, b, read, previous, t, *out.tensor); !ok) return ok;
  // Les poses gardent le rythme des dessins ; le décor suit la caméra à l'instant t (le rythme par calque).
  return layers_.compose_pair(ops, a, b, *out.tensor, t, setup_.warp == kernels::RifeWarp::CatmullRom);
}

std::expected<void, Refusal> UpscaleStage::interpolate_direct(std::uint32_t output, float t,
                                                              const gpu::Motion& other, const gpu::Tensor& a,
                                                              const gpu::Tensor& b, const Target& out) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // En mode direct, strong_half rend toujours strong_motion_ (la paire forte passe au second RIFE).
  auto run = strong_for(output, t, other, strong_motion_);
  if (!run) return std::unexpected(std::move(run.error()));
  // Passe enfilée à l'arrivée de la paire : la mesure du premier instant y est déjà lancée (run_early).
  if (first_middle() && !(early_.ready && early_.runs[output])) {
    // Au premier instant s, le plus grand déplacement vaut max(s, 1 − s) de celui de la paire,
    // contre 1/2 au milieu : mis à l'échelle du milieu (et de RIFE) pour le seuil, relu à la paire
    // suivante.
    auto ticket = ops.flow_max_start(run->motion);
    if (ticket) {
      motion_ =
          PendingMotion{.ticket = *ticket, .scale = run->scale * 0.5F / std::max(t, 1.0F - t), .known = true};
    } else {
      flow_max_async_ = false;
    }
  }
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return ok;
    if (mixed_grade_pair()) return repeat_grade_a(out);
  }
  return blend(a, b, at_instant(run->motion), t, out, true);
}

// Le mouvement maximal du milieu relu par l'hôte (ticket 0 : mesuré sur-le-champ), son attente au profil de
// fin (« attente du mouvement ») : la relecture suit RIFE et flow_max sur la voie d'interpolation, la plus
// basse (diagnostic async, piste 5).
std::expected<float, Refusal> UpscaleStage::read_motion(std::uint64_t ticket, const gpu::Motion& middle) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const auto asked = std::chrono::steady_clock::now();
  auto biggest = ticket != 0 ? ops.flow_max_take(ticket) : ops.flow_max_now(middle);
  motion_waits_.keep(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked)
          .count());
  return biggest;
}

std::expected<void, Refusal> UpscaleStage::begin_motion_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Motion middle = mid_motion(mid_);
  poses_ = setup_.live && setup_.live->keep_poses();
  single_run_ = false;
  if (auto ok = settle_motion(); !ok) return ok;
  // Garder les poses demande le mouvement du milieu à chaque instant : une seule passe, au milieu.
  direct_run_ = motion_direct(t);
  if (direct_run_) {
    ++multi_pairs_;
    ++direct_pairs_;
    // Le milieu n'est pas estimé : la paire suivante ne garde pas les poses d'après lui.
    now_ = PairMotion::Unknown;
    return {};
  }
  // RIFE au milieu ; s'il reste plus d'une image à faire, son mouvement maximal dit si cette
  // passe suffit (kernels/spec/warp.h, seuil mis à la hauteur de RIFE).
  if (auto ok = run_motion(0.5F, middle.flow, middle.mask, calm_pair()); !ok) return ok;
  if (poses_) {
    single_run_ = true;
    // Audit F10 : le mouvement du milieu mesuré en fond, relu à la paire suivante (settle_motion) ; une
    // paire qui suit un mouvement fort a RIFE à chaque instant, et non le milieu extrapolé. Mesuré à
    // chaque paire, une seule image intermédiaire comprise : en Rapide sur un GPU chargé (ou à ×1,5),
    // l'unique instant tombe rarement à 1/2, et sans mesure il gardait le milieu extrapolé en plein
    // mouvement (hachures, contours doublés).
    auto measured = measure_first_pair(middle, t);
    if (!measured) return std::unexpected(std::move(measured.error()));
    // Le milieu n'a pas changé : la paire d'après reprend la mesure déjà relue, ou celle encore en vol.
    motion_measured_ = *measured;
    if (flow_max_async_ && !*measured) {
      if (auto ticket = ops.flow_max_start(middle))
        motion_ = PendingMotion{.ticket = *ticket, .scale = 1.0F, .known = true};
      else
        flow_max_async_ = false;
    }
    if (strong_motion_ && (intermediates_ > 1 || t != 0.5F)) ++multi_pairs_;
  } else if (intermediates_ > 1) {
    // Warp après SPAN : SPAN de b enfilé entre la mesure et sa relecture, qui ne l'attend pas.
    auto ticket = ops.flow_max_start(middle);
    std::expected<float, Refusal> biggest;
    // Le mélange (upscale_gmfss.cpp) décide d'après la paire elle-même : après une paire forte, la mesure est
    // attendue, la paire calme suivante reprend la mesure en fond.
    const bool own_measure = strong_motion_ && setup_.gmfss.use == GmfssUse::Middle;
    if (ticket && motion_measured_ && !own_measure) {
      // La paire précédente, calme, a décidé : celle-ci n'a qu'une passe ; sa mesure décide la suivante. Son
      // mouvement reste celui de la paire (les clés du mélange sous le seuil le lisent).
      motion_ = PendingMotion{.ticket = *ticket, .scale = 1.0F, .known = true};
      biggest = pair_motion_;
    } else if (ticket) {
      if (warps_spanned()) {
        if (auto ok = span_current(); !ok) return ok;
      }
      biggest = read_motion(*ticket, middle);
    } else {
      flow_max_async_ = false;
      biggest = read_motion(0, middle);
    }
    if (!biggest) return std::unexpected(std::move(biggest.error()));
    motion_measured_ = flow_max_async_;
    pair_motion_ = *biggest;
    single_run_ = *biggest < kernels::single_run_motion(setup_.rife_height);
    strong_motion_ = !single_run_;
    if (single_run_) {
      ++single_pairs_;
    } else {
      ++multi_pairs_;
    }
  }
  now_ = PairMotion::Moving;
  if (gmfss_.behind && gmfss_strong()) ++gmfss_.behind_pairs;
  return {};
}

std::optional<bool> UpscaleStage::strong_half(float t) const {
  // Échelle par paire : seule une paire forte passe au second RIFE, pas l'instant unique hors du milieu.
  if (direct_run_) return strong_motion_;
  // Moins de passes sur les paires fortes (essai) : l'instant proche du milieu s'en déduit, comme sur une
  // paire calme ; seuls les instants que le milieu prolongé ne sert plus repassent par RIFE.
  if (poses_ && strong_motion_ && t != 0.5F && setup_.live && setup_.live->strong_middle() &&
      middle_reaches(pair_motion_, t, kernels::single_run_motion(setup_.rife_height)))
    return std::nullopt;
  // Garder les poses, mouvement fort : RIFE à l'instant exact (l'atout de RIFE), les poses ne valent que pour
  // les paires calmes, où le milieu extrapolé ne laisse pas de double contour.
  if (poses_ && strong_motion_ && t != 0.5F) return true;
  if (poses_ && before_ != PairMotion::Unknown) return std::nullopt;
  if (single_run_ || t == 0.5F) return std::nullopt;
  return true;  // mouvement fort : RIFE à cet instant, son mouvement tel quel
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> UpscaleStage::interpolate_by_motion(std::uint32_t output, const gpu::Tensor& a,
                                                                 const gpu::Tensor& b, const Target& out) {
  const float t = instants_[output].t;
  const gpu::Motion middle = mid_motion(mid_);
  // Mouvement d'un autre instant que le milieu, tel quel (t = 1/2 au warp : « estimé »).
  const gpu::Motion other{.flow = flow_->tensor(), .mask = mask_->tensor(), .area = middle.area};
  // La paire se décide à sa première image intermédiaire, sauf si son arrivée l'a déjà fait (run_early).
  if (first_middle() && !early_.ready) {
    if (auto ok = begin_motion_pair(t); !ok) return ok;
  }
  // Le mélange (upscale_gmfss.cpp) : M par GMFSS, RIFE sur les demi-paires ; b passée par SPAN avant.
  if (gmfss_pair()) {
    if (warps_spanned()) {
      if (auto ok = span_current(); !ok) return ok;
      if (mixed_grade_pair()) return repeat_grade_a(out);
    }
    return interpolate_middle(t, a, b, out);
  }
  if (direct_run_) return interpolate_direct(output, t, other, a, b, out);
  // Warp après SPAN : b agrandie ici (si la relecture du mouvement maximal ne l'a pas déjà enfilée),
  // après la passe de RIFE et la mesure que l'hôte attend : elles ne passent pas derrière SPAN.
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return ok;
    if (mixed_grade_pair()) return repeat_grade_a(out);
  }
  if (const std::optional<bool> half = strong_half(t)) {
    auto run = strong_for(output, t, other, *half);
    if (!run) return std::unexpected(std::move(run.error()));
    return blend(a, b, at_instant(run->motion), t, out, true);
  }
  if (strong_motion_ && t != 0.5F) ++strong_derived_;
  // Paire forte : ses autres instants sont RIFE à l'instant exact (strong_half), sans poses ; son milieu suit
  // la même loi. Avec les poses après un dessin tenu, le milieu sautait jusqu'à b entre 1/4 et 3/4 linéaires
  // : l'image d'après reculait (retours en arrière une paire sur deux sur un dessin en deux qui bouge vite).
  if (poses_ && before_ != PairMotion::Unknown && !strong_motion_) {
    const gpu::Motion previous = mid_motion(mid_ ^ 1U);
    return blend_poses(a, b, middle, before_ == PairMotion::Moving ? &previous : nullptr, t, out);
  }
  return blend(a, b, middle, t, out, true);
}

}  // namespace kirari::app::play
