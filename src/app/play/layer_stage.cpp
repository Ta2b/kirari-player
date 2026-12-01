#include "app/play/layer_stage.h"

#include <array>
#include <cstddef>
#include <format>
#include <string>
#include <utility>

#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/resample.h"

namespace kirari::app::play {
namespace {

int width_of(const gpu::Tensor& t) {
  return static_cast<int>(t.shape.dims[3]);
}
int height_of(const gpu::Tensor& t) {
  return static_cast<int>(t.shape.dims[2]);
}

std::string source_text(const LayerTraceSource& source) {
  return std::format("{}:{}@{}", source.epoch, source.id.value, source.pts_us);
}

std::string source_text(const std::optional<LayerTraceSource>& source) {
  return source ? source_text(*source) : "-";
}

std::string affine_text(const kernels::Affine& a) {
  return std::format("[{:.17g},{:.17g},{:.17g},{:.17g},{:.17g},{:.17g}]", a[0], a[1], a[2], a[3], a[4], a[5]);
}

std::string plane_text(const PairLayers& plane) {
  // Empreinte stable des tuiles binaires uniquement ; les dimensions et l'affine restent explicites.
  std::uint64_t hash = 14695981039346656037ULL;
  for (const std::uint8_t tile : plane.decor) hash = (hash ^ tile) * 1099511628211ULL;
  return std::format("{}x{}@{} {}x{} part {:.17g} masque {:016x} affine {}", plane.cols, plane.rows,
                     plane.tile_px, plane.work_width, plane.work_height, plane.share, hash,
                     affine_text(plane.camera));
}

std::string scene_text(const std::optional<kernels::SceneMotion>& scene) {
  if (!scene) return "-";
  return std::format("ajustée {} affinée {} résidu {:.17g} tuiles {} coupe {} fondu {} affine {}",
                     scene->camera_fit, scene->camera_refined, scene->residual, scene->residual_tiles,
                     scene->cut_likely, scene->fade, affine_text(scene->camera));
}

std::string_view action_text(PlateAction action) {
  switch (action) {
    case PlateAction::None:
      return "None";
    case PlateAction::Refresh:
      return "Refresh";
    case PlateAction::Use:
      return "Use";
  }
  return "inconnue";
}

}  // namespace

std::expected<void, Refusal> LayerStage::allocate(gpu::Backend& backend, const LayerSetup& setup,
                                                  const gpu::Shape& work_shape, const gpu::Shape& out_shape,
                                                  bool spanned) {
  // Une allocation remplace les pixels de la clé, même à taille égale : aucun état ne certifie le nouveau
  // tampon avant sa première capture de SPAN. Le cas sans plaque libère aussi l'ancienne ressource.
  forget();
  plate_.reset();
  presentation_.reset();
  plate_refused_ = false;
  work_width_ = static_cast<int>(work_shape.dims[3]);
  work_height_ = static_cast<int>(work_shape.dims[2]);
  if (setup.trace)
    log_channel("gpu")->info("trace calques : activée, calques {}, plaque {}, fusion {}, garde NVOF {}",
                             setup.layers, setup.plate_on(), setup.fused, setup.nvof_guard);
  if (!setup.plate_on() || !spanned) return {};
  auto tensor = backend.alloc_tensor(gpu::TensorType::F16, out_shape);
  if (!tensor) return std::unexpected(std::move(tensor.error()));
  plate_ = std::move(*tensor);
  return {};
}

void LayerStage::forget() {
  trace_forget("discontinuité, allocation ou Smooth");
  pair_.reset();
  secondary_.reset();
  fused_sources_.reset();
  plate_track_.forget();
  plate_step_ = {};
  plate_ready_ = false;
  key_pending_ = false;
  plate_source_ready_ = false;
  presentation_ready_ = false;
  neighbours_.forget();
}

void LayerStage::trace_forget(std::string_view why) {
  if (trace_key_ || trace_pending_key_)
    log_channel("gpu")->info("trace plaque : Forget source {} clé copiée {} clé prévue {} motif {}",
                             trace_pair_ ? source_text(trace_pair_->right) : "-", source_text(trace_key_),
                             source_text(trace_pending_key_), why);
  trace_key_.reset();
  trace_pending_key_.reset();
}

void LayerStage::trace_plate(std::string_view action) const {
  if (!trace_pair_) return;
  log_channel("gpu")->info("trace plaque : {} source {} clé copiée {} clé prévue {} prête {} affine clé→b {}",
                           action, source_text(trace_pair_->right), source_text(trace_key_),
                           source_text(trace_pending_key_), plate_ready_, affine_text(plate_step_.key_to_b));
}

void LayerStage::arrive(const PairFacts& facts, const LayerSetup& setup, bool smooth_first,
                        bool smooth_second, const std::optional<NeighbourCamera>& late_neighbour,
                        const std::optional<LayerTracePair>& trace) {
  const bool continues = facts.same_epoch && !pair_cut(facts);
  const bool smooth = smooth_first || smooth_second;
  trace_pair_ = setup.trace ? trace : std::nullopt;
  pair_.reset();
  secondary_.reset();
  pair_layers_ = setup.layers;
  fused_ = setup.fused;
  fused_sources_.reset();
  plate_step_ = {};
  plate_source_ready_ = false;
  presentation_ready_ = false;
  if (refused_ || (!setup.layers && !setup.plate_on())) {
    if (trace_pair_)
      log_channel("gpu")->info("trace calques : paire {}→{} carte {} ticket {} inactifs (refus {})",
                               source_text(trace_pair_->left), source_text(trace_pair_->right),
                               trace_pair_->scene_read, trace_pair_->ticket, refused_);
    return;
  }
  if (!continues) forget();
  if (smooth) {
    ++counts_.smooth;
    forget();
    if (trace_pair_)
      log_channel("gpu")->info("trace calques : paire {}→{} carte {} ticket {} Smooth, sans calques",
                               source_text(trace_pair_->left), source_text(trace_pair_->right),
                               trace_pair_->scene_read, trace_pair_->ticket);
    return;
  }
  // L'affinage de la paire en retard : la caméra lk d'une paire d'avant (layer_plan.h, with_neighbour).
  if (continues && late_neighbour) neighbours_.seen(*late_neighbour);
  neighbours_.next();
  bool borrowed = false;
  auto planes = plan_layer_planes(facts.scene, neighbours_.for_pair(), work_width_, work_height_, borrowed,
                                  setup.nvof_guard);
  auto& planned = planes.primary;
  if (!planned && planned.error() == LayerSkip::Cut) neighbours_.forget();  // jamais d'un autre plan
  if (const auto own = refined_camera(facts.scene)) neighbours_.seen(*own);
  if (planned || (setup.layers && planes.secondary)) {
    ++counts_.pairs;
    if (planned) {
      counts_.share += planned->share;
      counts_.roundtrip_edges += planned->roundtrip_edges;
      counts_.roundtrip_camera_edges += planned->roundtrip_camera_edges;
      counts_.roundtrip_protected += planned->roundtrip_protected;
    }
    if (setup.layers && planes.secondary) {
      counts_.share += planes.secondary->share;
      ++counts_.secondary_pairs;
    }
    if (planned && facts.scene && facts.scene->roundtrip) {
      ++counts_.roundtrip_pairs;
      if (!facts.scene->roundtrip_photo_edge_a.empty()) ++counts_.roundtrip_camera_pairs;
    }
    if (borrowed) ++counts_.borrowed;
  } else {
    ++counts_.skipped[static_cast<std::size_t>(planned.error())];
  }
  if (plate_ != nullptr && !plate_refused_) {
    // Une clé décidée dont SPAN n'a pas tourné (SPAN de b repris d'un dessin tenu, fait en avance, ou image
    // sautée) : la plaque tient encore l'ancienne clé, à la place de laquelle le suivi compte déjà. Il
    // repart, la paire refait une clé.
    if (key_pending_) {
      trace_forget("clé prévue non copiée");
      plate_track_.forget();
    }
    plate_step_ = plate_track_.step(planned, continues);
    key_pending_ = plate_step_.action == PlateAction::Refresh;
    if (plate_step_.action != PlateAction::Use) plate_ready_ = false;
    if (trace_pair_) {
      if (plate_step_.action != PlateAction::Use)
        trace_forget(planned ? "nouvelle clé" : name(planned.error()));
      if (key_pending_) trace_pending_key_ = trace_pair_->right;
      trace_plate(action_text(plate_step_.action));
    }
  }
  if (trace_pair_)
    log_channel("gpu")->info(
        "trace calques : paire {}→{} carte {} ticket {} continues {} scène {} voisin {} emprunt {} primaire "
        "{} secondaire {}",
        source_text(trace_pair_->left), source_text(trace_pair_->right), trace_pair_->scene_read,
        trace_pair_->ticket, continues, scene_text(facts.scene),
        late_neighbour ? affine_text(late_neighbour->camera) : "-", borrowed,
        planned ? plane_text(*planned) : std::string(name(planned.error())),
        planes.secondary ? plane_text(*planes.secondary) : "-");
  if (planned && setup.layers) pair_ = std::move(*planned);
  // La plaque relit les tuiles de b : gardées même sans calques sur les images intermédiaires.
  if (planned && !setup.layers && plate_step_.action != PlateAction::None) pair_ = std::move(*planned);
  if (setup.layers) secondary_ = std::move(planes.secondary);
}

std::expected<void, Refusal> LayerStage::compose_pair(gpu::KernelOps& ops, const gpu::Tensor& a,
                                                      const gpu::Tensor& b, const gpu::Tensor& out, float t,
                                                      bool cubic) {
  if ((!pair_ && !secondary_) || !pair_layers_ || refused_) return {};
  KIRARI_TRACE("calques");
  bool composed = false;
  for (const auto* plane : {&pair_, &secondary_}) {
    if (!*plane) continue;
    const auto params = pair_params(**plane, width_of(out), height_of(out), static_cast<double>(t), cubic);
    if (!params) continue;
    auto ok = ops.compose_layers({.out = out, .a = a, .b = b, .params = *params});
    if (!ok) {
      // Les appels suivants gardent RIFE. Sur cette image, un premier plan déjà composé reste valide.
      log_channel("gpu")->warn("calques refusés ({}) : composition arrêtée pour la lecture",
                               ok.error().detail);
      refused_ = true;
      ++counts_.refused;
      trace_forget("composition de calques refusée");
      return {};
    }
    composed = true;
    if (trace_pair_)
      log_channel("gpu")->info("trace calques : plan {} composé paire {}→{} t {:.9g}",
                               plane == &pair_ ? "primaire" : "secondaire", source_text(trace_pair_->left),
                               source_text(trace_pair_->right), t);
  }
  if (composed) ++counts_.composed;
  return {};
}

std::expected<bool, Refusal> LayerStage::warp_pair(gpu::KernelOps& ops, const gpu::Tensor& a,
                                                   const gpu::Tensor& b, const gpu::Tensor& out,
                                                   const gpu::Motion& motion, const gpu::Motion* previous,
                                                   float t, bool poses, bool cubic, LayerRingOutput* ring) {
  // Deux modèles : l'appelant fait le warp RIFE normal puis compose_pair sur son tenseur. Un deuxième
  // warp fusionné repartirait de RIFE et écraserait le premier plan, y compris dans le ring.
  if (!fused_ || !pair_ || secondary_ || !pair_layers_ || refused_) return false;
  const auto params = pair_params(*pair_, width_of(out), height_of(out), static_cast<double>(t), cubic);
  if (!params) return false;
  KIRARI_TRACE("warp et calques");
  const std::array sources{a.handle + a.offset, b.handle + b.offset};
  const bool same = fused_sources_ == sources;
  const gpu::KernelOps::LayerJob job{.out = out, .a = a, .b = b, .params = *params};
  std::expected<void, Refusal> ok;
  if (ring != nullptr) {
    ok = ops.warp_layered_ring(job, motion, previous, t, poses, same, ring->target);
    if (!ok && ok.error().code == RefusalCode::FormatUnsupported) ring = nullptr;
  }
  if (ring == nullptr) ok = ops.warp_layered(job, motion, previous, t, poses, same);
  if (!ok) {
    fused_sources_.reset();
    if (ok.error().code == RefusalCode::FormatUnsupported) return false;
    return std::unexpected(std::move(ok.error()));
  }
  fused_sources_ = sources;
  if (ring != nullptr) ring->written = true;
  ++counts_.composed;
  ++counts_.fused_composed;
  if (trace_pair_)
    log_channel("gpu")->info("trace calques : composés paire {}→{} t {:.9g} fusionnés",
                             source_text(trace_pair_->left), source_text(trace_pair_->right), t);
  return true;
}

void LayerStage::refuse_plate(const Refusal& why, std::string_view where) {
  log_channel("gpu")->warn("plaque de décor refusée ({} : {}) : source sans plaque pour la lecture", where,
                           why.detail);
  plate_refused_ = true;
  plate_ready_ = false;
  plate_source_ready_ = false;
  presentation_ready_ = false;
  ++counts_.refused;
  trace_forget(where);
}

std::expected<void, Refusal> LayerStage::after_span(gpu::Backend& backend, const LayerSetup& setup,
                                                    const gpu::Tensor& spanned) {
  if (refused_ || plate_refused_ || plate_ == nullptr || !setup.plate_on() || !pair_ ||
      plate_step_.action == PlateAction::None)
    return {};
  KIRARI_TRACE("plaque de décor");
  if (plate_step_.action == PlateAction::Refresh) {
    // La sortie de SPAN copiée telle quelle (même taille : Area ne mélange rien).
    auto ok = backend.kernels()->resample(spanned, kernels::Filter::Area, plate_->tensor());
    if (!ok) {
      refuse_plate(ok.error(), "copie de la clé refusée");
      return {};
    }
    plate_ready_ = true;
    key_pending_ = false;
    ++counts_.keys;
    if (trace_pair_) {
      trace_key_ = trace_pending_key_;
      trace_pending_key_.reset();
      trace_plate("Refresh-copiée");
    }
    return {};  // la clé est la sortie de SPAN : rien à y composer
  }
  if (!plate_ready_) {
    trace_plate("Use-sans-clé");
    return {};
  }
  plate_source_ready_ = true;
  return {};
}

void LayerStage::suppress_plate_for_grade() {
  if (!plate_source_ready_) return;
  plate_source_ready_ = false;
  if (++counts_.plate_grade_skips == 1)
    log_channel("gpu")->info(
        "plaque de décor : repli sans plaque sous le grade source (historique non rejouable)");
  trace_plate("Use-grade-source-incompatible");
}

const gpu::Tensor& LayerStage::source_for_presentation(gpu::Backend& backend, const LayerSetup& setup,
                                                       const gpu::Tensor& spanned, bool cubic) {
  if (refused_ || plate_refused_ || !setup.plate_on() || !plate_source_ready_ || !pair_ || !plate_ready_)
    return spanned;
  if (presentation_ready_) return presentation_->tensor();
  KIRARI_TRACE("plaque de présentation");
  const auto params = plate_params(plate_track_.key(), *pair_, plate_step_.key_to_b, width_of(spanned),
                                   height_of(spanned), cubic);
  if (!params) {
    trace_plate("Use-sans-paramètres");
    return spanned;
  }
  if (!presentation_) {
    auto made = backend.alloc_tensor(spanned.type, spanned.shape);
    if (!made) {
      refuse_plate(made.error(), "tampon de présentation refusé");
      return spanned;
    }
    presentation_ = std::move(*made);
  }
  // Les copies de la plaque, sa composition et write_slot de la source sont enfilés sur la même voie
  // Upscale. Le prochain Use ne réécrit ce tampon qu'après la lecture du slot précédent.
  const gpu::Tensor& display = presentation_->tensor();
  auto ok = backend.kernels()->resample(spanned, kernels::Filter::Area, display);
  if (ok) ok = backend.kernels()->compose_layers({.out = display, .a = plate_->tensor(), .params = *params});
  if (!ok) {
    refuse_plate(ok.error(), "copie ou composition de présentation refusée");
    return spanned;
  }
  presentation_ready_ = true;
  ++counts_.plated;
  trace_plate("Use-composée");
  return display;
}

void LayerStage::log_summary(const LayerSetup& setup) const {
  if (!setup.layers && !setup.plate_on()) return;
  std::string skipped;
  for (std::size_t i = 0; i < kLayerSkipCount; ++i) {
    if (counts_.skipped[i] == 0) continue;
    if (!skipped.empty()) skipped += ", ";
    skipped += std::format("{} {}", name(static_cast<LayerSkip>(i)), counts_.skipped[i]);
  }
  const double share = counts_.pairs > 0 ? 100.0 * counts_.share / static_cast<double>(counts_.pairs) : 0.0;
  log_channel("gpu")->info(
      "calques : {} paires avec calques (dont {} avec la caméra lk d'une voisine, {:.0f} % de décor en "
      "moyenne), {} images composées ; sans : {}{} ; plaque : {} clés, {} sources reprises{}",
      counts_.pairs, counts_.borrowed, share, counts_.composed,
      skipped.empty() ? std::string("aucune") : skipped,
      counts_.smooth > 0 ? std::format(", Smooth {}", counts_.smooth) : std::string(), counts_.keys,
      counts_.plated,
      refused_         ? " ; coupés par un refus du backend"
      : plate_refused_ ? " ; plaque coupée par un refus du backend"
                       : "");
  if (counts_.roundtrip_pairs > 0) {
    log_channel("gpu")->info(
        "calques : {} tuiles de bord avec désaccord NVOF sur {} paires relues ; {} aussi vérifiées sur "
        "l'image sous la caméra de la paire ({} paires avec les deux mesures)",
        counts_.roundtrip_edges, counts_.roundtrip_pairs, counts_.roundtrip_camera_edges,
        counts_.roundtrip_camera_pairs);
    if (counts_.roundtrip_protected > 0)
      log_channel("gpu")->info("calques NVOF : {} tuiles de bord rendues au RIFE",
                               counts_.roundtrip_protected);
  }
  if (counts_.fused_composed > 0)
    log_channel("gpu")->info("warp et calques fusionnés : {} images", counts_.fused_composed);
  if (counts_.secondary_pairs > 0)
    log_channel("gpu")->info("calques : {} paires avec un second plan rigide, composition séparée",
                             counts_.secondary_pairs);
  if (counts_.plate_grade_skips > 0)
    log_channel("gpu")->info("plaque de décor : {} sources sans plaque sous le grade source",
                             counts_.plate_grade_skips);
}

}  // namespace kirari::app::play
