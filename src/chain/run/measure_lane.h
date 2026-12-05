// Les mesures de la paire que l'hôte relit (scores_start, scores_now), enfilées sur la voie de mesure le
// temps d'une portée, même quand l'étage tient tout le reste sur une seule voie (essai --measure-lane).
//
// Sur une seule file CUDA, la copie des scores passe derrière tout ce qui a été enfilé avant elle (fenêtre de
// TemporalFix, SPAN, attentes de l'anneau) : l'hôte qui la relit attend cette queue (cudaEventSynchronize
// sous rife.scores, trace nsys sur RTX 4070 Ti). Sur la voie de mesure, le backend ne fait attendre la
// mesure que l'écriture de ses deux images (LaneHazards, gpu/lanes.h) ; sous TemporalFix, ce sont les images
// brutes, ingérées une source plus tôt, déjà prêtes. Même noyau sur les mêmes images : les mêmes scores.
// Les écritures suivantes de ces images attendent la mesure sur l'autre file : l'ordre reste celui d'une
// file unique. Un backend à une voie ignore le changement.
#pragma once

#include "gpu/backend.h"
#include "gpu/lanes.h"

namespace kirari::app::play {

class MeasureLane {
 public:
  // wanted : l'essai demandé ; current : la voie de l'étage, rendue au backend en fin de portée.
  MeasureLane(gpu::Backend& backend, gpu::Lane current, bool wanted)
      : backend_(wanted && current != gpu::Lane::Measure ? &backend : nullptr), back_(current) {
    if (backend_ != nullptr) backend_->use_lane(gpu::Lane::Measure);
  }
  ~MeasureLane() {
    if (backend_ != nullptr) backend_->use_lane(back_);
  }
  MeasureLane(const MeasureLane&) = delete;
  MeasureLane& operator=(const MeasureLane&) = delete;
  MeasureLane(MeasureLane&&) = delete;
  MeasureLane& operator=(MeasureLane&&) = delete;

 private:
  gpu::Backend* backend_;
  gpu::Lane back_;
};

}  // namespace kirari::app::play
