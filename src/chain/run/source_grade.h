// Le grade avant le warp (toujours pris, sans réglage) : l'image source sortie de SPAN, ou sans SPAN sa copie
// à la taille de travail, est gradée une fois, sur place, avant que le warp de RIFE n'en tire les images
// intermédiaires. Avec RIFE ×8, le grade tourne une fois par source au lieu de huit.
//
// L'étage d'agrandissement (upscale_stage.h) appelle grade() juste après SPAN, sur son propre fil : le
// tenseur est écrit dans une image du même protocole que le ring (core/ring.h), gradé par libplacebo hors
// écran avec les paramètres que l'écran applique à cet instant, puis relu dans le même tenseur
// (KernelOps::read_ring). Le warp mélange alors des images gradées, et l'écran les montre telles quelles
// (RingFrame::graded).
//
// Ce qui change à l'image : le grade d'une image intermédiaire est le mélange des grades de ses deux sources
// au lieu du grade de leur mélange ; un réglage changé en pause ne se voit qu'à l'image source suivante ; les
// paramètres du plan sont ceux de l'écran au moment de l'agrandissement, une image source plus tôt environ.
// Sortie HDR10 seulement : en SDR, la marge des éclats change à la coupe de plan et doit suivre l'image
// affichée. L'essai KIRARI_AB_SDR_SOURCE_GRADE (placebo_grade.cpp) grade aussi en SDR, chaque source au
// grade de son plan, que la chaîne tire d'avance de la pré-analyse (PlaceboScreen::set_grade_ahead).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include <libplacebo/colorspace.h>

#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "render/cube_lut.h"
#include "render/grade.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// La source gradée : son époque et son pts.
struct GradedSource {
  std::uint32_t epoch = 0;
  std::int64_t pts_us = kNoPts;
};

// Le grade d'un plan à venir, dès le pts de sa première image.
struct GradeAhead {
  std::int64_t from_us = 0;
  render::GradeParams params;
};

// Ce que l'écran applique à sa dernière présentation, publié pour le fil de l'agrandissement.
struct SourceGradeState {
  // Le grade de la sortie ; rien : pas de grade avant le warp maintenant (grade coupé ou absent, sortie SDR,
  // source HDR, Anime4K en jeu).
  std::optional<render::GradeParams> params;
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks;
  std::optional<render::Grade::KwinMatch> kwin;
  pl_color_space source{};  // la couleur des images du ring
  pl_color_space target{};  // celle de la sortie : les images gradées y sont
  bool deband = false;      // débandage de libplacebo, sans grain (celui de l'écran sous le grade)
  std::string_view off;     // sans params : pourquoi, pour le journal de fin du grade avant le warp
  // Les grades des plans qui suivent celui de l'écran, triés par from_us, pour les images de l'époque
  // ahead_epoch : une source gradée avant que l'écran n'arrive à son plan prend celui de son plan
  // (PlaceboScreen::set_grade_ahead), et non celui du plan affiché.
  std::vector<GradeAhead> ahead;
  std::uint32_t ahead_epoch = 0;
};

// Le grade d'une source : celui du dernier plan à venir déjà commencé à son pts, sinon celui de l'écran ; nul
// sans grade. Une demi-milliseconde de marge sur le pts de coupe, que la pré-analyse lit dans le même flux.
inline const render::GradeParams* grade_of_source(const SourceGradeState& state, const GradedSource& source) {
  if (!state.params) return nullptr;
  constexpr std::int64_t kSlackUs = 500;
  const render::GradeParams* chosen = &*state.params;
  if (source.pts_us == kNoPts || source.epoch != state.ahead_epoch) return chosen;
  for (const GradeAhead& next : state.ahead) {
    if (source.pts_us + kSlackUs < next.from_us) break;
    chosen = &next.params;
  }
  return chosen;
}

class SourceGradeShare {
 public:
  void put(SourceGradeState state) {
    const std::scoped_lock lock(mutex_);
    state_ = std::move(state);
  }
  SourceGradeState get() const {
    const std::scoped_lock lock(mutex_);
    return state_;
  }
  bool available() const {
    const std::scoped_lock lock(mutex_);
    return state_.params.has_value();
  }

 private:
  mutable std::mutex mutex_;
  SourceGradeState state_;
};

class SourceGrader {
 public:
  SourceGrader() = default;
  SourceGrader(const SourceGrader&) = delete;
  SourceGrader& operator=(const SourceGrader&) = delete;
  SourceGrader(SourceGrader&&) = delete;
  SourceGrader& operator=(SourceGrader&&) = delete;
  virtual ~SourceGrader() = default;
  virtual bool available() const { return false; }
  // rgb (RGB planaire de la taille des slots du ring, la sortie de SPAN) gradé sur place, sur la voie
  // courante du backend. Vrai : gradé ; faux : rien à grader maintenant, l'image reste telle quelle et
  // l'écran la gradera. Refus : le backend sans read_ring, une image ou un rendu refusés ; l'étage cesse
  // alors de grader, et l'écran reprend le grade. debanded : la source a été débandée avant SPAN
  // (KernelOps::deband), libplacebo ne la débande pas une seconde fois. source : l'époque et le pts de
  // l'image.
  virtual std::expected<bool, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb, bool debanded,
                                             const GradedSource& source) = 0;
};

}  // namespace kirari::app::play
