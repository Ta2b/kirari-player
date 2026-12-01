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
// Les éclats sur les seuls effets (effect_book.h) suivent la carte de la scène de chaque source gradée, à son
// propre masque lissé, et non celui de l'écran.
// Sortie HDR10 seulement : en SDR, la marge des éclats change à la coupe de plan et doit suivre l'image
// affichée.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

#include <libplacebo/colorspace.h>

#include "app/play/effect_book.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "render/cube_lut.h"
#include "render/grade.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// Le booléen du ring atteste un encodage PQ BT.2020, et non la couleur de la cible actuelle. En HDR10,
// garder les métadonnées de cible comme jusqu'ici ; si la cible a changé de domaine, ne pas interpréter
// les codes PQ du ring comme des codes SDR. Les métadonnées exactes par image restent à transporter.
inline bool hdr10_encoding(const pl_color_space& color) {
  return color.transfer == PL_COLOR_TRC_PQ && color.primaries == PL_COLOR_PRIM_BT_2020;
}

inline pl_color_space encoded_frame_color(const pl_color_space& source, const pl_color_space& target,
                                          bool graded) {
  if (!graded) return source;
  return hdr10_encoding(target) ? target : pl_color_space_hdr10;
}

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
};

class SourceGradeShare {
 public:
  // Le ring de l'écran a été construit avec succès. Les PTS, IDs et époques peuvent recommencer à zéro ;
  // ni paramètres ni mesures du ring précédent n'appartiennent à celui-ci.
  void begin_generation(std::uint32_t generation) {
    const std::scoped_lock lock(mutex_);
    clear_locked();
    generation_ = generation;
    state_.off = "grade de cette génération non encore publié";
  }
  void clear_generation() {
    const std::scoped_lock lock(mutex_);
    clear_locked();
    generation_.reset();
  }
  void put(std::uint32_t generation, SourceGradeState state) {
    const std::scoped_lock lock(mutex_);
    if (generation_ != generation) return;
    state_ = std::move(state);
  }
  SourceGradeState get(std::uint32_t generation) const {
    const std::scoped_lock lock(mutex_);
    if (generation_ != generation) {
      SourceGradeState absent;
      absent.off = "génération du grade indisponible";
      return absent;
    }
    return state_;
  }
  // L'autre sens : le masque des effets des dernières sources gradées, pour le journal d'un instantané. Le
  // grade avant le warp travaille en avance sur l'écran : l'image montrée retrouve le sien par son pts.
  void note_effects(std::uint32_t generation, const EffectSummary& seen) {
    const std::scoped_lock lock(mutex_);
    if (generation_ != generation) return;
    effects_[next_effect_] = seen;
    next_effect_ = (next_effect_ + 1) % effects_.size();
  }
  // Celui de la source exacte s'il est encore gardé. Une synthèse n'a pas de masque unique mesuré ;
  // ne jamais lui substituer le dernier masque d'une autre source.
  std::optional<EffectSummary> effects(std::uint32_t generation, std::uint32_t epoch, std::int64_t pts_us,
                                       SourceId source) const {
    if (pts_us == kNoPts) return std::nullopt;
    const std::scoped_lock lock(mutex_);
    if (generation_ != generation) return std::nullopt;
    for (std::size_t k = 1; k <= effects_.size(); ++k) {
      const auto& seen = effects_[(next_effect_ + effects_.size() - k) % effects_.size()];
      if (seen.pts_us == pts_us && seen.epoch == epoch && seen.source == source) return seen;
    }
    return std::nullopt;
  }

 private:
  void clear_locked() {
    state_ = {};
    effects_ = {};
    next_effect_ = 0;
  }
  mutable std::mutex mutex_;
  std::optional<std::uint32_t> generation_;
  SourceGradeState state_;
  std::array<EffectSummary, 64> effects_{};
  std::size_t next_effect_ = 0;
};

// La source gradée : son époque, son pts (le journal de fin dit où voir le masque), et la note des éclats sur
// les seuls effets de sa paire (EffectBook::for_source) ; rien sans carte, sans --scene-map ou avec
// --no-effect-highlights.
struct GradedSource {
  std::uint32_t epoch = 0;
  std::int64_t pts_us = kNoPts;
  SourceId id;
  std::optional<EffectNote> effects;
  // Clé synthétique intermédiaire (GMFSS hybride) : pas une source, pas une mise à jour de l'historique
  // du grade source. Une éventuelle preuve de sa vraie paire ne vaut que pour cette fraction.
  std::optional<float> synthetic_fraction;
};

class SourceGrader {
 public:
  SourceGrader() = default;
  SourceGrader(const SourceGrader&) = delete;
  SourceGrader& operator=(const SourceGrader&) = delete;
  SourceGrader(SourceGrader&&) = delete;
  SourceGrader& operator=(SourceGrader&&) = delete;
  virtual ~SourceGrader() = default;
  // rgb (RGB planaire de la taille des slots du ring, la sortie de SPAN) gradé sur place, sur la voie
  // courante du backend. Vrai : gradé ; faux : rien à grader maintenant, l'image reste telle quelle et
  // l'écran la gradera. Refus récupérable : le RGB est prouvé intact et l'écran peut reprendre ; un refus
  // non récupérable (ou DeviceLost) interdit de publier ce tampon. En particulier read_ring peut échouer
  // après l'écriture enfilée ; seules ses erreurs FormatUnsupported sont avant toute mutation (contrats
  // actuels du défaut KernelOps, de Vulkan et de TensorRT). debanded : la source a été débandée avant SPAN
  // (KernelOps::deband), libplacebo ne la débande plus. source : l'époque et le masque des effets de l'image.
  virtual std::expected<bool, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb, bool debanded,
                                             const GradedSource& source) = 0;
};

}  // namespace kirari::app::play
