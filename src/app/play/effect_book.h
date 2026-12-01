// Éclats HDR sur les seuls effets (render/effect_mask.h) : la carte de la scène de chaque paire (PairFacts::
// scene, kernels/spec/scene_flow.h), réduite par gpu à ce que le masque lit, notée ici avec l'intervalle de
// pts de la paire, puis lue par main à la présentation de chaque image (Session::show_request), comme les
// notes de pair_marks.h ; avec le grade avant le warp (source_grade.h), lue aussi par gpu pour chaque
// source gradée (EffectBook::for_source). Sans carte (cartes autres que NVIDIA, NVOF refusé), pas de
// nouveau supplément. Une coupe connue peut néanmoins écrire une note vide, et une source répétée
// conserver sa preuve. Avec --no-effect-highlights, le grade local reste seul.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>

#include "core/frame.h"
#include "core/ring.h"
#include "kernels/spec/scene_flow.h"
#include "render/effect_mask.h"

namespace kirari::app::play {

// Ce que le masque lit d'une carte : une valeur d'effet par tuile, les drapeaux de la paire, et la part de
// l'image que couvre la grille (work_width × work_height : l'image de travail de la carte).
//  - Éclaircie prouvée de la source b (après caméra, sans historique) : 1 dans la couche des effets sûrs
//    (EffectTiles::sure : la porte plus large, la montée plus haute) ;
//  - Partout : la marge entière (1). Aucune classe de la carte ne sépare une lumière d'une surface : une
//    bougie immobile sortait en décor, puis en dessin (son contour net sur le noir), et perdait 60 % de sa
//    montée. Aucun éclat ne se perd en HDR.
// Une coupe ne donne aucune tuile (le masque repart du neutre) ; un fondu n'autorise aucun supplément.
render::EffectTiles effect_tiles_of(const kernels::SceneMotion& scene, int work_width, int work_height,
                                    std::int64_t span_us, bool cut,
                                    std::span<const std::uint8_t> current_brightening = {});

// Sans carte, aucune note ; une coupe remet le masque à zéro et une même SourceId le préserve,
// même sans grille. La coupe et le fondu priment sur la tenue.
std::optional<render::EffectTiles> effect_tiles_for_pair(
    const kernels::SceneMotion* scene, int work_width, int work_height, std::int64_t span_us, bool cut,
    std::span<const std::uint8_t> current_brightening = {}, bool same_source = false);

struct EffectNote {
  std::uint32_t epoch = 0;
  std::int64_t from_us = 0;  // pts de a
  std::int64_t to_us = 0;    // pts de b
  SourceId left;             // identité exacte de a et b, pour les images synthétiques à l'écran
  SourceId right;
  std::shared_ptr<const render::EffectTiles> tiles;
};

// La note pourrait modifier le grade local de cette source. Un tampon déjà gradé ne doit pas laisser
// ce supplément sur un autre dessin, même si sa luma est jugée tenue pour la reprise SPAN.
bool effect_can_boost(const std::optional<EffectNote>& note);

// Les dernières paires, écrites par gpu et lues par main à chaque présentation (verrou court).
class EffectBook {
 public:
  // Assez pour l'avance de gpu sur l'écran (anneau et images en vol), comme PairMarks.
  static constexpr std::size_t kKept = 64;
  void add(EffectNote note);
  // La note de la paire à cet instant ; le follower vérifie les IDs réels et limite le guide à la
  // fraction d'une synthèse. Jamais au-delà de b.
  std::optional<EffectNote> at(std::uint32_t epoch, std::int64_t pts_us) const;
  // Le grade avant le warp : uniquement la note de la source au PTS exact dans son époque.
  std::optional<EffectNote> for_source(std::uint32_t epoch, std::int64_t pts_us,
                                       std::optional<SourceId> source_id = std::nullopt) const;
  void clear();

 private:
  mutable std::mutex mutex_;
  std::array<EffectNote, kKept> notes_{};
  std::size_t count_ = 0;
  std::size_t next_ = 0;
};

// L'état du masque d'une image : posé ou non, la part de la marge retenue (la moyenne de 1 − masque) et la
// part des tuiles en effet sûr (la couche des effets sûrs au-dessus de 0,5), de 0 à 1 ; pts_us : l'image
// (kNoPts : inconnue), posé par l'appelant.
struct EffectSummary {
  bool on = false;
  int cols = 0;
  int rows = 0;
  double held = 0.0;
  double sure = 0.0;
  std::int64_t pts_us = kNoPts;
  std::uint32_t epoch = 0;
  SourceId source;
};
EffectSummary effect_summary(const render::EffectMask& mask, bool on);

// Ce que le masque a fait sur une lecture, pour le journal de fin (placebo_grade.cpp, effect_tally_line) :
// qu'il agit, et où le voir à l'œil. Un moment marqué est une image où une part au moins de kTallyEffectShare
// des tuiles est un effet sûr (la couche des effets sûrs au-dessus de 0,5) ; son score est cette part : là,
// les éclats montent plus haut et la porte est plus large, l'écart avec --no-effect-highlights se voit. Les
// trois meilleurs sont gardés, à 10 s l'un de l'autre au moins, avec la part de la marge retenue ailleurs
// (la moyenne de 1 − masque).
class EffectTally {
 public:
  static constexpr double kTallyEffectShare = 0.02;
  static constexpr std::int64_t kTallySpacingUs = 10'000'000;
  struct Moment {
    std::int64_t pts_us = 0;
    double effect = 0.0;  // la part des tuiles en effet sûr, de 0 à 1 (le score)
    double held = 0.0;    // la part retenue, de 0 à 1
  };
  // Une image gradée (pts_us, kNoPts : inconnu) : avec une note de la carte ou non, le masque posé ou non.
  void count(bool noted, bool on, const render::EffectMask& mask, std::int64_t pts_us);
  std::uint64_t images() const { return images_; }
  std::uint64_t noted() const { return noted_; }
  std::uint64_t masked() const { return masked_; }
  // La part retenue moyenne des images masquées, de 0 à 1.
  double held() const { return masked_ > 0 ? held_sum_ / static_cast<double>(masked_) : 0.0; }
  // Les moments marqués, du plus fort au plus faible (effect > 0).
  const std::array<Moment, 3>& moments() const { return moments_; }

 private:
  void keep(Moment moment);
  std::uint64_t images_ = 0;
  std::uint64_t noted_ = 0;
  std::uint64_t masked_ = 0;
  double held_sum_ = 0.0;
  std::array<Moment, 3> moments_{};
};

// Le masque lissé de l'écran (main, show), ou du grade avant le warp (gpu, source), nourri une fois par
// paire. Une image sans note (pas de carte, pas encore relue, autre époque) fait revenir le masque vers le
// neutre.
class EffectFollower {
 public:
  // L'image montrée (pts_us, kNoPts : inconnu) et la note de sa paire. Sa propre époque fait foi,
  // même sans note. Vrai si le masque a changé.
  bool show(const std::optional<EffectNote>& note, std::int64_t pts_us,
            std::optional<std::uint32_t> frame_epoch = std::nullopt, const RingFrame* frame = nullptr);
  // Une source gradée avant le warp, de l'époque epoch, et la note de EffectBook::for_source. Une autre
  // époque remet le masque à zéro ; sans note, le guide disparaît immédiatement. Vrai si le masque a changé.
  bool source(std::uint32_t epoch, std::int64_t pts_us, const std::optional<EffectNote>& note);
  void reset();
  const render::EffectMask& mask() const { return mask_; }

 private:
  render::EffectMask mask_;
  std::optional<std::uint32_t> epoch_;
  std::int64_t from_us_ = 0;
  std::int64_t to_us_ = 0;
  SourceId left_;
  SourceId right_;
  bool seen_ = false;
  float last_fraction_ = 0.0F;
  std::optional<std::int64_t> last_pts_;  // la dernière image effectivement suivie
  std::optional<RingFrame> last_frame_;   // identité du slot et de la vraie paire présentée
};

}  // namespace kirari::app::play
