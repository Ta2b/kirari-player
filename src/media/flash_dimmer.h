// L'atténuation des flashs dangereux : pendant une séquence que media/flash_guard.h a marquée, toute l'image
// baisse du même gain, en baissant seulement, jusqu'à ce que sa luminance moyenne ne varie plus assez pour
// flasher. Le flash garde sa forme et ses traits, mais plus son contraste dans le temps. Un seul gain pour
// l'écran (docs/flashs.md) : un gain par case faisait des taches qui bougeaient, plus
// gênantes que le flash ; la détection juge d'ailleurs la moyenne de l'image, comme IRIS.
//
// Principe : le filtrage temporel adaptatif de l'UIT-R BT.1702-3 (Annexe 4) et la réduction d'Apple (Video
// Flashing Reduction, 2023 : la lumière ramenée vers une lumière d'adaptation lente), écrits ici sans en
// reprendre les constantes. Dans la séquence :
//   - D, le minimum de la luminance moyenne de l'image (celle de la source) sur ±kDimWindowUs ;
//   - A, la luminance permise : D + 10 cd/m², la moitié du seuil de flash_guard.h, pour une marge ; rien
//     quand D est au-dessus de 160 cd/m², où il n'y a pas de flash ;
//   - le gain : A / L quand l'image dépasse A, 1 sinon ; de même pour le rouge saturé (son échelle est sur
//     les codes encodés : le gain en lumière en est la puissance 2,4) ;
//   - l'intensité : 1 dans la séquence, une rampe de kDimLeadUs avant son début (connue d'avance par la
//     pré-analyse) et de kDimReleaseUs après sa fin.
//
// La pré-analyse voit la vidéo devant la lecture : elle rend chaque image kDimDelayUs après l'avoir lue,
// quand la séquence qui la touche est connue entière autour d'elle. L'analyse à l'ingestion n'a pas d'avance
// : son atténuation part de la détection et ne voit que le passé.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <iterator>
#include <optional>
#include <vector>

#include "media/flash_cells.h"
#include "media/flash_guard.h"

namespace kirari::media {

inline constexpr std::int64_t kDimWindowUs = 500'000;
inline constexpr std::int64_t kDimLeadUs = 150'000;
inline constexpr std::int64_t kDimReleaseUs = 500'000;
// Deux séquences à moins de deux secondes l'une de l'autre n'en font qu'une : l'image ne remonte pas entre
// deux rafales d'une même scène.
inline constexpr std::int64_t kDimJoinUs = 2'000'000;
// La règle la plus lente à conclure, la séquence longue (kFlashLongWindowUs), plus la rampe d'avant et une
// marge : ce que la pré-analyse garde en mémoire, quelques centaines de cases par image.
inline constexpr std::int64_t kDimDelayUs = kFlashLongWindowUs + kDimLeadUs + 150'000;
inline constexpr double kDimMarginNits = 10.0;
inline constexpr double kDimMarginRed = 10.0;
inline constexpr float kDimFloor = 0.02F;  // jamais tout à fait noir

// Les gains d'une image : w × h cases, ligne par ligne, de kDimFloor à 1 ; une seule case, tout l'écran,
// depuis le gain unique (le hook de l'écran et le cache gardent la grille).
struct FlashDim {
  std::int64_t pts_us = 0;
  int w = 0;
  int h = 0;
  std::vector<float> gains;
  friend bool operator==(const FlashDim&, const FlashDim&) = default;
};

// Les gains de deux images voisines réunis : le plus bas de chaque case (une image intermédiaire).
FlashDim darker(const FlashDim& a, const FlashDim& b);

// Deux images sources atténuées qui se suivent : moins de 100 ms d'écart (24 i/s, et l'anime en deux).
inline constexpr std::int64_t kDimPairUs = 100'000;

// Les gains de l'image montrée à pts_us, parmi des gains triés par pts : ceux de la source à cet instant, ou,
// entre deux images sources atténuées qui se suivent, le plus bas des deux. Rien hors atténuation : une image
// entre une source atténuée et une qui ne l'est pas est au bord d'une rampe, où le gain est déjà près de 1.
template <typename Range>
std::optional<FlashDim> dim_in(const Range& dims, std::int64_t pts_us) {
  const auto after = std::ranges::upper_bound(dims, pts_us, {}, &FlashDim::pts_us);
  if (after == std::ranges::begin(dims)) return std::nullopt;
  const FlashDim& before = *std::prev(after);
  if (before.pts_us == pts_us) return before;
  if (after == std::ranges::end(dims) || after->pts_us - before.pts_us > kDimPairUs) return std::nullopt;
  return darker(before, *after);
}

class FlashDimmer {
 public:
  // delay_us : kDimDelayUs pour la pré-analyse, 0 pour l'analyse à l'ingestion.
  explicit FlashDimmer(std::int64_t delay_us = kDimDelayUs) : delay_us_(delay_us) {}

  // L'image source à pts_us, et la séquence dangereuse que le limiteur vient de marquer, s'il en a une.
  void push(std::int64_t pts_us, const FlashCells& cells, std::optional<std::int64_t> danger_from,
            std::int64_t danger_until);
  // Les images rendues depuis la dernière fois, avec au moins un gain sous 1.
  std::vector<FlashDim> take();
  // Rend tout ce qui attend (fin de la vidéo, saut).
  void finish();
  void reset();

 private:
  struct Frame {
    std::int64_t pts_us = 0;
    FlashCells cells;
    bool done = false;
  };
  struct Span {
    std::int64_t from_us = 0;
    std::int64_t until_us = 0;
  };

  double strength(std::int64_t pts_us) const;
  void render(const Frame& frame);
  void settle(std::int64_t newest_us, bool all);

  std::int64_t delay_us_;
  std::deque<Frame> frames_;
  std::vector<Span> spans_;
  std::vector<FlashDim> out_;
  // Le plafond de la séquence en cours (cd/m², rouge) : il ne fait que baisser jusqu'à sa fin, pour que
  // l'image ne remonte pas au milieu des flashs ; aucun hors séquence.
  std::optional<double> ceiling_;
  std::optional<double> red_ceiling_;
};

}  // namespace kirari::media
