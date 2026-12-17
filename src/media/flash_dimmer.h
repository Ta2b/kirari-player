// L'atténuation des flashs dangereux : pendant une séquence que media/flash_guard.h a marquée, toute l'image
// baisse d'un même gain, tenu jusqu'au bout de la scène, comme les diffuseurs japonais baissent la lumière de
// tout un passage plutôt que d'image en image. Le flash garde sa forme et ses traits, mais plus son éclat.
// Un seul gain pour l'écran (docs/flash-limiter.md) : un gain par case faisait des taches qui bougeaient.
//
// Principe : le filtrage temporel adaptatif de l'UIT-R BT.1702-3 (Annexe 4) et la réduction d'Apple (Video
// Flashing Reduction, 2023), écrits ici sans en reprendre les constantes. Dans la séquence :
//   - G, le gain de la séquence : l'écart entre la plus sombre et la plus claire de ses images (luminance
//     moyenne de la source), vu sur toute l'avance de la pré-analyse, ramené à kDimStepNits, la moitié du
//     seuil d'IRIS ; jamais sous kDimSceneFloor. Il ne fait que baisser jusqu'à la fin de la séquence, en
//     kDimFallUs au plus vite quand la baisse vient d'une image encore loin devant ;
//   - un plafond par image au-dessus de G : le bas de la séquence fois G plus kDimStepNits, pour un flash
//     trop fort pour kDimSceneFloor ; de même pour le rouge saturé (en codes encodés : puissance 2,4) ;
//   - les bords : la séquence part de la coupe qui la précède de moins de kDimCutLeadUs, sinon d'une rampe
//     de kDimLeadUs ; elle tient jusqu'à la coupe qui la suit à moins de kDimSceneUs, sinon s'éteint en
//     kDimReleaseUs. Deux séquences à moins de kDimJoinUs n'en font qu'une.
//
// La pré-analyse voit la vidéo devant la lecture : elle rend chaque image kDimDelayUs après l'avoir lue.
// L'analyse à l'ingestion n'a pas d'avance : son atténuation part de la détection et ne voit que le passé.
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
inline constexpr std::int64_t kDimReleaseUs = 1'000'000;
inline constexpr std::int64_t kDimFallUs = 400'000;  // de 1 à kDimSceneFloor, au plus vite par avance
// L'image ne remonte pas entre deux rafales d'une même scène, ni avant la coupe qui la termine.
inline constexpr std::int64_t kDimJoinUs = 3'000'000;
inline constexpr std::int64_t kDimSceneUs = 4'000'000;
inline constexpr std::int64_t kDimCutLeadUs = 1'000'000;
// La règle la plus lente à conclure, la séquence longue (kFlashLongWindowUs), plus la rampe d'avant et une
// marge : ce que la pré-analyse garde en mémoire, quelques centaines de cases par image.
inline constexpr std::int64_t kDimDelayUs = kFlashLongWindowUs + kDimLeadUs + 150'000;
inline constexpr double kDimStepNits = 10.0;
inline constexpr double kDimRedStep = 10.0;
inline constexpr double kDimSceneFloor = 0.2;  // le gain de toute une scène
inline constexpr float kDimFloor = 0.02F;      // celui d'une image, jamais tout à fait noire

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
  // Une coupe à pts_us (la première image du plan suivant) : les bords d'une séquence s'y calent.
  void cut(std::int64_t pts_us);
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

  // Les bords de la séquence la plus proche de pts_us, calés sur les coupes.
  double strength(std::int64_t pts_us) const;
  bool inside(std::int64_t pts_us) const;
  // Le gain que demande la séquence, vu des images gardées à partir de from_us.
  double scene_gain(std::int64_t from_us, std::int64_t until_us) const;
  void render(const Frame& frame);
  void settle(std::int64_t newest_us, bool all);

  std::int64_t delay_us_;
  std::deque<Frame> frames_;
  std::vector<Span> spans_;
  std::vector<std::int64_t> cuts_;
  std::vector<FlashDim> out_;
  // La séquence en cours : son gain et ses bas (cd/m², rouge), qui ne font que baisser jusqu'à sa fin, pour
  // que l'image ne remonte pas au milieu des flashs ; rien hors séquence.
  struct Scene {
    double gain = 1.0;
    double low = 1e30;
    double red_low = 1e30;
    std::int64_t last_us = 0;
  };
  std::optional<Scene> scene_;
};

}  // namespace kirari::media
