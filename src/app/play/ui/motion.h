// Les animations de l'interface (lot 8) : apparitions et disparitions courtes, amorties en fin de course, et
// le réglage « Réduire les animations » qui les rend instantanées. Elles ne demandent des images que pendant
// leur course (moving) : à l'arrêt, l'interface ne se recompose pas plus qu'avant.
#pragma once

#include <cstdint>

namespace kirari::app::play {

inline constexpr std::int64_t kAppearUs = 180'000;  // apparition et disparition : 150 à 250 ms (CHANTIER.md)

// « Réduire les animations » (PlaySettings::reduce_motion) : posé par l'interface, lu par chaque animation.
// Le fil de l'interface seul l'écrit et le lit.
void set_reduced_motion(bool reduced);
bool reduced_motion();

// L'horloge des animations sans horloge de lecture (le menu, ouvert aussi sur l'accueil) : monotone, en µs.
std::int64_t ui_now_us();

// Rapide au départ, doux à l'arrivée (cubique) ; t borné à [0, 1].
float ease_out(float t);

// Un élément qui paraît et disparaît : amount va de 0 (caché) à 1 (montré) en duration_us, et repart d'où il
// en était si le souhait change en route.
class Appear {
 public:
  explicit Appear(std::int64_t duration_us = kAppearUs) : duration_us_(duration_us) {}
  void follow(bool wanted, std::int64_t now_us);
  float amount(std::int64_t now_us) const;
  bool moving(std::int64_t now_us) const;
  bool wanted() const { return wanted_; }
  // Repart de zéro : une nouvelle apparition, même si l'élément était déjà montré (changement de page).
  void restart(std::int64_t now_us);

 private:
  std::int64_t duration_us_;
  bool wanted_ = false;
  float from_ = 0.0F;
  std::int64_t changed_us_ = 0;
};

}  // namespace kirari::app::play
