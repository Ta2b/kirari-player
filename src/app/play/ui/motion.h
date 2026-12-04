// Les animations de l'interface : apparitions et disparitions courtes, amorties en fin de course, et
// le réglage « Réduire les animations » qui les rend instantanées. Elles ne demandent des images que pendant
// leur course (moving) : à l'arrêt, l'interface ne se recompose pas plus qu'avant.
#pragma once

#include <cstdint>

namespace kirari::app::play {

// Apparition et disparition : 150 à 250 ms (CHANTIER.md). 180 ms et une cubique faisaient 70 % du chemin en
// 60 ms, une coupure à l'œil : 240 ms et une courbe plus douce.
inline constexpr std::int64_t kAppearUs = 240'000;

// « Réduire les animations » (PlaySettings::reduce_motion) : posé par l'interface, lu par chaque animation.
// Le fil de l'interface seul l'écrit et le lit.
void set_reduced_motion(bool reduced);
bool reduced_motion();

// L'horloge des animations sans horloge de lecture (le menu, ouvert aussi sur l'accueil) : monotone, en µs.
std::int64_t ui_now_us();

// Doux au départ comme à l'arrivée, un peu plus vif au départ (smoothstep penché) ; t borné à [0, 1].
float ease_out(float t);

// Les transitions au fil des images (un survol qui s'allume, le surlignage qui glisse d'une catégorie à
// l'autre) : tant qu'une n'est pas arrivée, elle le note ; la boucle redessine alors dans kUiFrameUs
// (PlayerUi::animating), au lieu d'attendre la prochaine image de la vidéo. begin_motion_frame : au début de
// chaque image de l'interface.
void begin_motion_frame();
void note_motion();
bool motion_noted();
// value rapproché de target, en exponentielle (rate par seconde : 14, 90 % du chemin en 160 ms) ; pile sur
// target une fois assez près, et tout de suite avec « Réduire les animations ».
float approach(float value, float target, float dt, float rate = 14.0F);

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
