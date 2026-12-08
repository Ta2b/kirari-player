// Les animations de l'interface : apparitions et disparitions, transitions qui suivent la souris, et le
// réglage « Réduire les animations » qui les rend instantanées. Les courbes et durées suivent le système de
// mouvement de Material 3 (m3.material.io/styles/motion) : « emphasized » pour ce qui entre et sort (départ
// vif, longue arrivée amortie ; l'inverse pour sortir), des durées de 150 à 500 ms selon la distance. Elles
// ne demandent des images que pendant leur course (moving) : à l'arrêt, l'interface ne se recompose pas plus
// qu'avant.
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

// --- Courbes ---

// Une courbe de Bézier cubique (0, 0), (x1, y1), (x2, y2), (1, 1), comme cubic-bezier() en CSS : la
// progression à l'instant t, t borné à [0, 1].
float cubic_bezier(float x1, float y1, float x2, float y2, float t);
// Material 3 : entrer (emphasized decelerate), sortir (emphasized accelerate), aller d'un état à l'autre
// à l'écran (standard), et un geste ample qui part lentement, accélère fort et s'amortit (in-out marqué).
float ease_enter(float t);
float ease_exit(float t);
float ease_standard(float t);
float ease_swing(float t);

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

// Une valeur qui suit sa cible comme un ressort amorti (raideur, amortissement) : un léger dépassement
// quand damping < 1, ce qui donne du corps à un survol ou à un appui. Vitesse gardée d'une image à l'autre.
struct Spring {
  float value = 0.0F;
  float velocity = 0.0F;
  // Un pas de dt secondes vers target ; note_motion tant qu'il n'est pas arrivé.
  float step(float target, float dt, float stiffness = 260.0F, float damping = 0.8F);
};

// Un geste minuté (un tour de roue au clic) : de 0 à 1 en duration_us sur curve, depuis start.
float tween(std::int64_t start_us, std::int64_t duration_us, std::int64_t now_us, float (*curve)(float));

// Un élément qui paraît et disparaît : amount va de 0 (caché) à 1 (montré), en in_us sur ease_enter et en
// out_us sur ease_exit, et repart d'où il en était si le souhait change en route.
class Appear {
 public:
  explicit Appear(std::int64_t duration_us = kAppearUs) : Appear(duration_us, duration_us) {}
  Appear(std::int64_t in_us, std::int64_t out_us) : in_us_(in_us), out_us_(out_us) {}
  void follow(bool wanted, std::int64_t now_us);
  float amount(std::int64_t now_us) const;
  bool moving(std::int64_t now_us) const;
  bool wanted() const { return wanted_; }
  // Repart de zéro : une nouvelle apparition, même si l'élément était déjà montré (changement de page).
  void restart(std::int64_t now_us);

 private:
  std::int64_t duration() const { return wanted_ ? in_us_ : out_us_; }

  std::int64_t in_us_;
  std::int64_t out_us_;
  bool wanted_ = false;
  float from_ = 0.0F;
  std::int64_t changed_us_ = 0;
};

}  // namespace kirari::app::play
