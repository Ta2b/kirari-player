// Le geste des boutons de la barre de lecture : chaque bouton rond garde un survol et un appui à ressort
// (motion.h : Spring), d'où l'icône tire sa taille, son disque de survol et ses mouvements propres (la roue
// qui tourne, les équerres du plein écran qui s'écartent, les ondes du volume). Un ressort un peu sous-amorti
// donne le petit rebond qui fait « vivant » ; l'appui, plus raide, rebondit au relâcher. Clé : l'identifiant
// ImGui du bouton, stable d'une image à l'autre.
#pragma once

#include <cstdint>
#include <limits>
#include <unordered_map>

#include "app/play/ui/motion.h"

namespace kirari::app::play {

struct ButtonMotion {
  Spring hover;   // 0 au repos, 1 survolé
  Spring press;   // 0 relâché, 1 enfoncé
  Spring toggle;  // un état qui bascule, pour le bouton qui en a un (le volume coupé)
  std::int64_t clicked_us = std::numeric_limits<std::int64_t>::min() / 2;
  bool hovered = false;
  bool entered = false;  // le pointeur vient d'entrer, à ce tour
  bool clicked = false;  // cliqué à ce tour

  // L'icône un peu plus grande au survol, plus petite à l'appui : un facteur autour de 1, le même pour toutes
  // les icônes, assez pour se voir sans déborder du disque de survol.
  float swell() const { return 1.0F + 0.08F * hover.value - 0.12F * press.value; }

  // Une rotation propre (roue, globe), en radians : by de plus, en duration_us, sur la courbe d'élan
  // (motion.h : ease_swing) qui part doucement, accélère fort et s'amortit. Un tour lancé en route repart
  // d'où en est le bouton et s'ajoute à ce qui restait.
  void spin(float by, std::int64_t duration_us, std::int64_t now_us);
  float turn(std::int64_t now_us) const;

 private:
  float turn_from_ = 0.0F;
  float turn_to_ = 0.0F;
  std::int64_t turn_start_us_ = 0;
  std::int64_t turn_us_ = 0;
};

class ButtonMotions {
 public:
  // Le tour de dessin du bouton id : ses ressorts suivent le survol et l'appui, dt en secondes.
  ButtonMotion& follow(unsigned id, bool hovered, bool held, bool clicked, float dt, std::int64_t now_us);

 private:
  std::unordered_map<unsigned, ButtonMotion> buttons_;
};

}  // namespace kirari::app::play
