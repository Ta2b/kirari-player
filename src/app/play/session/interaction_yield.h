// L'interaction d'abord : quand la lecture sature le GPU, la fenêtre et le menu ne doivent pas en pâtir.
// Pendant un redimensionnement ou une bascule en plein écran (la taille a changé il y a moins de
// kResizeYieldUs), et menu ouvert alors que la lecture manquait des images à son ouverture, l'interpolation
// se suspend : SPAN et le son continuent, l'image reste juste, et le GPU rendu sert l'interface. Elle reprend
// à la fin du redimensionnement ou à la fermeture du menu (le même chemin que la fenêtre cachée, P4.2). Pur.
#pragma once

#include <cstdint>

namespace kirari::app::play {

inline constexpr std::int64_t kResizeYieldUs = 500'000;       // après le dernier changement de taille
inline constexpr std::int64_t kStruggleRecentUs = 2'000'000;  // une image manquée depuis : la lecture peine

class InteractionYield {
 public:
  // Un tour : la taille de la fenêtre, le menu, et le total des images manquées (FrameStats::missing).
  // Rend vrai quand l'interpolation doit se suspendre.
  bool tick(std::int64_t now_us, int width, int height, bool menu_open, std::int64_t missing) {
    if (missing > missing_) missed_at_ = now_us;
    missing_ = missing;
    if (width != width_ || height != height_) {
      if (width_ != 0 || height_ != 0) resized_at_ = now_us;
      width_ = width;
      height_ = height;
    }
    const bool struggling = missed_at_ != 0 && now_us - missed_at_ < kStruggleRecentUs;
    if (menu_open && !menu_open_)
      menu_latched_ = struggling;  // décidé à l'ouverture, tenu jusqu'à la fermeture
    if (!menu_open) menu_latched_ = false;
    menu_open_ = menu_open;
    const bool resizing = resized_at_ != 0 && now_us - resized_at_ < kResizeYieldUs;
    return resizing || menu_latched_;
  }

 private:
  int width_ = 0;
  int height_ = 0;
  std::int64_t resized_at_ = 0;
  std::int64_t missing_ = 0;
  std::int64_t missed_at_ = 0;
  bool menu_open_ = false;
  bool menu_latched_ = false;
};

}  // namespace kirari::app::play
