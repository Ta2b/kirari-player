// Mesures de la présentation pour l'OSD et le rapport : temps par image (écart entre deux
// présentations d'images neuves), temps de composition, images sautées, et la fluidité vue de
// l'écran : images neuves par seconde, images manquées, retard sur l'horloge.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "app/play/session/tally.h"
#include "core/frame.h"

namespace kirari::app::play {

// Fenêtre glissante de durées, en microsecondes, sans allocation après construction.
class Window {
 public:
  static constexpr std::size_t kSize = 240;  // 10 s à 24 im/s
  void add(std::int64_t us);
  std::size_t count() const { return count_; }
  std::int64_t latest() const { return count_ == 0 ? 0 : values_[(next_ + kSize - 1) % kSize]; }
  // La i-ème valeur en partant de la plus récente (0), pour le graphe de l'OSD ; i < count().
  std::int64_t back(std::size_t i) const { return values_[(next_ + kSize - 1 - i % kSize) % kSize]; }
  std::int64_t median() const;
  std::int64_t percentile(int percent) const;  // 0 à 100
  double stddev() const;
  double mean() const;

 private:
  std::array<std::int64_t, kSize> values_{};
  std::size_t next_ = 0;
  std::size_t count_ = 0;
  // P4.12 : la copie triée, refaite au premier percentile après un add() ; la médiane et les centiles d'un
  // même tour la lisent sans trier de nouveau.
  mutable std::array<std::int64_t, kSize> sorted_{};
  mutable bool sorted_valid_ = false;
};

struct FrameStats {
  std::int64_t presents = 0;    // présentations, redessins compris
  std::int64_t new_frames = 0;  // images neuves montrées
  std::int64_t dropped = 0;     // images arrivées trop tard, jamais montrées
  // dont déjà écrites à un tour d'avant : perdues par l'affichage, pas par le GPU (cadence_watch.h)
  std::int64_t dropped_ready = 0;
  std::int64_t stale = 0;          // images d'une époque passée (seek), jetées
  std::int64_t subtitle_gaps = 0;  // présentations sans sous-titres alors que des réponses attendaient
  Window frame_interval;           // entre deux images neuves
  Window present_interval;         // entre deux présentations : des multiples de la période en FIFO
  Window render;                   // composition et soumission
  std::int64_t last_new_present_us = 0;
  std::int64_t last_present_us = 0;
  // Images attendues jamais montrées, d'après l'écart des pts de deux images neuves : sautées à la
  // présentation, ou jamais produites (paire non interpolée, GPU en retard). Ce que « dropped »
  // ne voit pas quand le GPU suit de justesse : la file reste vide et l'écran garde l'image.
  std::int64_t missing = 0;
  // Instants laissés sans image à dessein (coupes de scène, dessins tenus) : pas des manques.
  std::int64_t uninterpolated = 0;
  // Le mouvement seul : les images neuves dont l'écart de pts ne finit pas une paire laissée à dessein, et la
  // somme de ces écarts. En mode Rapide, un dessin tenu est planifié (aucun instant manqué) : sans ce compte,
  // la cadence moyenne mêle l'image qui ne change pas à celle que le GPU n'a pas su faire.
  std::int64_t moving_frames = 0;
  std::int64_t moving_us = 0;
  Window lag;  // retard des images neuves sur l'horloge à leur présentation, ≥ 0
  // Les mêmes mesures sur toute la lecture, pour le banc et le bilan de fin : les Window ne voient que les
  // 240 dernières valeurs.
  Tally all_interval;
  Tally all_render;
  Tally all_lag;
  // Délai d'un changement de l'interface (souris, menu, clavier) jusqu'à sa présentation (overlay_hold.h).
  Window ui_wait;
  // Instants tenus par seconde, relu chaque seconde : les images neuves, plus les instants laissés sans image
  // à dessein (dessin tenu, coupe), que l'écran couvre en gardant l'image. Sans eux, une scène aux dessins
  // tenus affichait 5 à 7 i/s sans rien perdre. Un instant que le GPU n'a pas su faire n'y entre pas.
  double shown_fps = 0.0;
  std::int64_t last_new_pts_us = kNoPts;  // pts de la dernière image neuve ; kNoPts après un seek
  std::int64_t fps_since_us = 0;
  std::int64_t fps_frames = 0;
  std::int64_t fps_held = 0;  // instants laissés à dessein depuis fps_since_us (paced)
  // En pause : les présentations (interface, pas à pas) ne comptent ni dans les i/s ni dans les écarts entre
  // images neuves ; sans lui, la reprise mêlait la durée de la pause à la cadence.
  bool held = false;

  // Une présentation : render_us de composition, present_us instant hôte, fresh si
  // l'image est neuve ; period_us, la période de l'écran (0 : inconnue), borne le compteur.
  void presented(std::int64_t render_us, std::int64_t present_us, bool fresh, std::int64_t period_us = 0);
  // Une image neuve de pts pts_us présentée lag_us après son instant d'horloge ; period_us : la
  // période attendue entre deux images (0 : inconnue, rien n'est compté manquant). on_purpose :
  // la paire qui finit sur elle est restée sans interpolation à dessein (RingFrame::uninterpolated),
  // l'écart compte alors dans uninterpolated. planned_gap_us (mode Rapide, RingFrame::planned_gap_us) :
  // l'écart que le producteur a voulu depuis l'instant d'avant ; connu, il remplace la période, et seul un
  // instant planifié qui n'a pas paru (jeté en retard, sauté avant calcul) compte comme manqué.
  void paced(std::int64_t pts_us, std::int64_t lag_us, std::int64_t period_us, bool on_purpose = false,
             std::int64_t planned_gap_us = 0);
  // Le seek ou la reprise d'une nouvelle époque : l'écart de pts suivant n'est pas un manque, ni l'attente de
  // la première image un écart de cadence (restart_window).
  void restart_pacing();
  // La fenêtre des i/s et les écarts entre présentations repartent de la prochaine image : après une pause
  // ou un seek, le temps sans image n'est pas une lenteur.
  void restart_window();
  // La pause posée (held) ou levée ; levée, la fenêtre repart.
  void hold(bool on);
};

// « 41,7 ms » : millisecondes à une décimale, virgule française.
std::string format_ms(std::int64_t us);
// « 59,9 » : images par seconde à une décimale, virgule française.
std::string format_fps(double fps);
// « 01:23:45.678 » : position média.
std::string format_position(std::int64_t us);

}  // namespace kirari::app::play
