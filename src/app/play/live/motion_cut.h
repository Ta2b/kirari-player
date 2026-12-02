// « Couper l'interpolation si la carte ne suit pas » (PlaySettings::auto_off). Pur : le lecteur donne des
// instants (µs, horloge hôte) et les compteurs du fil du GPU, jamais d'horloge lue ici.
//
// En mode Rapide, RIFE en retard laisse déjà l'image d'origine à l'écran : l'écart de service ne laisse à la
// paire que sa source (core/free_grid.h, paire affamée), et l'image interpolée revient dès que RIFE suit de
// nouveau. Ce que la lecture ne doit pas faire, c'est garder RIFE en route quand il ne produit plus rien : la
// carte travaille pour rien et SPAN en pâtit. MotionWatch le voit : quand RIFE ne produit plus au moins une
// image interpolée par paire de la source pendant kCutWindows secondes de suite, l'interpolation est à
// couper.
//
// - Le seuil suit la cadence de la source : une paire due par paire de sources qui bouge. Une coupe de scène
//   ou un dessin tenu ne s'interpolent pas à dessein ; ils ne sont pas dus (UpscaleStage::count_free).
// - Les seeks, (re)chargements, pauses et fenêtres cachées ne comptent pas : ni retard ni rattrapage, et
//   kSettleUs de plus après eux, le temps que la file se remplisse et que les moteurs repartent.
// - Une seconde trop pauvre en paires dues (moins de kMinOwed, un plan presque fixe) ne compte pas non plus.
//
// La coupure vaut pour la chaîne ouverte seulement (MotionGuard, une par run_chain) : la vidéo suivante,
// « Réessayer » ou un autre choix d'interpolation dans les réglages la rendent. Rien n'est verrouillé.
#pragma once

#include <optional>

#include "app/play/settings/settings.h"
#include "chain/run/motion_tally.h"

namespace kirari::app::play {

// Ce qui, dans les réglages, décide de l'interpolation en lecture : la coupure tient tant qu'il ne change
// pas.
struct InterpolationChoice {
  int rife_factor = 0;
  int rife_factor_den = 1;
  int auto_cap = 0;
  bool rife_auto = false;
  bool auto_off = false;
  bool keep_poses = false;
  bool strong_middle = false;
  friend bool operator==(const InterpolationChoice&, const InterpolationChoice&) = default;
};

inline InterpolationChoice interpolation_choice(const PlaySettings& s) {
  return {.rife_factor = s.rife_factor,
          .rife_factor_den = s.rife_factor_den,
          .auto_cap = s.auto_cap,
          .rife_auto = s.rife_auto,
          .auto_off = s.auto_off,
          .keep_poses = poses_kept(s),
          .strong_middle = poses_kept(s) && s.strong_middle};
}

struct Chain;

// La garde de run_chain (motion_cut.cpp) : MotionWatch sur les compteurs de la chaîne, la coupure et son
// retour.
class MotionGuard {
 public:
  // Vrai tant que l'interpolation est coupée ; un autre choix d'interpolation dans les réglages la rend
  // (le multiplicateur de la chaîne revient alors à celui des réglages). Appelé par apply_auto.
  bool held(Chain& chain);
  // Un tour de la boucle qui relit l'écran. `room_hz` : la cadence que l'écran (ou le plafond choisi)
  // permet ; sous deux fois la source, aucune image interpolée ne peut tenir à chaque paire et rien ne se
  // compte. Vrai quand l'interpolation vient d'être coupée : à run_chain de rappeler apply_auto.
  bool watch(Chain& chain, double room_hz, double source_fps, std::int64_t now_us);

 private:
  // GMFSS qui ne tient pas la cadence (gmfss_watch_) : un message par vidéo, le choix gardé.
  void watch_gmfss(Chain& chain, bool counting, std::int64_t now_us);
  MotionWatch watch_;
  std::optional<InterpolationChoice> cut_;
  MotionWatch gmfss_watch_;
  bool gmfss_told_ = false;
};

}  // namespace kirari::app::play
