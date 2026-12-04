// Le bouton « Skip opening » pendant un générique (credits_skip_target), comme Netflix : il paraît seul
// kOfferUs au début du générique, puis revient avec la barre. Avec le passage automatique
// (PlaySettings::auto_skip), il se remplit pendant le délai choisi, compté en temps de lecture (la pause
// l'arrête), puis le générique est passé ; Échap annule ce passage-là. Un générique déjà passé seul ne l'est
// pas une seconde fois si l'on revient dedans : on a voulu le voir.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {

struct SkipChoice {
  bool button = true;      // PlaySettings::skip_button
  bool automatic = false;  // PlaySettings::auto_skip
  int delay_s = 3;         // PlaySettings::auto_skip_delay_s
};

class SkipOffer {
 public:
  static constexpr std::int64_t kOfferUs = 8'000'000;
  static constexpr std::int64_t kFadeUs = 300'000;

  // Une image : suit le générique où l'on est, pousse SkipCredits quand le délai est écoulé. bar_shown : la
  // barre est visible. Vrai quand le bouton demande une image (il s'anime, barre cachée).
  bool follow(std::int64_t now_us, const ControlsView& view, const SkipChoice& choice, bool bar_shown,
              std::vector<Input>& actions);
  // Échap : annule le passage automatique en cours ; vrai s'il y en avait un.
  bool cancel();
  // Une autre vidéo : ses génériques n'ont pas encore été passés.
  void forget();

  bool visible() const { return visible_; }       // à l'écran : Entrée le presse
  float offer() const { return offer_; }          // 1 seul au début du générique, puis s'efface ; 0 sinon
  float countdown() const { return countdown_; }  // de 0 à 1 pendant le délai ; négatif sans passage auto

 private:
  std::optional<std::int64_t> key_;  // le début du générique offert
  std::int64_t since_us_ = 0;        // horloge de l'interface à son arrivée
  std::int64_t from_us_ = 0;         // position de lecture à son arrivée
  std::int64_t drawn_us_ = 0;
  bool cancelled_ = false;
  std::set<std::int64_t> skipped_;  // les génériques déjà passés seuls dans cette vidéo
  bool visible_ = false;
  float offer_ = 0.0F;
  float countdown_ = -1.0F;
};

}  // namespace kirari::app::play
