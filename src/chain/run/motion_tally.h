// Les compteurs de l'interpolation du Rapide (LiveSettings::motion_tally) et leur lecture seconde par
// seconde (MotionWatch) : la règle de « Couper l'interpolation si la carte ne suit pas » (motion_cut.h, côté
// lecteur). Pur : le lecteur donne des instants (µs, horloge hôte) et les compteurs du fil du GPU, jamais
// d'horloge lue ici.
#pragma once

#include <cstdint>

namespace kirari::app::play {

// Les compteurs du fil du GPU (LiveSettings::motion_tally), cumulés depuis l'ouverture de la chaîne.
struct MotionTally {
  std::uint64_t owed = 0;      // paires du Rapide qui devaient porter au moins une image interpolée
  std::uint64_t made = 0;      // images interpolées planifiées par ces paires
  std::uint64_t restarts = 0;  // seeks, sauts d'époque, (re)chargements vus par le fil du GPU
};

class MotionWatch {
 public:
  static constexpr std::int64_t kWindowUs = 1'000'000;
  static constexpr int kCutWindows = 10;  // environ 10 s de suite
  static constexpr std::int64_t kSettleUs = 2'000'000;
  static constexpr std::uint64_t kMinOwed = 3;

  // Un relevé, à chaque tour de la boucle qui relit l'écran. `counting` : le Rapide tourne, la lecture
  // avance et la fenêtre se voit. Vrai au relevé qui complète la dernière seconde en retard : l'interpolation
  // est à couper.
  bool note(std::int64_t now_us, const MotionTally& tally, bool counting) {
    const MotionTally before = seen_;
    seen_ = tally;
    if (!started_ || !counting || tally.restarts != before.restarts) {
      started_ = true;
      settle(now_us);
      return false;
    }
    if (now_us < settled_until_us_) {
      open_window(now_us);
      return false;
    }
    owed_ += tally.owed - before.owed;
    made_ += tally.made - before.made;
    if (now_us - window_us_ < kWindowUs) return false;
    if (owed_ >= kMinOwed) behind_ = made_ < owed_ ? behind_ + 1 : 0;  // trop peu de paires : sans verdict
    open_window(now_us);
    return behind_ >= kCutWindows;
  }
  // Les secondes de suite où RIFE n'a pas tenu une image interpolée par paire.
  int behind() const { return behind_; }
  void reset() { *this = MotionWatch{}; }

 private:
  void settle(std::int64_t now_us) {
    settled_until_us_ = now_us + kSettleUs;
    open_window(now_us);
  }
  void open_window(std::int64_t now_us) {
    window_us_ = now_us;
    owed_ = 0;
    made_ = 0;
  }

  bool started_ = false;
  MotionTally seen_;
  std::int64_t window_us_ = 0;
  std::int64_t settled_until_us_ = 0;
  std::uint64_t owed_ = 0;
  std::uint64_t made_ = 0;
  int behind_ = 0;
};

}  // namespace kirari::app::play
