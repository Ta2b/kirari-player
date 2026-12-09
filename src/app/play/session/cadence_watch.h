// La cadence haute (chantier 0.3 : 165 i/s sur un écran 165 Hz, docs/interpolation.md) : ce qui bride le mode
// Rapide quand le GPU suit. Mesure de référence (RTX 4070 Ti, QD-OLED 165 Hz VRR, RIFE 4.25 seul) : un
// plafond vers 107 i/s avec 3,8 ms de GPU par image créée, donc le calcul n'est pas la limite.
//
// - Pertes à l'écran contre pertes du GPU. Une image sautée à l'écran alors qu'elle était écrite avant
//   de devenir due n'est pas en retard (ReadySeen) : une plus récente est devenue due avant que main la
//   montre (tour de boucle trop long, acquisition qui attend l'écran, gigue de l'horloge à la fréquence même
//   de l'écran). Comptée comme une image que le GPU n'a pas livrée, elle élargirait l'écart du
//   mode Rapide (×1,12 par image, jusqu'à ×2) : à 165 Hz, quelques pertes d'affichage par seconde suffiraient
//   à tenir la contre-pression haute et la cadence vers 110 i/s. Elles sont donc comptées à part et laissées
//   hors de la contre-pression (--display-loss-pressure les y remet).
// - Le mode de présentation de la swapchain (--swap-mode) : FIFO reste le défaut ; mailbox, immediate et
//   relaxed (FIFO relâché) sont des essais à comparer en lecture. libplacebo retombe sur FIFO si la surface
//   ne l'offre pas, et le dit au journal.
// - La marge sous le maximum d'un écran VRR (--vrr-margin, 1 % par défaut).
// - Une ligne de fin de séance dit ce qui a borné la cadence : l'écran, le temps de service ou la
//   contre-pression.
// - La pause est une suspension comme une autre : à la reprise, le GPU revient de ses fréquences de repos et
//   l'anneau se remplit de nouveau. Journal d'une lecture réelle (RTX 4070 Ti, CUDA, TFix + SPAN + RIFE 4.25,
//   165 Hz) : après chaque reprise, pression ×1,6 à ×2,00, écart planifié de 22 à 157 ms et 6 à 36 i/s
//   planifiées pendant 5 à 15 s. La reprise relance la stabilisation du mode Rapide (FreeRate::settle) et la
//   traîne de kQuietTailUs.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/free_rate.h"

namespace kirari::app::play {

class LiveSettings;
struct FrameStats;

enum class SwapMode : std::uint8_t { Fifo, Mailbox, Immediate, Relaxed };

constexpr std::optional<SwapMode> parse_swap_mode(std::string_view text) {
  if (text == "fifo") return SwapMode::Fifo;
  if (text == "mailbox") return SwapMode::Mailbox;
  if (text == "immediate") return SwapMode::Immediate;
  if (text == "relaxed") return SwapMode::Relaxed;
  return std::nullopt;
}

constexpr std::string_view name(SwapMode mode) {
  switch (mode) {
    case SwapMode::Fifo:
      return "fifo";
    case SwapMode::Mailbox:
      return "mailbox";
    case SwapMode::Immediate:
      return "immediate";
    case SwapMode::Relaxed:
      return "relaxed";
  }
  return "fifo";
}

// L'heure où chaque image de l'anneau a été vue écrite (le veilleur de l'écran, sinon le tour de main qui l'a
// vue), pour les dernières images reçues. Une image sautée écrite avant de devenir due est une perte de
// l'affichage, même vue à ce tour seulement : un tour de main bloqué (acquisition, composition) ne la rend
// pas au GPU. Une image se reconnaît à sa génération d'anneau, son slot et sa valeur de sémaphore : un anneau
// recréé en cours de séance repart de valeurs déjà vues.
class ReadySeen {
 public:
  struct Key {
    std::uint32_t generation = 0;
    std::uint32_t slot = 0;
    std::uint64_t value = 0;
    friend bool operator==(const Key&, const Key&) = default;
  };
  void note(const Key& key, std::int64_t written_us);
  // Vrai si l'image était écrite à due_us ou avant.
  bool before(const Key& key, std::int64_t due_us) const;

 private:
  struct Entry {
    Key key;
    std::int64_t written_us = 0;
    bool used = false;
  };
  std::array<Entry, 32> entries_{};
  std::size_t next_ = 0;
};

// Les compteurs de FrameStats que la cadence lit.
struct LossCounts {
  std::int64_t missing = 0;        // trous dans les pts
  std::int64_t dropped = 0;        // sautées à la présentation
  std::int64_t dropped_ready = 0;  // dont écrites avant d'être dues : perdues par l'affichage
};

// Les pertes qui élargissent l'écart du mode Rapide, entre deux relevés (deltas). Une image sautée laisse
// aussi un trou dans les pts : celles de l'affichage s'ôtent des deux comptes, sauf si display_counts.
constexpr std::int64_t pressure_losses(const LossCounts& delta, bool display_counts) {
  const std::int64_t display = display_counts ? 0 : delta.dropped_ready;
  const std::int64_t missing = delta.missing - display;
  const std::int64_t dropped = delta.dropped - display;
  return std::max<std::int64_t>({missing, dropped, 0});
}

// Après une suspension de l'interpolation, le temps que les images d'avant la reprise sortent de l'anneau.
inline constexpr std::int64_t kQuietTailUs = 500'000;

struct CadenceOptions {
  SwapMode swap_mode = SwapMode::Fifo;
  bool display_loss_pressure = false;  // --display-loss-pressure : pertes de l'affichage comptées
  double vrr_margin_pct = 1.0;         // --vrr-margin
};

class CadenceWatch {
 public:
  explicit CadenceWatch(const CadenceOptions& options) : options_(options) {}

  // Les pertes du mode Rapide depuis le relevé précédent, à partir des totaux de FrameStats. counted faux :
  // l'interpolation était suspendue (fenêtre cachée, interface d'abord), les images qu'elle n'a pas faites ne
  // sont pas des pertes ; le relevé avance quand même.
  std::int64_t take_losses(const LossCounts& totals, bool counted = true);
  // Les pertes de ce relevé comptent-elles ? Non pendant une suspension (quiet), ni kQuietTailUs après.
  bool counted(bool quiet, std::int64_t now_us);
  // À chaque tour de la boucle de main : en pause, les pertes ne comptent pas ; à la reprise, ni elles ni le
  // temps de service ne comptent le temps que la chaîne reparte (LiveSettings::auto_settle).
  void follow_pause(bool paused, LiveSettings& live, std::int64_t now_us);
  // Un relevé du mode Rapide (active : le mode tourne), au rythme du sondage de l'écran.
  void sample(bool active, const core::FreeInfo& info, std::int64_t min_gap_us);
  // Le relevé de main : les pertes à donner au mode Rapide (LiveSettings::free_missed), puis sa cadence.
  void poll(LiveSettings& live, const FrameStats& shown, std::int64_t now_us);
  // Le mouvement seul, totaux de FrameStats (moving_frames, moving_us) : la cadence hors coupes et dessins
  // tenus, celle que la porte des 165 i/s juge.
  void motion(std::int64_t frames, std::int64_t pts_us) {
    moving_frames_ = frames;
    moving_us_ = pts_us;
  }
  // La ligne de fin de séance.
  std::string summary() const;

 private:
  CadenceOptions options_;
  LossCounts seen_;
  std::int64_t quiet_until_us_ = 0;  // fin de la suspension, plus le temps que l'anneau se vide
  bool paused_ = false;              // la pause vue au tour précédent
  std::int64_t gpu_losses_ = 0;
  std::int64_t display_losses_ = 0;
  int samples_ = 0;
  int screen_bound_ = 0;    // l'écart planifié est l'écart minimal : l'écran borne
  int service_bound_ = 0;   // le temps de service × 1,10 dépasse l'écart minimal : le GPU borne
  int pressure_bound_ = 0;  // seule la contre-pression le dépasse
  double fps_sum_ = 0.0;
  double step_sum_ = 0.0;
  double service_sum_ = 0.0;
  double pressure_sum_ = 0.0;
  double pressure_max_ = 1.0;
  std::int64_t min_gap_us_ = 0;
  std::int64_t moving_frames_ = 0;
  std::int64_t moving_us_ = 0;
};

}  // namespace kirari::app::play
