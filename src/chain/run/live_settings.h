// Réglages que main change pendant la lecture et que le thread gpu lit à chaque image (facteur
// RIFE, filtre de réduction), les compteurs de RIFE que main lit pour les statistiques, et le registre
// des paires où le mode Rapide mesure son coût de service. Tout est atomique ou sous un verrou court : ni
// main ni gpu n'attendent l'autre plus que la copie d'un réglage.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "chain/plan/chain_settings.h"
#include "chain/plan/cut_book.h"
#include "chain/plan/shot_plan.h"
#include "chain/run/frame_latency.h"
#include "chain/run/motion_tally.h"
#include "chain/run/pair_marks.h"
#include "core/free_rate.h"
#include "core/vblank_clock.h"
#include "core/vsync_phase.h"
#include "gpu/kernel_ops.h"
#include "media/live_scenes.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// Ce que vaut une paire du mode Rapide réduite à une image (core/free_rate.h).
enum class LonePair : std::uint8_t {
  Source,        // la source d'une paire sans interpolation (coupe, dessin tenu, copie) : ne dit rien
  Interpolated,  // une image interpolée : son coût se mesure
  Starved,       // la source d'une paire interpolée où l'écart n'a laissé qu'elle
};

struct RifeCounts {
  std::uint64_t pairs = 0;
  std::uint64_t interpolated = 0;
  std::uint64_t cuts = 0;
  std::uint64_t held = 0;
  std::uint64_t late = 0;  // non interpolées pour rattraper l'horloge
};

// Le filtre de réduction du noyau d'ingestion pour un choix du menu. Spline36 : celui
// d'AnimeJaNai (3 lobes) ; Bicubic : B = 1, C = 0, comme
// le « bicubic » de libplacebo et de mpv ; Mitchell : B = C = 1/3 ; Catmull-Rom : B = 0, C = 1/2 ; Hermite :
// B = C = 0.
inline gpu::Reduction reduction_of(Downscale filter) {
  switch (filter) {
    case Downscale::Area:
      return {};
    case Downscale::Spline36:
      return {.kind = gpu::ReduceKind::Spline36};
    case Downscale::Bilinear:
      return {.kind = gpu::ReduceKind::Triangle};
    case Downscale::Bicubic:
      return {.kind = gpu::ReduceKind::Cubic, .b = 1.0F, .c = 0.0F};
    case Downscale::Mitchell:
      return {.kind = gpu::ReduceKind::Cubic, .b = 1.0F / 3.0F, .c = 1.0F / 3.0F};
    case Downscale::CatmullRom:
      return {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.5F};
    case Downscale::Hermite:  // cubique B = C = 0 : net et sans halo, pour l'animation
      return {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.0F};
  }
  return {};
}

// Les 32 marches quasi noires de la source (8 bits limité : la marche k vaut k/219 de la plage), en niveaux
// 0 à 1.
inline std::array<float, render::kBlackRampSteps> black_ramp_levels() {
  std::array<float, render::kBlackRampSteps> levels{};
  for (std::size_t k = 0; k < levels.size(); ++k) levels[k] = static_cast<float>(k) / 219.0F;
  return levels;
}

// Les essais que LiveSettings porte, posés à sa création pour toute la lecture.
struct LiveTrials {
  // --marginal-service : la grille du mode Rapide budgète chaque paire sur son coût fixe et le coût d'une
  // image au lieu du temps de service moyen (core/free_split.h).
  bool marginal_service = false;
};

class LiveSettings {
 public:
  LiveSettings() = default;
  explicit LiveSettings(const LiveTrials& trials) { free_.set_marginal(trials.marginal_service); }

  // Les coupes des plans de la pré-analyse (cut_book.h, --shot-cuts) : main écrit, le fil du GPU lit.
  CutBook& cuts() { return cut_book_; }
  const CutBook& cuts() const { return cut_book_; }
  // L'Auto plan par plan (shot_plan.h, --shot-plan) : main pose les plans, le fil du GPU lit leurs choix.
  ShotPlanBook& shot_plan() { return shot_plan_; }
  const ShotPlanBook& shot_plan() const { return shot_plan_; }
  // ×num/den ; num ≤ den : aucune interpolation (le moteur reste chargé). Les deux termes dans un
  // seul atomique : jamais l'un sans l'autre.
  void set_rife_factor(Factor factor) {
    rife_factor_.store((static_cast<std::uint32_t>(std::max(factor.num, 0)) << 8U) |
                       static_cast<std::uint32_t>(std::clamp(factor.den, 1, 255)));
  }
  Factor rife_factor() const {
    const std::uint32_t packed = rife_factor_.load();
    return {.num = static_cast<int>(packed >> 8U), .den = static_cast<int>(packed & 0xffU)};
  }

  // --- Mesure du mode Rapide ---

  // Seek, saut d'époque, (re)chargement : la mesure de l'Auto repart.
  void auto_settle(std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.settle(now_us);
    restarts_.fetch_add(1, std::memory_order_relaxed);  // motion_cut.h : ni retard ni rattrapage
  }
  // gpu : la paire de l'image `id` crée `images` images ; `lead_us` : l'attente de ses mesures avant
  // soumission. main la retrouve par auto_written pour en tirer le coût de service.
  // `heavy` : une paire en mouvement fort (mode Rapide : son coût se mesure à part, core/free_rate.h).
  // `lone` : ce que vaut la paire si elle n'a qu'une image (mode Rapide, A12-12).
  void auto_expect(std::uint32_t id, int images, std::int64_t lead_us, bool heavy = false,
                   LonePair lone = LonePair::Source) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    ledger_[ledger_next_++ % ledger_.size()] =
        Expected{.id = id, .images = images, .lead_us = lead_us, .heavy = heavy, .lone = lone};
  }
  // gpu : `count` images de la paire de l'image `id` ne seront pas écrites (déjà à l'écran). Si les autres
  // sont toutes vues, la paire se clôt ici.
  void auto_unexpect(std::uint32_t id, int count) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    for (Expected& e : ledger_) {
      if (e.id != id || e.images == 0) continue;
      e.images = std::max(e.images - count, 0);
      if (e.images == 0) {
        e = Expected{};
      } else if (free_on_ && e.seen >= e.images) {
        close_expected(e, frame_done_us_);
      }
      return;
    }
  }
  // main : une image de sortie vue écrite. La dernière image comptée de la paire `right` clôt sa mesure ;
  // `left`, la source d'avant, n'y sert plus.
  // repeated : une copie d'une image déjà calculée, qui avance la paire sans ajouter de temps occupé.
  void auto_written(std::uint32_t left, std::uint32_t right, std::int64_t submitted_us, std::int64_t done_us,
                    bool repeated = false) {
    const std::scoped_lock lock(mutex_);
    if (!free_on_) return;
    // La part de l'intervalle soumission-écriture au-delà de la dernière fin déjà vue. Main peut
    // relire des écritures dans un autre ordre que le veilleur : une fin plus ancienne ne doit
    // pas remettre dans le service de la suivante un intervalle déjà compté.
    const std::int64_t service = std::max<std::int64_t>(done_us - std::max(submitted_us, frame_done_us_), 0);
    frame_done_us_ = std::max(frame_done_us_, done_us);
    for (Expected& e : ledger_) {
      if (e.id != right || e.images == 0) continue;
      if (e.first_us == 0 || submitted_us < e.first_us) e.first_us = submitted_us;
      if (repeated) {
        ++e.repeats;
      } else {
        e.busy_us += service;
        // La première image calculée porte le coût fixe de la paire ; la source (left == right), presque
        // gratuite, ne dit rien du coût d'une image interpolée (core/free_split.h).
        if (e.seen == e.repeats) {
          e.head_us = service;
          e.head_source = left == right;
        } else if (left != right) {
          e.tail_us += service;
          ++e.tail_images;
        }
      }
      // La dernière image de la paire la clôt, qui n'est pas forcément la source.
      if (++e.seen >= e.images) close_expected(e, done_us);
      return;
    }
  }
  // Le facteur réglé : l'Auto ne le change pas, il choisit les instants (core/free_grid.h).
  Factor factor_now() const { return rife_factor(); }

  // mode Rapide (core/free_rate.h, core/free_grid.h) : à la place du mode auto, jamais avec lui. `min_gap_us`
  // : l'écart minimal entre deux images (période de l'écran ou du plafond), en temps réel.
  void set_free(bool on, std::int64_t min_gap_us, std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (on && !free_on_) free_.reset(now_us);
    free_on_ = on;
    free_.set_min_gap(min_gap_us);
  }
  bool free_active() const {
    const std::scoped_lock lock(mutex_);
    return free_on_;
  }
  // gpu : les images planifiées par la paire préparée.
  void free_produced(int images, std::int64_t now_us) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.produced(images, now_us);
  }
  // main : images sautées ou manquées à l'écran depuis le dernier appel.
  void free_missed(std::int64_t now_us, std::int64_t lost) {
    const std::scoped_lock lock(mutex_);
    if (free_on_) free_.missed(now_us, lost);
  }
  // gpu : l'écart de service de la prochaine paire, en temps réel (0 : pas de mesure), et l'écart minimal.
  // `heavy` : la paire est annoncée en mouvement fort.
  std::pair<std::int64_t, std::int64_t> free_step(std::int64_t now_us, bool heavy = false) const {
    const std::scoped_lock lock(mutex_);
    return {free_.step_us(now_us, heavy), free_.min_gap_us()};
  }
  // gpu : la même chose pour la grille, avec le coût fixe de la paire sous l'essai --marginal-service
  // (core/free_split.h) ; second : l'écart minimal.
  std::pair<core::FreePlan, std::int64_t> free_plan(std::int64_t now_us, bool heavy = false) const {
    const std::scoped_lock lock(mutex_);
    return {free_.plan(now_us, heavy), free_.min_gap_us()};
  }
  // mode Rapide sans VRR : les instants tombent sur les vsyncs (core/free_grid.h). `period_us` : la période
  // de l'écran (0 : VRR, aucune grille) ; main donne chaque présentation neuve (vsync_note) et le délai entre
  // le vsync de présentation et l'affichage de l'image (Session::visible_delay_us).
  void set_vsync(std::int64_t period_us, std::int64_t visible_delay_us) {
    const std::scoped_lock lock(mutex_);
    vsync_.set_period(period_us);
    vsync_delay_us_ = visible_delay_us;
  }
  std::int64_t vsync_period_us() const {
    const std::scoped_lock lock(mutex_);
    return free_on_ ? vsync_.period_us() : 0;
  }
  // measured : la grille des vblanks du retour de présentation (Screen::vblank_grid, 6.8), qui prime sur la
  // phase estimée des présentations.
  // `vsync_us` : un vsync vu à cette présentation (ScreenTiming::vsync_us) ; 0 : aucun, la phase estimée ne
  // bouge pas.
  void vsync_note(std::int64_t vsync_us, std::optional<core::VblankGrid> measured = std::nullopt) {
    const std::scoped_lock lock(mutex_);
    if (free_on_ && vsync_us > 0) vsync_.note(vsync_us);
    measured_ = measured;
  }
  // gpu : la période de l'écran et un instant hôte où l'image choisie au vsync le plus proche de `host_us`
  // est celle dont le pts tombe pile sur la grille (période 0 : pas de grille ou phase inconnue).
  struct VsyncGrid {
    std::int64_t period_us = 0;
    std::int64_t anchor_host_us = 0;
  };
  VsyncGrid vsync_grid(std::int64_t host_us) const {
    const std::scoped_lock lock(mutex_);
    if (!free_on_ || vsync_.period_us() <= 0) return {};
    if (measured_ && measured_->period_us > 0.0) {
      // Les dates de la grille sont celles de l'affichage : le délai de présentation y est déjà. La session
      // choisit alors par numéro de vblank (VsyncPicker) : l'image d'un vblank est celle dont le pts tombe au
      // plus près de sa date. L'ancre est donc le vblank lui-même, où l'arrondi tranche sans hésiter ; à
      // mi-chemin de deux vblanks, chaque instant tomberait dans la bande d'hystérésis, et une gigue de plus
      // de 0,15 période ferait viser deux fois le même vblank (une image sautée).
      const double index = std::round(measured_->index_of(static_cast<double>(host_us)));
      return {.period_us = std::llround(measured_->period_us),
              .anchor_host_us = std::llround(measured_->at(static_cast<std::int64_t>(index)))};
    }
    if (!vsync_.fresh(host_us)) return {};
    // Choisie une demi-période après son pts, affichée au vsync d'après : pts = vsync + délai + période / 2.
    return {.period_us = vsync_.period_us(),
            .anchor_host_us = vsync_.nearest(host_us) + vsync_delay_us_ + vsync_.period_us() / 2};
  }
  core::FreeInfo free_info(std::int64_t now_us) const {
    const std::scoped_lock lock(mutex_);
    return free_.info(now_us);
  }

  // --- Réglages lus par gpu ---

  // Débogage des paires (pair_marks.h), posé par main depuis le menu Statistiques : gpu note alors chaque
  // paire tenue ou coupée. Éteint, les notes passées s'effacent.
  void set_pair_marks(bool on) {
    // Coupé avant d'effacer : une note posée entre les deux par gpu ne survit pas.
    pair_marks_on_.store(on, std::memory_order_relaxed);
    if (!on) pair_marks_.clear();
  }
  bool pair_marks_on() const { return pair_marks_on_.load(std::memory_order_relaxed); }
  PairMarks& pair_marks() { return pair_marks_; }
  const PairMarks& pair_marks() const { return pair_marks_; }

  // Garder les poses (kernels/spec/poses.h), lu par gpu au début de chaque paire.
  void set_keep_poses(bool keep) { keep_poses_.store(keep); }
  bool keep_poses() const { return keep_poses_.load(); }
  // Cadence Stable du mode Instantané (PlaySettings::steady_pacing), lue à chaque paire par la grille libre.
  void set_steady_pacing(bool steady) { steady_pacing_.store(steady); }
  bool steady_pacing() const { return steady_pacing_.load(); }
  // Moins de passes RIFE sur les paires fortes (PlaySettings::strong_middle), lu par gpu à chaque instant.
  void set_strong_middle(bool on) { strong_middle_.store(on); }
  bool strong_middle() const { return strong_middle_.load(); }

  void set_reduction(const gpu::Reduction& reduction) {
    const std::scoped_lock lock(mutex_);
    reduction_ = reduction;
  }
  gpu::Reduction reduction() const {
    const std::scoped_lock lock(mutex_);
    return reduction_;
  }

  // --- Compteurs et mesures ---

  // Compteurs de RIFE, écrits par gpu.
  void count_pair() { pairs_.fetch_add(1, std::memory_order_relaxed); }
  void count_interpolated() { interpolated_.fetch_add(1, std::memory_order_relaxed); }
  void count_cut() { cuts_.fetch_add(1, std::memory_order_relaxed); }
  void count_held() { held_.fetch_add(1, std::memory_order_relaxed); }
  void count_late() { late_.fetch_add(1, std::memory_order_relaxed); }
  // Images source sautées par gpu avant tout calcul, déjà passées à leur tour (RingStage::passed).
  void count_skipped() { skipped_.fetch_add(1, std::memory_order_relaxed); }
  // « Couper l'interpolation si la carte ne suit pas » (motion_cut.h) : une paire du Rapide qui devait porter
  // une image interpolée, avec les `made` qu'elle porte ; les seeks et sauts d'époque (auto_settle). Écrits
  // par gpu.
  void count_owed(std::uint32_t made) {
    owed_.fetch_add(1, std::memory_order_relaxed);
    made_.fetch_add(made, std::memory_order_relaxed);
  }
  MotionTally motion_tally() const {
    return MotionTally{.owed = owed_.load(std::memory_order_relaxed),
                       .made = made_.load(std::memory_order_relaxed),
                       .restarts = restarts_.load(std::memory_order_relaxed)};
  }
  std::uint64_t skipped() const { return skipped_.load(std::memory_order_relaxed); }
  // Coupes de scène vues par RIFE sur les images (tant qu'il interpole) : la pré-analyse des plans s'y
  // recale.
  std::uint64_t scene_cuts() const { return cuts_.load(std::memory_order_relaxed); }
  // P4.2 : la fenêtre ne se voit pas ; le fil du GPU n'interpole pas.
  void set_hidden(bool hidden) { hidden_.store(hidden, std::memory_order_relaxed); }
  bool hidden() const { return hidden_.load(std::memory_order_relaxed); }
  // L'interaction d'abord (app/play/session/interaction_yield.h) : redimensionnement ou menu ouvert sur une
  // lecture qui peine ; le fil du GPU n'interpole pas, comme fenêtre cachée.
  void set_yield(bool yield) { yield_.store(yield, std::memory_order_relaxed); }
  bool yielding() const { return yield_.load(std::memory_order_relaxed); }
  // Rien à interpoler : fenêtre cachée ou interface d'abord.
  bool quiet() const { return hidden() || yielding(); }
  // Le grade tourne à l'écran (posé par main avec lui) : gpu débande alors les sources avant SPAN, une fois
  // par source à sa taille, au lieu que l'écran le fasse sur chaque image agrandie.
  void set_deband_source(bool on) { deband_source_.store(on, std::memory_order_relaxed); }
  bool deband_source() const { return deband_source_.load(std::memory_order_relaxed); }
  // Retard des images de sortie, mesuré par main (Session), lu par gpu.
  FrameLatency& latency() { return latency_; }
  const FrameLatency& latency() const { return latency_; }
  RifeCounts counts() const {
    return RifeCounts{.pairs = pairs_.load(std::memory_order_relaxed),
                      .interpolated = interpolated_.load(std::memory_order_relaxed),
                      .cuts = cuts_.load(std::memory_order_relaxed),
                      .held = held_.load(std::memory_order_relaxed),
                      .late = late_.load(std::memory_order_relaxed)};
  }

  // Les scènes d'après l'analyse des images à l'ingestion (analyse v2) : gpu les écrit, main les lit
  // tant que la pré-analyse des plans ne connaît pas l'image.
  media::LiveScenes& scenes() { return scenes_; }
  const media::LiveScenes& scenes() const { return scenes_; }

 private:
  CutBook cut_book_;
  ShotPlanBook shot_plan_;
  media::LiveScenes scenes_;
  std::atomic<std::uint32_t> rife_factor_{1};  // ×0/1
  std::atomic<bool> keep_poses_{false};
  std::atomic<bool> steady_pacing_{false};
  std::atomic<bool> strong_middle_{false};
  std::atomic<bool> pair_marks_on_{false};
  PairMarks pair_marks_;
  std::atomic<bool> deband_source_{false};
  std::atomic<bool> hidden_{false};
  std::atomic<bool> yield_{false};
  mutable std::mutex mutex_;
  gpu::Reduction reduction_;
  std::atomic<std::uint64_t> pairs_{0};
  std::atomic<std::uint64_t> interpolated_{0};
  std::atomic<std::uint64_t> cuts_{0};
  std::atomic<std::uint64_t> held_{0};
  std::atomic<std::uint64_t> late_{0};
  std::atomic<std::uint64_t> owed_{0};
  std::atomic<std::uint64_t> made_{0};
  std::atomic<std::uint64_t> restarts_{0};
  std::atomic<std::uint64_t> skipped_{0};
  FrameLatency latency_;
  bool free_on_ = false;
  core::VsyncPhase vsync_;
  std::int64_t vsync_delay_us_ = 0;
  std::optional<core::VblankGrid> measured_;
  core::FreeRate free_;
  std::int64_t frame_done_us_ = 0;
  struct Expected {
    std::uint32_t id = 0;
    int images = 0;  // 0 : case libre
    std::int64_t lead_us = 0;
    std::int64_t first_us = 0;
    int seen = 0;              // images vues écrites (mode Rapide)
    int repeats = 0;           // dont des copies, sans calcul
    std::int64_t busy_us = 0;  // temps propre de ses images, sans l'attente d'un slot
    std::int64_t head_us = 0;  // dont la première image calculée (core/free_split.h)
    bool head_source = false;  // la première est la source
    std::int64_t tail_us = 0;  // dont les images interpolées suivantes
    int tail_images = 0;
    bool heavy = false;  // mouvement fort
    LonePair lone = LonePair::Source;
  };
  // Clôt la mesure d'une paire : son coût de service, sans les copies. Sous le verrou.
  void close_expected(Expected& e, std::int64_t done_us) {
    if (free_on_) {
      // Une image seule ne se mesure que si elle est interpolée ; une paire affamée par l'écart fait
      // redescendre l'estimation, que plus rien ne mesurerait (A12-12), et sa source seule donne le coût
      // fixe (core/free_split.h).
      const int made = e.images - e.repeats;
      const core::PairSplit split{.head_us = e.head_us + e.lead_us,
                                  .head_source = e.head_source,
                                  .tail_us = e.tail_us,
                                  .tail_images = e.tail_images};
      if (made >= 2 || (made == 1 && e.lone == LonePair::Interpolated)) {
        free_.cost(made, e.busy_us + e.lead_us, done_us, e.heavy);
        free_.cost_split(split, done_us, e.heavy);
      } else if (e.lone == LonePair::Starved) {
        free_.starved(done_us, e.heavy);
        if (made == 1 && e.head_source) free_.cost_split(split, done_us, e.heavy);
      }
    }
    e = Expected{};
  }
  std::array<Expected, 16> ledger_{};
  std::size_t ledger_next_ = 0;
};

// Les choix de l'interpolation qui passent en direct, posés au lancement (lecture, export).
inline void set_live_motion(LiveSettings& live, const ChainSettings& s) {
  live.set_keep_poses(poses_kept(s));
  live.set_steady_pacing(s.steady_pacing);
  live.set_strong_middle(s.strong_middle);
}

}  // namespace kirari::app::play
