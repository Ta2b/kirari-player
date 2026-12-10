// Session de lecture du thread main : époques, amorce, pause, seek, choix de l'image à
// chaque vsync, sous-titres, retour des slots, fin de lecture.
//
// Horloge : la maître (audio, ou l'horloge hôte sans piste audio) dit le temps média ; la
// session montre l'image dont le pts est atteint et rend les slots des images doublées.
//
// Amorce : à l'ouverture et après chaque seek, l'horloge est en pause. La première image
// de l'époque est montrée dès son arrivée, puis l'horloge part de son pts (sauf pause
// demandée), si bien que le son ne devance jamais l'image après un seek.
//
// Seek : Pause, Flush{e + 1} à tous les threads puis Seek au thread source ; les images et
// sous-titres d'époque < e + 1 sont jetés à leur arrivée.
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/session/cadence_watch.h"
#include "app/play/session/chapters.h"
#include "app/play/session/edition_plan.h"
#include "app/play/session/frame_queue.h"
#include "app/play/session/frame_stats.h"
#include "app/play/session/overlay_hold.h"
#include "app/play/session/subtitle_queue.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/controls.h"
#include "chain/run/frame_latency.h"
#include "chain/run/pair_marks.h"
#include "core/clock.h"
#include "core/messages.h"
#include "core/phase_trim.h"
#include "core/ring.h"
#include "core/vsync_index.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"

namespace kirari::app::play {

// --- Constantes et mesures de la chaîne ---

// Cadence fixe : marge sous la période de l'écran, pour présenter avant le vsync visé.
inline constexpr std::int64_t kCadenceSlackUs = 500;
// Demandes de sous-titres en vol au plus, et réponses gardées : ensemble, render ne tient jamais
// plus de kMaxAtlasesInFlight − 1 atlas (contrat de subs/subtitle_frame.h). Les réponses gardées sont
// les changements de sous-titres de l'image à l'écran et de celles en avance (SubtitleQueue fond les
// réponses identiques) : le ring peut être plus profond qu'elles.
inline constexpr std::size_t kMaxSubtitleRequests = 3;
// Les sous-titres suivent l'horloge, pas l'image : un changement de la piste se demande à son instant exact,
// assez tôt pour que libass l'ait rendu (une réplique neuve en 4K, avec ses glyphes à tracer).
inline constexpr std::int64_t kSubtitleChangeLeadUs = 250'000;
inline constexpr std::size_t kMaxSubtitleChanges = 8;
inline constexpr std::size_t kMaxKeptSubtitles = subs::kMaxAtlasesInFlight - kMaxSubtitleRequests - 1;

// Mesures que la session ne tient pas elle-même (compteurs de RIFE, mémoire vidéo), lues à
// chaque relecture de l'OSD ; rien quand la mesure n'existe pas.
class StatsSource {
 public:
  virtual ~StatsSource() = default;
  virtual std::optional<std::string> rife() const = 0;
  // Non const (P5.28) : la première lecture peut lancer le fil qui relève la mesure.
  virtual std::optional<std::string> memory() = 0;
  // Horloges, puissance et chaleur de la carte (NVML) ; rien sans NVML ou sur une autre carte.
  virtual std::optional<std::string> gpu() { return std::nullopt; }
  // Période nominale des images de sortie (la source, divisée par le facteur de RIFE) ; 0 :
  // inconnue. Sans elle, la session ne compte pas les images manquées.
  virtual std::int64_t output_period_us() const { return 0; }
  // La même cadence, exacte (images par seconde) : la synchro sur l'écran s'y cale ; 0 : inconnue.
  virtual double output_fps() const { return 0.0; }
  // Mode Rapide : aucune cadence visée, la sortie suit ce que la carte produit. L'OSD n'affiche alors que la
  // cadence mesurée, sans cible (celle-ci n'est que le pas de service arrondi au vsync).
  virtual bool uncapped() const { return false; }
  // Période d'une image de la source (le pas de l'image par image) ; 0 : inconnue.
  virtual std::int64_t source_period_us() const { return 0; }
  // Images source que gpu a sautées avant leur calcul, déjà passées : la chaîne ne suit pas.
  virtual std::uint64_t skipped() const { return 0; }
  // Débogage des paires : le verdict de la paire d'où vient l'image d'époque epoch à pts_us (pair_marks.h) ;
  // rien hors d'une paire notée.
  virtual std::optional<PairVerdict> pair_verdict(std::uint32_t /*epoch*/, std::int64_t /*pts_us*/) const {
    return std::nullopt;
  }
};

// --- Configuration ---

struct SessionConfig {
  // Une image de sortie vue écrite par le GPU (host_now) : le mode auto en tire le coût de la paire.
  std::function<void(const RingFrame&, std::int64_t)> on_written;
  std::int64_t start_us = 0;     // > 0 : seek exact à l'ouverture
  std::int64_t duration_us = 0;  // 0 : inconnue ; borne les seeks relatifs
  // La fin de la piste audio quand elle finit avant la vidéo (P3.75) ; 0 : inconnue ou pas avant.
  std::int64_t audio_end_us = 0;
  std::vector<ChapterMark> chapters;     // du fichier, dans l'ordre
  std::vector<PlayPart> parts;           // édition ordonnée jouée dans son ordre (A14-03) ; vide : le fichier
  std::int64_t stop_after_us = 0;        // quitte après ce temps de lecture ; 0 jamais
  std::int64_t fullscreen_after_us = 0;  // bascule en plein écran après ce temps ; 0 jamais
  bool subtitles = false;                // une piste est choisie : demander leurs images
  int video_width = 0;                   // taille de stockage de la vidéo, pour libass
  int video_height = 0;
  double video_sar = 1.0;                         // forme du pixel de la vidéo (largeur / hauteur), 1 : carré
  std::optional<subs::VideoMatrix> video_matrix;  // couleurs VSFilter
  float subtitle_scale = 1.0F;                    // taille des sous-titres (subs::RenderTarget::font_scale)
  std::int64_t subtitle_delay_us = 0;             // > 0 : les sous-titres plus tard (P3.72)
  std::vector<std::string> header;                // la chaîne : modèles, tailles, moteur
  std::vector<std::string> tracks;                // pistes vidéo, audio et sous-titres
  std::string output;                             // sortie de l'écran (HDR10 ou SDR)
  std::int64_t display_period_us = 0;             // période de rafraîchissement de l'écran ; 0 : mesurée
  double display_hz = 0.0;                        // le même rafraîchissement, exact ; 0 : inconnu
  // Synchro sur l'écran : sur un écran fixe, la lecture accélère ou ralentit d'au plus 0,125 %
  // pour que chaque image tienne un nombre entier de vsyncs (aucune image doublée ni sautée par
  // dérive) ; l'audio suit en se rééchantillonnant. Sans calage possible, l'audio reste maître.
  bool display_sync = false;
  int swapchain_depth = 2;  // images que la file de l'écran garde au plus
  // Délai entre le choix d'une image et son apparition à l'écran ; 0 : estimé (rendu, attente du
  // vsync, file de l'écran). La session choisit l'image dont le pts tombe à son apparition.
  std::int64_t video_latency_us = 0;
  // Cadence fixe : l'image est représentée à chaque période de l'écran même sans changement, pour
  // que le VRR reste à une fréquence constante (une fréquence qui varie fait scintiller les scènes
  // sombres d'un OLED). Sans effet si la période est inconnue.
  bool steady_cadence = false;
  // Le choix par vblank (6.6), que le lecteur allume toujours : avec la grille des vblanks mesurée
  // (Screen::vblank_grid), l'image se choisit par le numéro de son vblank, avec hystérésis près du milieu
  // (core::VsyncPicker) ; et, en VRR au niveau TimingAbsolute, l'image part avec la date de son pts
  // (ShowRequest::target_us). Faux : le choix par pts seul, que gardent les tests sans grille.
  bool vsync_index = false;
  std::int64_t vrr_floor_us =
      0;                // VRR armé : plancher de l'écran (core/vrr_floor.h) ; 0 : pas de représentation
  StatsSettings stats;  // mesures affichées (Tab bascule toutes)
  StatsSource* extra = nullptr;  // vit plus longtemps que la session
  // Le retard des images, de leur soumission par gpu à leur écriture vue par main : la session le
  // mesure, gpu le lit. Vit plus longtemps que la session ; rien : pas de mesure.
  FrameLatency* latency = nullptr;
};

// --- Relevé d'une présentation ---

// Une ligne par présentation, pour --stats.
struct PresentRecord {
  std::int64_t seq = 0;  // rang de la présentation réussie, à partir de 1
  std::int64_t host_us = 0;
  std::int64_t pts_us = 0;
  bool fresh = false;
  std::int64_t acquire_us = 0;     // attente d'une image de la swapchain
  std::int64_t render_us = 0;      // composition soumise, l'acquisition exclue
  std::int64_t queue_wait_us = 0;  // temps passé dans swap_buffers (ScreenTiming::queue_wait_us)
  std::int64_t vsync_us = 0;       // un vsync vu par l'acquisition (ScreenTiming::vsync_us) ; 0 : aucun
  std::int64_t interval_us = 0;    // depuis l'image neuve précédente ; 0 pour un redessin
  std::int64_t dropped = 0;        // total des images sautées
  // Ce qui a demandé la présentation : « i » image neuve, « s » sous-titres, « o » OSD, « u »
  // interface, « t » taille de sortie ; plusieurs lettres si plusieurs ont changé.
  std::string why;
  std::int64_t missing = 0;         // total des images manquées (FrameStats::missing)
  std::int64_t lag_us = 0;          // retard de l'image neuve sur l'horloge ; 0 pour un redessin
  std::int64_t uninterpolated = 0;  // total des instants sans image à dessein (FrameStats)
  std::int64_t display_gpu_us = 0;  // temps GPU de l'affichage (ScreenTiming) ; 0 : non relevé
  // Retour de présentation (ScreenTiming, 6.3) : l'identifiant de celle-ci, puis le dernier retour relu.
  std::uint64_t present_id = 0;
  std::uint64_t feedback_id = 0;
  std::int64_t target_us = 0;
  std::int64_t visible_us = 0;
  std::int64_t vsync_k = -1;
  std::string level = "open";
  // De la plus ancienne entrée de l'utilisateur (souris, clavier) à cette présentation qui la montre ; 0 :
  // aucune entrée en attente (la réactivité pendant la lecture).
  std::int64_t input_us = 0;
};

// --- Session ---

class Session {
 public:
  Session(SessionConfig config, Stages& stages, Screen& screen, const MasterClock& clock);

  // À l'ouverture : seek vers start_us s'il y a lieu.
  void begin(std::int64_t host_now);
  void handle(MainInbox::Message&& message);
  // Commande de l'utilisateur (touches, interface) : pause, seek, volume, statistiques, quitter.
  void command(const Command& command);
  void toggle_fullscreen();
  // Sous-titres affichés ou non (piste choisie ou aucune) : demandes et réponses s'arrêtent.
  void set_subtitles(bool on);
  // Taille des sous-titres : les demandes suivantes la portent, et l'image à l'écran est redemandée.
  void set_subtitle_scale(float scale);
  void set_subtitle_delay(std::int64_t delay_us);
  // Mesures affichées, relues au tour suivant.
  void set_stats(const StatsSettings& stats);
  void set_steady_cadence(bool on) { config_.steady_cadence = on; }
  void set_vrr_floor(std::int64_t floor_us) { config_.vrr_floor_us = floor_us; }
  void set_display_sync(bool on) { config_.display_sync = on; }  // au tour suivant
  // Un réglage de rendu (grade, finition, HDR) a changé : l'image tenue est recomposée au tour suivant, même
  // si rien d'autre n'a bougé (la présentation est à la demande).
  void request_present() { present_requested_ = true; }
  // Un réglage que la chaîne applique avant l'anneau (réduction, grade ou débandage faits sur la source,
  // look) : en pause, l'image tenue est déjà calculée et une recomposition la remontrerait telle quelle. Elle
  // est recalculée par un seek exact sur sa source, kHeldRefreshUs après le dernier changement (un curseur
  // tiré ne lance pas un seek par image de l'interface). chain : le réglage agit dans la chaîne quoi qu'il
  // arrive (réduction) ; sinon seulement si l'image tenue a été gradée ou débandée avant l'anneau.
  void refresh_held(std::int64_t host_now, bool chain);
  void set_video_latency(std::int64_t latency_us) { config_.video_latency_us = latency_us; }
  // L'opening et l'ending trouvés sans chapitres (theme_finder.h), posés une fois dans les chapitres.
  // Les génériques trouvés, posés sur les chapitres du fichier (une nouvelle recherche remplace la
  // précédente).
  void set_themes(const EpisodeThemes& themes) {
    if (!themes_) file_chapters_ = config_.chapters;
    config_.chapters = with_themes(file_chapters_, themes);
    themes_ = themes;
  }
  const std::optional<EpisodeThemes>& themes() const { return themes_; }
  const std::vector<ChapterMark>& file_chapters() const {
    return themes_ ? file_chapters_ : config_.chapters;
  }
  double speed() const { return speed_; }  // vitesse de lecture appliquée (1 : aucun calage)
  const StatsSettings& stats_settings() const { return show_stats_; }
  // Les pistes et la sortie ont changé (piste choisie, HDR) : relues au tour suivant.
  void set_tracks(std::vector<std::string> tracks);
  void set_output(std::string output);
  void set_header(std::vector<std::string> header);
  // Un tour : choisit l'image, puis compose et présente seulement si quelque chose a changé
  // (image neuve, sous-titres, OSD, interface, taille de sortie) ; rien sinon. Rend les slots. Un
  // refus de l'écran est rendu tel quel : la boucle s'arrête.
  std::expected<std::optional<PresentRecord>, Refusal> tick(std::int64_t host_now, const UiFrame& ui = {});
  // Rend tous les slots tenus et arrête les threads.
  void end();

  bool finished() const { return finished_; }
  // Le refus fatal d'un étage qui a fini la lecture (le premier) : une erreur, pas une fin de
  // fichier. std::nullopt après une fin normale, un arrêt demandé ou un changement de taille.
  const std::optional<Refusal>& failure() const { return failure_; }
  // Le dernier refus passager qui touche la lecture (une lecture du fichier reprise, un seek refusé), à dire
  // à l'écran par un message bref ; rendu une fois. Les refus internes restent au journal et à l'OSD.
  std::optional<Refusal> take_notice() { return std::exchange(notice_, std::nullopt); }
  // Le délai entre la présentation d'une image et son affichage, tel que choisi pour la sélection des images.
  std::int64_t visible_delay_us() const { return display_delay_us(display_period()); }
  // Après un tour sans présentation, combien la boucle peut dormir : jusqu'à l'échéance de la prochaine
  // image si elle est écrite (une demi-milliseconde avant), 1 ms si son écriture GPU se termine, 4 ms sans
  // image (son arrivée réveille la boucle).
  std::int64_t idle_wait_us(std::int64_t host_now);
  // La fenêtre a changé d'écran : nouvelle période et nouvelle fréquence, la synchro les suit.
  void set_display(std::int64_t period_us, double hz);
  // La fréquence et la période adoptées : celles du retour de présentation quand la grille des vblanks est
  // mesurée (164,78 Hz et non les 165 annoncés), sinon celles données à set_display ; 0 : inconnues.
  double display_hz() const { return config_.display_hz; }
  std::int64_t display_period_us() const { return config_.display_period_us; }
  bool resize_asked() const { return resized_; }  // la source a changé de taille : rouvrir la chaîne
  bool quit_asked() const { return quit_; }       // q ou fenêtre fermée, pas la fin du fichier
  bool paused() const { return paused_; }
  // P3.45 : fenêtré, l'image passe par le compositeur, une trame de plus avant l'écran.
  void set_composited(bool composited) { composited_ = composited; }
  std::uint32_t epoch() const { return epoch_; }
  // La dernière image reçue du GPU pour l'époque en cours (la plus avancée de la file) ; nullptr : aucune.
  const RingFrame* newest_frame() const { return newest_ && newest_->epoch == epoch_ ? &*newest_ : nullptr; }
  const FrameStats& stats() const { return stats_; }
  const std::vector<std::string>& refusals() const { return refusals_; }
  std::vector<std::string> osd_lines() const;
  // Les lignes de l'OSD recomposées au plus toutes les kOsdPeriodUs : vrai si elles ont changé.
  bool refresh_osd(std::int64_t host_now);
  // Ce que la barre de lecture montre : la position (la cible d'un seek en cours, sinon l'image à
  // l'écran), la durée, la pause, le plein écran, les statistiques.
  ControlsView view() const;
  // Le début de la réplique d'avant (direction −1) ou de la suivante (+1), d'après la dernière image de
  // sous-titres reçue ; rien sans sous-titres, ou sans réplique de ce côté (cmd::SubtitleSeek).
  std::optional<std::int64_t> subtitle_line(int direction) const {
    return direction < 0 ? previous_line_us_ : next_line_us_;
  }

 private:
  void seek_to(std::int64_t target_us, bool exact);
  void on_frame(const RingFrame& frame);
  void on_subtitles(subs::SubtitleFrame&& frame);
  void on_refusal(const StageRefusal& refusal);
  // La source a abandonné la lecture (disque débranché, partage perdu) : sa fin de flux n'est pas la fin de
  // la vidéo. Un échec, qui se dit et n'enchaîne pas l'épisode suivant (A13-02).
  void on_stream_ended(const StreamEnded& end) {
    if (end.epoch != epoch_) return;
    stream_ended_ = true;
    if (read_lost_ && !failure_) failure_ = std::move(read_lost_);
  }
  void request_subtitles(const RingFrame& frame);
  void retire(const RingFrame& frame);
  void retire_written();  // les images rendues avant d'être écrites, qui le sont maintenant
  void measure_latency(std::int64_t host_now);  // les images écrites depuis le tour d'avant
  void choose(std::int64_t host_now);
  bool step_from_queue();  // P3.42 : image suivante de la file, en pause, sans seek
  void check_end(std::int64_t host_now);
  ShowRequest show_request(const UiFrame& ui, const subs::SubtitleFrame* subtitles) const;
  bool repeats_expected() const;
  std::optional<PairTint> pair_tint_now() const;
  // Une présentation vient d'être rendue. Si c'est la première image d'une époque, l'horloge part de son pts
  // maintenant, et --seconds compte d'ici : partie au choix de l'image, elle courrait pendant ce premier
  // rendu (la compilation des shaders, plus d'une seconde sous lavapipe sans cache) et la lecture sauterait
  // autant d'images.
  void shown_at(std::int64_t at_us) {
    shown_once_ = true;
    shown_at_us_ = at_us;
    if (!fresh_) last_repeat_host_us_ = at_us;  // une image représentée (repeats_expected)
    if (!start_pts_) return;
    if (!paused_) send_play(epoch_, *start_pts_);
    if (!playing_since_us_) playing_since_us_ = at_us;
    start_pts_.reset();
  }
  void watch_clock(const ClockSnapshot& now, std::int64_t host_now);
  // Play et Pause à l'horloge ; refusés (boîte audio pleine), redits par retry_clock à chaque tour (A13-06).
  void send_play(std::uint32_t epoch, std::int64_t media_us);
  void send_pause();
  void retry_clock();
  void retry_pending(
      std::int64_t host_now);      // seeks et commandes d'horloge refusés, au tour qui leur revient
  void resume();                   // cmd::Play
  void step_frame(int direction);  // cmd::StepFrame
  void frame_lines(std::vector<std::string>& lines) const;  // les lignes des images de l'OSD
  void extra_lines(const StatsSettings& show, std::vector<std::string>& lines) const;  // celles de la chaîne
  struct ClockRetry {
    bool play = false;
    std::uint32_t epoch = 0;
    std::int64_t media_us = 0;
  };
  std::optional<ClockRetry> clock_retry_;
  // Le dernier pas vers l'avant : l'image d'où il partait et sa cible (A13-05).
  struct StepMark {
    std::int64_t from_pts_us = 0;
    std::int64_t target_us = 0;
  };
  std::optional<StepMark> last_step_;
  bool stepped_in_queue_ = false;  // P3.42 : un pas pris dans la file, l'audio resté à la pause (A13-07)
  // Seek refusé par la source sans position retrouvée : l'instant où il est rejoué, et le délai suivant
  // (A13-08).
  std::optional<std::int64_t> seek_lost_at_us_;
  std::int64_t seek_lost_wait_us_ = 2'000'000;

  SessionConfig config_;
  std::optional<EpisodeThemes> themes_;     // set_themes déjà passé
  std::vector<ChapterMark> file_chapters_;  // les chapitres d'avant set_themes
  Stages& stages_;
  Screen& screen_;
  const MasterClock& clock_;

  std::uint32_t epoch_ = 0;
  bool prerolling_ = true;                        // l'époque n'a pas encore d'image montrée
  std::optional<std::int64_t> preroll_since_us_;  // la première image de l'époque attend ses sous-titres
  bool composited_ = false;                       // P3.45 : fenêtré, une trame du compositeur avant l'écran
  bool stepped_ = false;  // P3.42 : une image avancée en pause, à montrer au prochain tour
  bool paused_ = false;   // pause demandée par l'utilisateur
  bool stream_ended_ = false;
  bool finished_ = false;
  std::optional<Refusal> failure_;
  std::optional<Refusal> read_lost_;  // lecture abandonnée par la source dans l'époque courante (A13-02)
  bool resized_ = false;
  bool quit_ = false;
  EditionPlan plan_;                             // A14-03 : les parties d'une édition ordonnée
  bool plan_jump_ = false;                       // le seek en cours vient du plan : il ne le recalcule pas
  std::optional<std::int64_t> pending_seek_us_;  // cible du dernier seek, jusqu'à sa première image
  // Seek dont une boîte a refusé le Flush ou le Seek : rejoué par tick, jusqu'à ce que tout passe.
  struct SeekRetry {
    std::int64_t target_us = 0;
    bool exact = false;
    std::int64_t at_us = 0;
  };
  std::optional<SeekRetry> retry_seek_;
  std::int64_t last_tick_us_ = 0;  // instant hôte du dernier tick
  std::int64_t input_at_us_ = 0;   // la plus ancienne entrée pas encore présentée (UiFrame::input_at_us)
  std::optional<std::int64_t> clock_stalled_since_us_;  // des images attendent une horloge arrêtée
  std::int64_t audio_stall_grace_us_ = 1'500'000;

  FrameQueue queue_;
  std::optional<RingFrame> newest_;   // newest_frame
  std::optional<RingFrame> current_;  // montrée, slot tenu par main
  std::vector<RingFrame> late_;       // réservé une fois, réutilisé à chaque tour
  core::VsyncPicker vsync_picker_;    // SessionConfig::vsync_index
  std::int64_t target_host_us_ = 0;   // l'instant hôte où le pts de l'image choisie tombe (0 : aucun)
  std::optional<RingFrame> pick(const ClockSnapshot& now, std::int64_t host_now, std::int64_t lead_us);
  std::vector<RingFrame> unwritten_;   // rendues par main avant d'être écrites : parties une fois écrites
  std::vector<RingFrame> unmeasured_;  // reçues, pas encore vues écrites : leur retard reste à mesurer
  SubtitleQueue subtitles_{kMaxKeptSubtitles};
  std::optional<std::int64_t> previous_line_us_;  // subtitle_line
  std::optional<std::int64_t> next_line_us_;
  std::size_t subtitle_requests_ = 0;  // demandes de l'époque sans réponse
  // La plus récente image dont la demande a dû attendre une réponse : la seule qui compte, les
  // précédentes auraient donné des sous-titres déjà périmés.
  std::optional<RingFrame> subtitle_waiting_;
  // Sous-titres d'une image tenue : sans image neuve, un plan fixe les figerait. Le pts de la dernière
  // demande avance sur la grille des sources tant que l'horloge dépasse l'image montrée de plus d'une
  // période.
  std::optional<std::int64_t> subtitle_pts_;
  std::optional<std::int64_t>
      held_subtitle_pts_;  // le pts à lire pendant une tenue ; vide : celui de l'image
  // Les changements de la piste annoncés par les réponses (SubtitleFrame::next_change_us), pas encore
  // demandés : chacun l'est à son instant exact, kSubtitleChangeLeadUs avant que l'horloge l'atteigne.
  std::vector<std::int64_t> subtitle_changes_;
  void note_subtitle_change(std::optional<std::int64_t> change_us);
  void request_changes(const ClockSnapshot& now, std::int64_t host_now);
  // L'instant des sous-titres de la présentation de ce tour : celui de l'horloge quand elle paraîtra, jamais
  // avant l'image montrée ; en pause ou sans horloge, celui de l'image.
  std::int64_t subtitle_time(std::int64_t host_now) const;
  void follow_subtitles(std::int64_t host_now, const UiFrame& ui);
  // La place des sous-titres (session_subtitles.cpp) : la cible d'une demande, et l'image à l'écran qui
  // redemande les siens quand la taille de sortie change (A24-20, en pause aussi) ou quand la barre du
  // lecteur paraît ou disparaît (A24-19 : libass monte les dialogues, pas les panneaux).
  subs::RenderTarget subtitle_target(OutputSize size);
  void place_subtitles(const UiFrame& ui);
  OutputSize placed_size_;  // taille de la dernière demande
  float line_lift_ = 0.0F;  // montée demandée à libass (controls.h, line_lift)
  // L'image tenue se représente à intervalles égaux sous le plancher du VRR : l'intervalle voulu, 0 si
  // inactif.
  std::int64_t floor_step_us_now(std::int64_t host_now) const;
  void begin_tick(std::int64_t host_now, std::int64_t input_at_us);  // UiFrame::input_at_us gardée
  std::int64_t input_shown(std::int64_t present_us);                 // PresentRecord::input_us, puis oubliée

  bool fresh_ = false;       // ce tour montre une image neuve
  bool shown_once_ = false;  // une présentation a eu lieu : la suivante seulement si ça change
  // Ce que montraient les sous-titres de la dernière présentation : une réponse plus récente au
  // même contenu (même atlas, mêmes rectangles) ne recompose pas l'écran.
  struct SubtitleLook {
    std::uint64_t generation = 0;  // 0 : aucun sous-titre
    std::vector<subs::SubtitleRect> rects;
    friend bool operator==(const SubtitleLook&, const SubtitleLook&) = default;
  };
  static SubtitleLook look_of(const subs::SubtitleFrame* frame);
  static bool same_look(const SubtitleLook& shown, const subs::SubtitleFrame* frame);
  // Les sous-titres de l'image montrée à ce tour : le défaut du clignotement (une image sans réponse alors
  // que d'autres attendent, compté à la présentation, B13-04) et le changement d'aspect, comparé en place
  // (B13-08).
  struct SubtitleTick {
    const subs::SubtitleFrame* frame = nullptr;
    bool gap = false;
    bool changed = false;
  };
  SubtitleTick subtitles_now(std::int64_t host_now);
  SubtitleLook shown_subtitles_;
  OutputSize shown_size_;         // taille de sortie de la dernière présentation
  std::int64_t shown_at_us_ = 0;  // instant hôte de la dernière présentation
  bool present_requested_ = false;
  std::optional<std::int64_t> refresh_at_us_;  // refresh_held : le seek de l'image tenue, à cette heure
  void refresh_due(std::int64_t host_now);
  // L'interface et l'OSD attendent l'image neuve quand elle est proche (overlay_hold.h, A24-02).
  OverlayHold overlay_;
  bool overlay_due(std::int64_t host_now, const UiFrame& ui, bool& osd_changed) {
    const bool hold =
        overlay_holds(paused_, stats_.last_new_present_us, host_now, pacing_period_us(), display_period());
    const bool ui_new = ui.changed || (ui.draw != nullptr) != shown_ui_;
    if (ui_new && ui_since_us_ == 0) ui_since_us_ = host_now;
    const OverlayHold::Due due = overlay_.note(osd_changed, ui_new, hold, fresh_);
    osd_changed = due.osd;
    if (due.ui) stats_.ui_wait.add(host_now - std::exchange(ui_since_us_, 0));
    return due.ui;
  }
  std::int64_t ui_since_us_ = 0;                  // le premier changement de l'interface pas encore présenté
  bool shown_ui_ = false;                         // la dernière présentation avait une interface
  StatsSettings show_stats_;                      // mesures affichées
  std::vector<std::string> osd_;                  // relu toutes les kOsdPeriodUs
  std::optional<std::int64_t> osd_at_us_;         // rien : à relire au prochain tour
  std::optional<std::int64_t> playing_since_us_;  // instant hôte de la première image
  std::optional<std::int64_t> start_pts_;         // première image choisie, horloge pas encore partie
  std::int64_t last_fresh_host_us_ = 0;
  std::int64_t last_repeat_host_us_ = 0;  // instant hôte de la dernière présentation sans image neuve
  bool fullscreen_done_ = false;
  FrameStats stats_;
  ReadySeen ready_seen_;               // l'heure où chaque image a été vue écrite (cadence_watch.h)
  std::vector<std::string> refusals_;  // derniers refus, pour l'OSD
  std::optional<Refusal> notice_;      // voir take_notice()

  // La période attendue entre deux images neuves, 0 si inconnue ; et la mesure d'une image neuve,
  // à l'instant où elle paraît.
  std::int64_t pacing_period_us() const;
  void pace(const RingFrame& frame, std::int64_t visible_us);
  // Synchro sur l'écran : la vitesse qui cale la sortie, demandée quand elle change.
  void follow_display();
  // Le remplissage de la file de l'écran, lissé : une acquisition qui a attendu une image libre (plus d'un
  // quart de période, et au moins kAcquireBlockedUs) a trouvé la file FIFO pleine (B13-02 : c'est
  // l'acquisition qui attend l'écran, pas swap_buffers).
  void note_queue_wait(std::int64_t acquire_us, std::int64_t period);
  std::int64_t display_period() const;  // la période de l'écran, connue, mesurée ou supposée
  std::int64_t display_delay_us(std::int64_t period) const;
  // L'avance du choix d'image par seuil de pts : le délai d'affichage et une demi-période d'arrondi.
  std::int64_t pick_lead_us(std::int64_t period) const { return display_delay_us(period) + period / 2; }
  // L'instant hôte où pts tombe sur l'horloge.
  static std::int64_t host_of(const ClockSnapshot& now, std::int64_t host_now, std::int64_t pts_us);
  // Du choix à l'apparition, sans l'attente moyenne du vsync (C13-04) : le vblank où paraît une image
  // présentée maintenant est le premier après ce délai.
  std::int64_t appear_delay_us(std::int64_t period) const;
  std::int64_t source_period() const;            // la période de la source, ou 24 i/s faute de mieux
  bool media_over(std::int64_t host_now) const;  // l'horloge a passé la fin du média (C13-03)

  double speed_ = 1.0;
  // Calage de phase de la vitesse calée (A12-06) : nourri par la position des images neuves sur la grille
  // mesurée des vblanks, seulement quand la vitesse est calée sur l'écran (speed_locked_).
  core::PhaseTrim phase_trim_;
  bool speed_locked_ = false;
  double queue_fill_ = 0.0;  // part récente des présentations qui ont attendu une place en file
  // B13-03 : la file tenue pour pleine, avec hystérésis (entrée au-dessus de 0,6, sortie sous 0,4) : sans
  // elle, un remplissage autour de 0,5 ferait changer le délai visible d'une période à chaque présentation.
  bool queue_full_ = false;
  std::int64_t presented_seq_ = 0;  // présentations réussies (PresentRecord::seq)
};

}  // namespace kirari::app::play
