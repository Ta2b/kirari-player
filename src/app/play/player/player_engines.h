// Les moteurs d'une lecture : construits (ou lus du cache) puis chargés, la préparation à l'écran,
// et ce qui survit à une réouverture de la chaîne (Player), que lisent aussi la chaîne, l'accueil, les
// moteurs et l'export.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "app/play/engines/backend_library.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_install.h"
#include "app/play/engines/span_auto.h"
#include "app/play/engines/span_int8.h"
#include "app/play/export/screenshot_saver.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_shots.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/windows_hdr.h"
#include "app/play/session/discord_presence.h"
#include "app/play/session/theme_finder.h"
#include "app/play/settings/settings.h"
#include "app/play/system/update_thread.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/loading_settings.h"
#include "app/play/ui/ui.h"
#include "chain/plan/model_choice.h"
#include "core/clock.h"
#include "core/settings.h"
#include "gpu/backend.h"
#include "media/demuxer.h"
#include "prepare/rife_split.h"

namespace kirari::app::play {

// --- État du lecteur (Player) ---

// Un moteur à construire, tel que la préparation le montre.
// Une préparation finie pendant l'ouverture de la chaîne : l'écran de préparation montre celles d'avant,
// étape par étape, pendant la suivante.
struct PreparedStep {
  std::string name;  // « SPAN »
  double seconds = 0.0;
};

struct EngineLabel {
  std::string name;     // « SPAN », « RIFE »
  std::string model;    // nom du modèle
  std::string backend;  // « tensorrt », « vulkan »
  int width = 0;        // entrée du moteur
  int height = 0;
  double expected_s = kDefaultBuildSeconds;
  // Durée annoncée sans construction passée du même modèle (expected_build_seconds) : GMFSS dure bien
  // plus que les autres.
  double first_build_s = kDefaultBuildSeconds;
  // expected_s vient d'une préparation mesurée de ce modèle sur cette machine (build_history.h) : le temps
  // restant se dit ; sinon, l'écran annonce une première préparation, à la durée approximative.
  bool expected_known = false;
  bool tuned = true;  // gpu::ModelSpec::tuned
  // Plus que 0 : le profil de construction descend jusqu'à width - loose_width (libre), la forme du moteur
  // restant width × height. Une forme figée laisse TensorRT plier les calculs de forme en constantes
  // (TemporalFix : 6,5 Go de grilles, temporal_fix_model.h).
  int loose_width = 0;
};

// Instantané demandé (--snapshot) : pris pendant la première construction de moteur qui dure jusqu'à
// at_us, sinon pendant la lecture.
struct SnapshotPlan {
  std::optional<std::filesystem::path> path;
  std::int64_t at_us = 0;
  int frames = 1;
  // Demande l'instantané à l'écran si since_us remonte à at_us ; true s'il vient d'être demandé
  // (une présentation doit suivre, même en pause).
  bool maybe(PlaceboScreen& screen, std::int64_t since_us) {
    if (!path || host_now_us() - since_us < at_us) return false;
    screen.snapshot_next(*path, frames);
    path.reset();
    return true;
  }
  // --pause-at : vrai une fois, quand la lecture atteint son image (pause_reached) ; l'appelant la met en
  // pause.
  std::optional<std::int64_t> pause_at_us;
  bool pause_due(const ControlsView& view) {
    if (!pause_at_us || !pause_reached(view, *pause_at_us)) return false;
    pause_at_us.reset();
    return true;
  }
};

// Ce qui survit à une réouverture de la chaîne : la fenêtre, l'interface, la bibliothèque du
// backend (que l'onglet Moteurs peut changer), les touches et l'instantané d'essai, les pistes
// choisies.
struct Player {
  const PlayOptions& options;
  const PlayerPaths& paths;
  const EngineCatalog& catalog;  // les moteurs téléchargeables (engines.lock)
  PlaceboScreen& screen;
  PlayerUi& ui;
  std::shared_ptr<BackendLibrary> library;
  media::TrackInfo video;
  std::filesystem::path settings_path;
  PlaySettings from_file;  // play.toml au lancement
  PlaySettings started;    // réglages du début de la lecture (options comprises)
  SnapshotPlan snapshot;
  bool details = false;  // Tab pendant une préparation
  std::size_t next_key = 0;
  std::int64_t began_us = 0;
  std::optional<int> audio_track;
  std::optional<std::optional<int>> subtitle_track;
  // Les sous-titres glissés sur la fenêtre pendant cette vidéo : rajoutés à chaque réouverture de la chaîne
  // (A29-03), dans le même ordre, donc aux mêmes numéros.
  std::vector<std::filesystem::path> dropped_subtitles;
  core::Settings engines;               // settings.toml : les moteurs choisis à l'écran de bienvenue
  std::optional<DisplayFacts> display;  // l'écran selon son EDID (OLED ou non)
  std::filesystem::path resume_path;    // mémoire de lecture (resume.h) ; vide : aucune
  bool resumed = false;                 // la lecture reprend là où elle s'était arrêtée : à annoncer
  i18n::Translated notice;              // à annoncer à la prochaine ouverture (moteur changé)
  std::vector<PreparedStep> prepared;   // moteurs construits pour l'ouverture en cours ; vidés à la lecture
  UpdateNews* update_news = nullptr;    // l'avis de version, annoncé quand la vérification répond (C26-09)
  bool quit = false;                    // la dernière ouverture s'est fermée par q ou la fenêtre
  // Réglages d'une réouverture demandée : écrits dans play.toml une fois la chaîne ouverte, pas avant
  // (une chaîne qui ne s'ouvre pas ne doit pas devenir celle du prochain lancement).
  std::optional<PlaySettings> unsaved;
  // Raccourcis de séance (Chain::kept) : ils survivent aux réouvertures de la chaîne de cette vidéo, et
  // tout ce que la lecture écrit dans play.toml passe par with_kept_choices (A08-04).
  KeptChoices kept;
  // La préparation automatique du mode Performance de SPAN (span_auto.h) : elle survit aux réouvertures de la
  // chaîne et s'arrête avec le lecteur.
  SpanJob span_job;
  // La pré-analyse des plans (chain_shots.h) : celle du lecteur, qui survit aux réouvertures de la chaîne
  // et aux vidéos suivantes.
  ShotWork* shots = nullptr;
  // P3.30 : les réouvertures pour une source qui change de taille, de cette vidéo seulement (survivent aux
  // réouvertures de sa chaîne, pas à la vidéo suivante).
  std::deque<std::int64_t> resizes;
  // Les étages refusés ou annulés de la séance (stage_fallback.h) : ceux du lecteur, qui survivent aux vidéos
  // suivantes. Nul : aucun repli, un refus arrête la lecture.
  StageMemory* stages = nullptr;
  ManualTracks* manual_tracks = nullptr;  // play() : les pistes choisies à la main de la séance (B29-11)
  // Une vidéo glissée sur la fenêtre pendant la construction d'un moteur (A08-08) : la préparation s'arrête
  // et la lecture passe à elle.
  std::optional<std::filesystem::path> dropped_video;
  // Le menu des paramètres ouvert pendant la préparation (loading_settings.h) : ce qu'il a demandé.
  LoadingChange loading;
  // Où en était la dernière ouverture de la chaîne quand elle s'est fermée : la relance après une perte du
  // GPU reprend là (A31-02).
  std::int64_t stopped_at_us = 0;
  bool stopped_paused = false;  // et si elle était en pause (C31-01)
  // Un instant sans valeur (kNoPts, le plus petit int64) garde celui d'avant ; un instant négatif vaut 0.
  void stop_at(std::int64_t at_us, bool paused) {
    if (at_us != std::numeric_limits<std::int64_t>::min()) stopped_at_us = at_us < 0 ? 0 : at_us;
    stopped_paused = paused;
  }
  // B31-04 : une perte du GPU relancera le lecteur (pas une seconde perte dans la minute, pas un essai
  // scripté) ; la relance est alors demandée avant le démontage, que le garde de fermeture peut couper.
  bool relaunch_on_loss = false;
  // B08-03 : l'instance de construction des moteurs d'une ouverture (EngineRequest::builder), posée par
  // prepare_chain et rendue à sa fin : elle ne garde pas un contexte CUDA pendant la lecture.
  std::shared_ptr<BackendLibrary::Instance> builder;
  // C08-05 : le backend d'un tour de prepare_chain qui a échoué (un étage refusé), repris par le tour suivant
  // au lieu d'un nouveau contexte CUDA et d'un nouveau runtime TensorRT ; rendu à la fin de prepare_chain.
  BackendLibrary::Instance spare_backend;
  // B08-12 : les moteurs que prepare_engine a chargés pour la préparation en cours (ChainEngines les
  // reprend).
  std::vector<LoadedEngine> loaded_engines;
  // La série de la vidéo en cours sur AniList (series_lookup.h), que partagent les génériques en ligne et
  // Discord : remplacée à la vidéo suivante ; nulle quand aucun des deux ne la veut.
  std::shared_ptr<SeriesLookup> series;
  // L'opening et l'ending de la vidéo en cours cherchés en fond (theme_finder.h) : survit aux réouvertures
  // de sa chaîne, remplacé à la vidéo suivante. Nul : rien à chercher (chapitres de générique, réglage
  // coupé).
  std::unique_ptr<ThemeFinder> themes;
  std::optional<std::filesystem::path>
      theme_neighbour;          // l'épisode à comparer : le suivant, sinon le précédent
  DiscordPresence discord;      // l'épisode montré sur Discord, si le réglage le veut (lot 9)
  ScreenshotSaver screenshots;  // les captures d'écran écrites en fond (touche s)
  WindowsHdr windows_hdr;       // le HDR de Windows allumé le temps de la lecture, rendu à la fin (lot 7)
};

// --- Backend, écran de chargement et refus de préparation ---

// Les messages des backends, sur le canal « backend » du journal.
gpu::BackendLog backend_log();
gpu::BackendInit chain_backend_init(Player& p, const PlaySettings& settings, int order_factor,
                                    bool reference_card);
// Vrai une fois après une ouverture de TensorRT réduite à une seule voie de calcul (C37-04).
bool take_single_lane_notice();

// Une image de la superposition avant une étape bloquante (chargement d'un moteur) : la
// fenêtre dit ce qu'elle attend au lieu de rester noire.
void show_loading(PlaceboScreen& screen, PlayerUi& ui, i18n::Translated label);

// P3.10 : la clé du refus d'une construction annulée par « Annuler et regarder » : la vidéo se rouvre sans
// agrandissement ni interpolation.
inline constexpr std::string_view kWatchNowKey = "engine.watch-now";
// A08-08 : la clé du refus d'une préparation arrêtée par une vidéo glissée (Player::dropped_video).
inline constexpr std::string_view kDroppedVideoKey = "engine.dropped-video";
Refusal dropped_video_refusal();
// Une préparation arrêtée sans refus de l'étage : une vidéo glissée, ou un réglage du menu qui rouvre la
// vidéo (kSettingsChangedKey). Rien n'est retenu contre le moteur.
inline bool preparation_stopped(const Refusal& refusal) {
  return refusal.key == kDroppedVideoKey || refusal.key == kSettingsChangedKey;
}
Refusal settings_changed_refusal();

// --- Préparation des moteurs : SPAN, RIFE, DistilDRBA ---

// Construit (ou lit du cache) puis charge un moteur, la préparation à l'écran. Rien si
// l'utilisateur ferme la fenêtre. lane : la voie où le moteur tournera (ses activations y sont
// posées, gpu/lanes.h) ; le backend revient ensuite sur Upscale.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_engine(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& onnx,
    const gpu::Shape& shape, EngineLabel label, gpu::Lane lane);

// Les chemins SPAN réellement offerts par cette carte, cette source et ce modèle.
SpanVariantCaps span_loading_caps(const Player& p, const gpu::BackendCaps& caps, const ModelChoice& model,
                                  WorkSize work, bool direct_package);

// Le SPAN FP8 choisi dans la liste des modèles (cran Performance, réglage à la main) : sans paquet prêt pour
// cette carte, ces noyaux et cette taille de travail, le lecteur le prépare ici, sur l'écran de chargement,
// comme un moteur qui se construit (la première fois seulement ; une taille nouvelle : une validation d'une
// dizaine de secondes). Rien si l'utilisateur ferme la fenêtre ou quitte ; faux si la préparation échoue ou
// si un reçu l'a déjà refusée (la chaîne prend alors le FP16, la raison au journal).
std::expected<std::optional<bool>, Refusal> prepare_span_fp8(Player& p, const gpu::BackendInit& init,
                                                             const std::filesystem::path& model,
                                                             const std::filesystem::path& models_dir,
                                                             const media::StillReduce& reduce,
                                                             const SpanFp8Context& context);

// RIFE fusionné (kernels/spec/rife_fused.h) pour le modèle rife_onnx à la taille remplie de geometry : le
// modèle coupé en six morceaux (dérivés dans models_dir, un manifeste « .rifefused » les nomme), leurs six
// moteurs construits puis chargés en un seul, qui s'enfile comme le moteur RIFE entier. output : l'image
// (warp bilinéaire ou Catmull-Rom) ou la variante mouvement (flot et masque). Rien si l'utilisateur ferme la
// fenêtre. Refus : la découpe (structure non reconnue, taille que les noyaux ne prennent pas), la
// construction, le chargement ou l'essai de la chaîne ; l'appelant garde alors le RIFE entier.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_rife_fused(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& rife_onnx,
    const std::filesystem::path& models_dir, const kernels::RifeGeometry& geometry,
    prepare::RifeFusedOutput output);
// La sortie du fusionné : le flot et le masque pour la variante mouvement (son warp est celui de l'étage),
// sinon l'image, son warp en Catmull-Rom si cubic_warp (PlaySettings).
constexpr prepare::RifeFusedOutput rife_fused_output(bool motion, bool cubic_warp) {
  if (motion) return prepare::RifeFusedOutput::Motion;
  return cubic_warp ? prepare::RifeFusedOutput::ImageCubic : prepare::RifeFusedOutput::Image;
}

// DistilDRBA fusionné (kernels/spec/drba_fused.h) : si fused n'est pas nul, prepare_distil_drba essaie
// d'abord le graphe coupé en quatre petits moteurs (dérivés dans le dossier des modèles, un manifeste
// « .drbafused » les nomme, leurs quatre moteurs construits puis chargés en un seul, qui s'enfile comme le
// moteur entier) ; tout refus (structure non reconnue, taille que les noyaux ne prennent pas, construction,
// chargement, essai de la chaîne) est noté dans fused->declined et garde le DistilDRBA entier. fused->used :
// le moteur rendu est le fusionné.
struct DrbaFusedUse {
  bool used = false;
  std::string declined;
  std::optional<RefusalCode> refused;  // le fusionné a été essayé et refusé : le code de ce refus (A03-21)
};
// DistilDRBA pour des images de travail work_width × work_height : son graphe, trouvé dans le
// premier de dirs qui l'a, fixé à la taille remplie de RIFE, construit puis chargé. Rien si
// l'utilisateur ferme la fenêtre. Refus : FieldMissing (graphe absent), et ceux de la dérivation
// et du backend. align : le multiple des plans remplis du graphe trouvé (64, ou 128 au demi-flot).
// motion : demandé, la variante « mouvement » (flot et masque, warp après SPAN) : le fusionné la sait, le
// graphe entier la dérive (drba_motion_model) ; en sortie, vrai si le moteur rendu la sert. image_elsewhere :
// l'image du graphe se jouerait à une autre taille que work (variante mouvement estimée plus bas) : sans
// variante dérivable, rien n'est construit à cette taille, le refus de clé kDrbaImageElsewhereKey le dit
// (A08-06). Une construction annulée (« Annuler et regarder ») est rendue telle quelle, sans autre essai.
inline constexpr std::string_view kDrbaImageElsewhereKey = "drba.image-elsewhere";
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_drba(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend,
    std::span<const std::filesystem::path> dirs, int work_width, int work_height, int& align,
    PrecisionTier tier = PrecisionTier::Balanced, DrbaFusedUse* fused = nullptr, bool* motion = nullptr,
    bool image_elsewhere = false);

// --- Lecture du fichier ---

// La lecture du fichier : décodeur du moteur, langues, sortie audio (A16-02) et pistes gardées d'une
// réouverture.
struct ChainEngines;
PipelineConfig pipeline_config(Player& p, const PlaySettings& settings, const std::filesystem::path& file,
                               const ChainEngines& engines);

}  // namespace kirari::app::play
