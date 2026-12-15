// Le menu des paramètres, à la manière de Dolphin : un panneau à droite de l'écran, redimensionnable par ses
// bords, une colonne de cinq catégories (Général, Vidéo, Audio, Langues, Export) et, dans chacune, des
// onglets (settings_pages). Chaque onglet range ses réglages dans des encadrés titrés, les réglages rares
// sous « Avancé », en bas, toujours visibles. Les réglages en direct s'appliquent pendant qu'on les change
// (le panneau s'efface pendant qu'on tient un curseur) ; ceux qui demandent de recharger la vidéo ou de
// relancer le lecteur attendent « Appliquer », sous un encadré qui dit ce qui sera fait (settings.h :
// change_between).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/menu/panel_size.h"
#include "app/play/ui/menu/settings_history.h"
#include "app/play/ui/menu/settings_system.h"
#include "chain/plan/calibrated_chain.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/precision.h"
#include "core/clock.h"
#include "core/engines.h"
#include "media/track.h"

struct ImGuiWindow;

namespace kirari::app::play {

struct ExportDraft;       // settings_export.h
struct MachineNote;       // settings_bench_results.h
struct SubtitleSyncNote;  // settings_languages.h
struct ListsNote;         // settings_online.h
class ListTracker;        // list_tracker.h

// Ce que le panneau propose, fixé par le lecteur.
struct SettingsChoices {
  std::filesystem::path luts_dir;   // les .cube de l'utilisateur (look_catalog.h)
  std::vector<std::string> models;  // fichiers SPAN du dossier des modèles
  std::string default_model;        // celui qu'un nom vide désigne
  int source_width = 0;             // la vidéo lue (onglet Export)
  int source_height = 0;            // la réduction n'a de sens que sous cette hauteur
  double source_fps = 0.0;          // images par seconde de la source ; 0 : inconnues
  bool source_hdr = false;          // la vidéo est PQ ou HLG : pas de grade anime (Couleurs grisées)
  media::Rational source_rate;      // la même, exacte (nom et fréquence de l'export)
  double display_hz = 0.0;          // fréquence de l'écran ; 0 : inconnue
  bool display_vrr = false;         // l'écran sait le VRR (vrr_capable)
  bool display_vrr_armed = false;   // le système l'a armé en ce moment
  bool display_oled = false;        // l'EDID dit OLED (vrai noir, soin de la barre)
  bool window_fullscreen = false;   // KDE n'arme le VRR qu'en plein écran
  bool rife_available = false;      // une interpolation possible : RIFE, DistilDRBA
  // Les crans de précision (precision.h) que le poste rend : Équilibre toujours ; Qualité selon le moteur.
  TierSupport span_tiers;              // pour le modèle SPAN en cours (span_variants.h)
  bool distil_drba_available = false;  // le graphe de DistilDRBA
  bool gmfss_available = false;        // les deux graphes de GMFSS union, sur un moteur qui les fait tourner
  bool gmfss_loaded = false;           // le moteur chargé sur la chaîne active, indépendamment des fichiers
  int gmfss_only_auto_cap = 0;         // en i/s, pour le GMFSS seul chargé ; 0 sans lui
  bool rife_loaded = false;            // moteur RIFE chargé : ×N en direct
  // La chaîne ouverte (chain_shape.h) : un facteur, Auto ou Rapide qui demandent un autre anneau ou un autre
  // ordre du warp attendent « Appliquer ». Rien : à l'accueil, aucune chaîne.
  std::optional<OpenedChain> opened;
  bool no_video = false;  // l'accueil : aucune vidéo, rien à recharger, un réglage passe tout de suite
  const OpenedChain* chain() const { return opened ? &*opened : nullptr; }
  std::vector<std::string> rife_models;  // fichiers RIFE du dossier du modèle par défaut
  std::string default_rife_model;        // celui qu'un nom vide désigne
  std::string rife_folder;               // le dossier des modèles RIFE (et de DistilDRBA)
  std::function<void(SettingsChoices&, const PlaySettings&)> refresh_motion_models;
  bool tensor_cores = false;  // une NVIDIA RTX (GpuFacts) : les conseils de card_advice.h
  // Sans unités matricielles (gpu_facts.h : matrix_units), SPAN et GMFSS ne tiennent pas la lecture : l'Auto
  // prend ArtCNN C4F16 (auto_config.h : Machine::matrices) et le menu les signale. Faux à l'export, hors
  // temps réel.
  bool slow_networks = false;
  bool hdr_output = true;                       // l'écran reçoit du PQ (sinon ni HDR natif ni grade)
  int auto_peak = 0;                            // pic automatique de l'écran, en nits
  std::vector<core::EngineId> switchable;       // moteurs de SPAN et RIFE installés (engine_switch.h)
  std::optional<core::EngineId> engine_in_use;  // celui de la bibliothèque chargée
  std::string engine_note;                      // le moteur préféré a refusé ce GPU : pourquoi
  std::string display_text;                     // l'écran selon son EDID (display_edid.h : describe)
  std::filesystem::path source_file;            // le fichier lu : l'export se propose à côté
  std::filesystem::path subtitle_file;          // les sous-titres externes choisis : « Caler sur l'audio »
  std::shared_ptr<ListTracker> lists;           // le suivi des listes d'anime, en lecture ; nul sinon
  std::string black_status;                     // seuils du vrai noir en cours
  // Vidéo > Général (auto_config.h) : la machine telle que le préréglage Auto la voit.
  int machine_tier =
      2;  // la tranche (gpu_tier.h : Tier, 0 à 4), estimée ou mesurée par « Calibrer cette machine »
  // La tranche estimée d'après le nom de la carte (estimate_tier), sans bench.toml : celle dont une
  // calibration prend ses modèles, quel que soit le bouton qui la lance (assistant, lecture, panneau,
  // B07-10).
  int estimated_tier = 2;
  int display_height = 0;  // hauteur de l'écran en pixels ; 0 : inconnue
  int display_width = 0;   // sa largeur ; 0 : inconnue (16:9 supposé)
  // Ce que la machine a mesuré, tel que le lecteur le passe à apply_preset à l'ouverture d'une vidéo
  // (A23-03) : choisir « Auto » au panneau doit donner la même chaîne. calibrated : Auto suit la calibration
  // de l'assistant (calibration.toml) sur cette carte et cet écran ; explored_* : ce que l'exploration du
  // benchmark a trouvé (bench.toml), pour cette carte et ce pilote.
  std::optional<CalibratedChain> calibrated;
  CalibrationHost calibration_host;  // la machine à laquelle le tableau du banc compare sa mesure
  int explored_work_height = 0;
  std::string explored_rife_model;
  std::string gpu_name;           // la carte
  std::vector<std::string> gpus;  // toutes les cartes du système : le choix n'est montré qu'à partir de deux
  struct AudioOut {
    std::string name;
    int channels = 0;
    bool is_default = false;
  };
  std::vector<AudioOut> audio_outputs;    // les appareils de sortie du système (audio/devices.h)
  bool default_player_is_kirari = false;  // Kirari est déjà le lecteur des vidéos (xdg-mime, Linux)
  PlayerPlace place;  // l'exécutable et le dossier de l'utilisateur (Général > Application)
  // Les étages que la chaîne joue sans eux, ou à un autre cran, et pourquoi (stage_fallback.h) : la page
  // Vidéo > Général l'affiche avec « Réessayer ». Vide : la chaîne demandée tourne.
  std::string stage_note;
  // L'interpolation coupée faute de carte pour cette vidéo (motion_cut.h), avec le même « Réessayer ». Vide :
  // elle n'est pas coupée.
  std::string motion_note;
  // L'opening et l'ending de la vidéo en cours, pour Général > Application (« This video: opening 1:32–3:02,
  // ending 21:02–22:32 ») ; vide : aucun connu.
  std::string themes_note;
  std::filesystem::path settings_dir;  // le dossier de play.toml, bench.toml, settings.toml
  std::filesystem::path bench_clip;    // la séquence du banc (paths::bench_clip)
};

// Un onglet des réglages (settings_panel.cpp) : ce qu'il dessine, sa catégorie (la colonne de gauche) et son
// nom. Une catégorie d'un seul onglet n'a pas de rangée d'onglets.
enum class Page : std::uint8_t {
  Application,
  Statistics,
  Online,
  VideoGeneral,
  Upscaling,
  Interpolation,
  Image,
  Audio,
  Languages,
  Export
};
struct SettingsPage {
  Page id;
  const char* category;
  const char* name;
};
// Tous les onglets, dans l'ordre de l'écran (les catégories se déduisent du changement de `category`).
std::span<const SettingsPage> settings_pages();

// Un champ de dossier du menu (folder_field : le dossier des moteurs, celui des captures) : le texte en cours
// de saisie, repris du réglage à chaque ouverture du menu (P5.27 : porté par SettingsPanel, pas par un tampon
// statique).
struct FolderField {
  std::array<char, 4096> text{};  // la longueur d'un chemin (kMaxFolderBytes) : rien n'est coupé en silence
  std::string committed;          // la valeur du réglage que le champ a reprise ou validée en dernier
  std::string problem;            // pourquoi la saisie n'a pas été prise ; vide : rien à dire
  bool read = false;
};

// Ce qu'il y a derrière le menu. Une vidéo : il se déplace, se redimensionne et s'efface pendant qu'on tient
// un réglage en direct, pour la laisser voir. Un écran du lecteur (l'accueil sans vidéo, la construction d'un
// moteur) : rien à voir derrière, il garde une place fixe à droite, qui laisse la carte de l'écran visible,
// et reste opaque.
enum class PanelBackdrop : std::uint8_t { Video, Screen };

class SettingsPanel {
 public:
  SettingsPanel();
  ~SettingsPanel();
  SettingsPanel(const SettingsPanel&) = delete;
  SettingsPanel& operator=(const SettingsPanel&) = delete;

  void open(const PlaySettings& running) {
    open_ = true;
    appear_.follow(true, host_now_us());
    draft_ = running;
    seen_ = running;
    history_.reset(running);
    engine_draft_.reset();
  }
  // Ferme, et arrête un calage des sous-titres en cours (settings_languages.h).
  void close();
  bool is_open() const { return open_; }
  // Ouvert : ses bords gauche et droit à l'image précédente (l'écran d'accueil se pose à côté).
  std::optional<PanelSpan> span() const {
    return open_ && span_.right > 0.0F ? std::optional(span_) : std::nullopt;
  }
  // Ouvert : la place des messages brefs dans son pied, à l'image précédente.
  std::optional<ToastSlot> toast_slot() const {
    return open_ && toast_slot_.right > toast_slot_.left ? std::optional(toast_slot_) : std::nullopt;
  }
  // Une tâche tourne dans le panneau (optimisation, préparation) : des images régulières, même en pause.
  bool busy() const;
  // Il y a quelque chose à dessiner : le panneau ouvert, ou qui s'efface après sa fermeture.
  bool wants_draw() const { return open_ || appear_.moving(host_now_us()); }
  // Une apparition, une disparition ou un changement de page en cours (motion.h) : une image par tour.
  bool animating() const {
    const std::int64_t now = host_now_us();
    return appear_.moving(now) || page_motion_.moving(now);
  }

  struct Result {
    std::optional<PlaySettings> live;     // à appliquer tout de suite
    std::optional<PlaySettings> reopen;   // confirmé : rouvrir la chaîne avec ces réglages
    std::optional<PlaySettings> restart;  // confirmé : écrire ces réglages et relancer le lecteur
  };
  // Dessine le panneau dans le cadre ImGui en cours (s'il est ouvert).
  Result draw(const PlaySettings& running, const SettingsChoices& choices, float scale,
              std::vector<Input>& actions, PanelBackdrop backdrop);

 private:
  // La colonne des catégories, les onglets de la catégorie, le corps de l'onglet choisi, puis le pied du
  // panneau (annuler, appliquer) : draw les assemble.
  void draw_categories(float scale);
  void scroll_categories();  // la molette sur la colonne : une catégorie par geste (B23-10)
  // Pose la place de la fenêtre du panneau pour l'image (fixe ou choisie, selon ce qu'il y a derrière) ;
  // rend ses drapeaux ImGui.
  int place(float scale, PanelBackdrop backdrop);
  void draw_tabs();
  void draw_page(const PlaySettings& running, const SettingsChoices& choices, std::vector<Input>& actions,
                 Result& result, bool& delay_held, bool& sub_delay_held);
  void draw_sliding_page(const PlaySettings& running, const SettingsChoices& shown,
                         std::vector<Input>& actions, Result& result, bool& delay_held, bool& sub_delay_held,
                         float footer, float scale, std::int64_t now);
  void grow(bool fixed, float appeared) const;
  // « Annuler : Modèle » et « Rétablir », qui disent le réglage qu'ils reprennent (settings_history.h).
  void draw_undo_redo();
  void draw_footer(const PlaySettings& running, const SettingsChoices& choices, const PlaySettings& before,
                   bool delay_held, bool sub_delay_held, std::vector<Input>& actions, Result& result);
  // Ce qui passe sans « Appliquer » (sans vidéo : presque tout).
  PlaySettings applied_now(const PlaySettings& running, const SettingsChoices& choices) const;
  // Le texte du bandeau « Appliquer » et ce que le bouton fera ; vide quand rien n'attend.
  void measure_pending(const PlaySettings& running, const SettingsChoices& choices);

  bool open_ = false;
  Appear appear_{380'000, 200'000};      // l'ouverture (il grandit) et la fermeture (il rentre)
  const ImGuiWindow* window_ = nullptr;  // sa fenêtre ImGui, pour l'agrandir (window_motion.h)
  Appear page_motion_{320'000};          // la page qui paraît quand on en change, en glissant
  std::array<float, 2>
      page_from_{};   // d'où elle arrive : (0, ±1) une autre catégorie, (±1, 0) un autre onglet
  Spring highlight_;  // le fond d'accent de la colonne, en rangées : il glisse, un rien élastique
  bool highlight_set_ = false;
  Spring tab_left_;   // le trait sous l'onglet choisi, ses deux bouts : il glisse d'un onglet à
  Spring tab_right_;  // l'autre, en s'étirant (le bout de tête part avant celui de queue)
  int tab_category_ = -1;
  std::vector<float> hover_;  // le survol de chaque catégorie, 0 à 1 (fondu)
  int shown_page_ = -1;
  PlaySettings draft_;       // ce que montre le panneau ; diffère de running pour ce qui attend « Appliquer »
  PlaySettings seen_;        // running au tour précédent
  SettingsHistory history_;  // annuler / rétablir, sans ce que le lecteur change seul (settings_history.h)
  PlaySettings before_;      // le brouillon au début de l'image (B23-09)
  float wheel_ = 0.0F;       // la molette cumulée sur l'arbre (une page par geste, B23-10)
  float wheel_idle_s_ = 0.0F;
  bool wheel_locked_ = false;
  int page_ = 3;        // l'onglet affiché (settings_panel.cpp : kPages) ; Vidéo > Général à l'ouverture
  int select_tab_ = 2;  // l'onglet que la rangée doit sélectionner à l'image suivante ; -1 : celui du clic
  float alpha_ = 1.0F;  // l'opacité du panneau : il s'efface pendant qu'on tient un curseur en direct
  PanelSize size_;      // la place choisie pendant une vidéo ; l'accueil ne la change pas
  PanelBackdrop backdrop_ = PanelBackdrop::Video;  // celui de l'image précédente
  ToastSlot toast_slot_;                           // le pied à droite d'Annuler et Rétablir
  PanelSpan span_;                                 // les bords du panneau à l'image précédente
  std::array<int, 8> category_page_{-1, -1, -1, -1, -1, -1, -1, -1};  // le dernier onglet de chaque catégorie
  std::string pending_text_;  // le texte du bandeau « Appliquer » de l'image, vide s'il n'y en a pas (C23-02)
  ChangeCost pending_cost_ = ChangeCost::None;  // Reopen ou Restart : ce que fera « Appliquer »
  FolderField screenshots_folder_;              // Général > Application > Avancé : le dossier des captures
  std::optional<core::EngineId> engine_draft_;  // moteur choisi dans Vidéo > Général, pas appliqué
  std::unique_ptr<ExportDraft> export_;         // l'onglet Export, gardé d'une ouverture à l'autre
  SystemNote system_;                           // le lecteur par défaut : sa dernière action
  UpdateNote updates_;                    // Général > Application : la vérification en cours ou son résultat
  std::unique_ptr<MachineNote> machine_;  // Vidéo > Général : les résultats de la calibration
  std::unique_ptr<SubtitleSyncNote> sync_;  // Langues > Sous-titres : « Caler sur l'audio »
  bool lists_busy() const;
  std::unique_ptr<ListsNote> lists_;  // Général > Application > Avancé : les connexions aux listes
};

}  // namespace kirari::app::play
