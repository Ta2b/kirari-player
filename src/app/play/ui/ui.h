// L'interface du lecteur : le contexte Dear ImGui, les événements SDL3 vers ImGui (en pixels de
// la sortie, sans le backend SDL d'ImGui), la police embarquée à l'échelle de l'écran, le thème,
// et l'image de l'interface, recomposée seulement quand Controls le demande.
//
// La souris sur l'image (hors de la barre) : simple clic pause, double clic plein écran, clic
// droit pause, molette volume. Les touches restent au lecteur (input.h), sauf pendant une saisie
// dans l'interface.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/session/input.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/logo.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/next_preview.h"
#include "app/play/ui/seek_previews.h"
#include "app/play/ui/series_card.h"
#include "app/play/ui/skip_offer.h"
#include "app/play/ui/ui_fonts.h"
#include "core/types.h"

struct SDL_Window;
union SDL_Event;
struct ImGuiContext;

namespace kirari::app::play {

class PlaceboScreen;

// Les polices de l'interface, cherchées (fontconfig) et lues sur un thread pendant que l'écran
// s'ouvre : à froid, FcInit bâtit son cache (300 ms pour une centaine de polices) et la police
// japonaise pèse souvent 17 Mo. Elles complètent la police embarquée (ui_fonts.h).
class FontSearch {
 public:
  static FontSearch start();
  // Les polices trouvées, la principale d'abord ; attend la fin de la recherche. Sans thread
  // (refusé par le système), la recherche se fait ici.
  std::vector<FontFile> take();

 private:
  std::unique_ptr<std::vector<FontFile>> found_ = std::make_unique<std::vector<FontFile>>();
  std::jthread thread_;
};

class PlayerUi {
 public:
  // Refus : contexte ImGui impossible (LibraryUnavailable).
  static std::expected<std::unique_ptr<PlayerUi>, Refusal> create(SDL_Window* window, std::string title,
                                                                  FontSearch& fonts);
  ~PlayerUi();
  PlayerUi(const PlayerUi&) = delete;
  PlayerUi& operator=(const PlayerUi&) = delete;

  // Un événement SDL. ImGui le voit ; la souris montre la barre. Les gestes sur l'image vont dans
  // actions. true : l'interface prend l'événement (saisie en cours), le lecteur ne le traite pas.
  bool handle(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions);
  // Recompose l'interface si Controls le demande (au plus ~60 Hz) ; rend ce qu'il faut dessiner.
  // Les clics de l'interface, et le simple clic sur l'image une fois son délai passé, vont dans
  // actions.
  UiFrame frame(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions);
  // Une animation de l'interface en route (barre, menu, cartes) : la boucle revient dans kUiFrameUs au plus.
  bool animating(std::int64_t now_us, bool paused) const {
    return panel_.animating() || controls_.animating(now_us, paused) || motion_noted();
  }
  // L'image de la préparation des moteurs (avant la lecture), recomposée à chaque appel.
  // actions non nul : le menu des paramètres s'y dessine aussi, ses demandes vont dans actions
  // (loading_settings.h).
  const ImDrawData* preparation(std::int64_t now_us, const PrepareView& view,
                                std::vector<Input>* actions = nullptr);
  // Avant une préparation : le menu montre ces réglages, sans la chaîne d'avant (tout ce qui touche à la
  // chaîne demande alors de recharger).
  void preparing(const PlaySettings& settings);
  // L'image de l'écran de bienvenue (first_run.h), recomposée à chaque appel.
  const ImDrawData* welcome(std::int64_t now_us, FirstRunView& view);
  // La navigation au clavier d'ImGui, le temps de l'assistant (A25-14) : Tab et les flèches parcourent les
  // choix, Entrée et Espace les activent, et les lettres ne sont plus des raccourcis du lecteur.
  void set_keyboard_nav(bool on);
  // L'image de l'écran d'accueil (home_view.h) et du menu des paramètres s'il est ouvert ;
  // recomposée à chaque appel. Les réglages changés au menu vont dans actions.
  const ImDrawData* home(std::int64_t now_us, HomeView& view, std::vector<Input>& actions);

  Controls& controls() { return controls_; }
  // Les pistes que les menus de la barre proposent, et celles choisies.
  void set_tracks(TrackMenu tracks);
  // Les réglages en cours et ce que le menu des paramètres propose.
  // `refresh_host` : relire les sorties son et le lecteur par défaut pendant que le menu est ouvert (B23-08).
  void set_settings(const PlaySettings& running, SettingsChoices choices, bool refresh_host = false);
  // L'état du VRR relu en cours de lecture (plein écran) : l'avertissement du mode auto le suit.
  void set_display_vrr(bool capable, bool armed, bool fullscreen) {
    choices_.display_vrr = capable;
    choices_.display_vrr_armed = armed;
    choices_.window_fullscreen = fullscreen;
  }
  // L'interpolation coupée faute de carte (motion_cut.h) : Vidéo > Général le dit ; vide : rendue.
  // Le niveau détecté de la carte (SettingsChoices::machine_tier), que l'Auto suit.
  int machine_tier() const { return choices_.machine_tier; }
  void set_motion_note(std::string note) { choices_.motion_note = std::move(note); }
  void set_running(const PlaySettings& running);
  // B08-04 : la sortie HDR ou SDR et le pic de l'écran ont changé pendant la lecture (système, écran) ; la
  // sortie de Vidéo > Général les suit, sans toucher au reste des choix.
  void set_display_output(bool hdr_output, int auto_peak);
  void set_black_status(std::string status);  // ligne du vrai noir, Vidéo > Général (Affichage)
  void toggle_settings();
  void open_settings();
  // Le nom de la vidéo, en haut de l'image pendant la lecture.
  void set_title(std::string title);
  // Le fichier de la vidéo : les vignettes au survol de la barre le lisent (seek_previews.h).
  void set_file(std::filesystem::path file) {
    previews_.set_file(std::move(file));
    skip_.forget();
    controls_.dismiss_next({});
    series_card_.new_file();
  }
  // Le suivi des listes d'anime (list_tracker.h) : sa carte en haut à gauche et le menu ; nul : aucun.
  void set_lists(std::shared_ptr<ListTracker> lists) { lists_ = std::move(lists); }
  // L'épisode suivant du dossier (rien : pas de carte d'image) ; store : themes.tsv (next_preview.h).
  void set_next_file(std::optional<std::filesystem::path> next, std::filesystem::path store) {
    next_preview_.set(std::move(next), std::move(store));
  }
  // L'épisode que la fin de celui-ci lancera, annoncé dans les dernières secondes ; vide : aucun.
  void set_next_title(std::string title);
  // Les épisodes voisins du dossier (titres), vides s'il n'y en a pas : les boutons ⏮ et ⏭ de la barre.
  void set_episodes(std::string previous, std::string next);
  void close_settings();
  bool settings_open() const { return panel_.is_open(); }
  // Rend les textures de l'interface à l'écran avant qu'il ne soit détruit.
  void release(PlaceboScreen& screen);

 private:
  // Les touches : « Skip », modificateurs, Échap sur une liste, saisie.
  bool handle_key(const SDL_Event& event, std::vector<Input>& actions);
  bool skip_key(const SDL_Event& event, std::vector<Input>& actions);  // Entrée et Échap du bouton « Skip »
  PlayerUi(SDL_Window* window, std::string title);
  void apply_scale();
  bool over_ui() const;
  void begin_frame(std::int64_t now_us);
  // Une image de plus est demandée : entrée, infobulle qui attend, pause en route, menu qui s'anime.
  bool redraw_asked(std::int64_t now_us) const;
  void route_clicks(std::int64_t now_us, std::vector<Input>& actions);
  void follow_text_input();
  SkipOffer skip_;          // « Skip opening » et le passage automatique
  SeriesCard series_card_;  // la série du dossier à confirmer, en haut à gauche
  std::shared_ptr<ListTracker> lists_;
  // La carte de la série, si elle est due ; vrai si elle est à l'écran.
  bool draw_series_card(std::int64_t now_us);
  // Le menu des paramètres par-dessus la vidéo ; ses demandes vont dans actions.
  void draw_panel_over_video(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions);

  SDL_Window* window_;
  std::vector<FontFile> fonts_;  // lues par l'atlas d'ImGui tant que le contexte vit
  ImGuiContext* context_ = nullptr;
  std::unique_ptr<LogoTexture> logo_;  // inscrit auprès du contexte : détruit avant lui
  SeekPreviews previews_;              // sa texture aussi
  NextPreview next_preview_;           // l'image de la carte « Épisode suivant »
  panel::State panel_state_;           // io.UserData du contexte (panel_style.h)
  Controls controls_;
  UiLook look_;
  bool applied_ui_scale_ = false;  // apply_scale a posé le style une première fois
  AccentColor applied_accent_ = AccentColor::Cyan;
  SettingsPanel panel_;
  bool panel_drawn_ = false;  // le panneau était dans la dernière image composée
  PlaySettings running_;
  SettingsChoices choices_;
  bool refresh_host_ = false;  // relire les choix du poste (B23-08)
  std::int64_t refreshed_us_ = 0;
  bool refresh_pending_ = false;  // le menu vient de s'ouvrir : à relire tout de suite
  static constexpr std::int64_t kChoicesRefreshUs = 4'000'000;
  void refresh_choices(std::int64_t now_us);
  bool input_pending_ = false;
  bool close_popups_ = false;  // Échap sur une liste ouverte : elle seule se ferme, au tour suivant (A24-14)
  static constexpr int kSettleFrames = 2;
  int settle_ = 0;  // images encore à recomposer après la dernière entrée
  // Un élément survolé attend son infobulle (immobilité de la souris puis délai d'ImGui) : en pause,
  // l'interface se recompose jusqu'à kTooltipWindowUs après la dernière entrée.
  static constexpr std::int64_t kTooltipWindowUs = 300'000;
  bool hover_waiting_ = false;
  std::int64_t last_input_us_ = 0;
  // L'instant (horloge de l'hôte) de la plus ancienne entrée de l'utilisateur pas encore recomposée, lu sur
  // l'horodatage de SDL : l'attente dans la file d'événements compte (colonne input_us de --stats).
  std::int64_t input_at_us_ = 0;
  void note_input(const SDL_Event& event, std::int64_t now_us);
  void handle_wheel(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions);
  std::int64_t last_busy_frame_us_ = 0;  // la dernière image demandée par une tâche du panneau
  struct Click {
    int button = 0;
    int count = 1;
    std::int64_t at_us = 0;
  };
  // C24-04 : le clic gauche simple attend l'intervalle de double clic avant de mettre en pause, pour
  // qu'un double clic (plein écran) n'arrête pas la lecture entre ses deux clics ; 0 : rien en attente.
  // main.cpp (prepare_libraries) donne le même intervalle au double clic de SDL.
  static constexpr std::int64_t kDoubleClickUs = 300'000;
  std::int64_t pending_pause_us_ = 0;
  std::int64_t last_right_click_us_ = -kDoubleClickUs;
  std::vector<Click> clicks_;  // en attente de l'image ImGui qui dira s'ils touchent l'interface
  float wheel_ = 0.0F;         // crans de molette pas encore rendus en pas de volume
  bool cursor_hidden_ = false;
  bool text_input_ = false;
  bool keyboard_nav_ = false;  // l'assistant : Tab, flèches, Entrée et Espace vont à ImGui (A25-14)
  bool home_ = false;          // l'écran d'accueil est à l'écran : le menu y prend la molette
  bool wizard_ = false;        // l'assistant est à l'écran : ses listes et son cadre défilent à la molette
  std::int64_t last_frame_us_ = 0;
  const ImDrawData* draw_ = nullptr;  // dernière image recomposée, si quelque chose y est visible
  std::uint64_t serial_ = 0;          // compte les recompositions de frame() (UiFrame::serial)
  int bottom_ = 0;                    // hauteur de la barre dans cette image
  int top_ = 0;                       // hauteur du titre
};

}  // namespace kirari::app::play
