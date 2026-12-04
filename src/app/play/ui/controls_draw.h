// Dessin de la barre de lecture avec Dear ImGui, dans le cadre en cours (ui.cpp l'ouvre et le
// ferme). L'état vit dans Controls ; ce qui est demandé (seek, pause, volume…) revient en Input.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/session/input.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/controls.h"

struct ImTextureData;

namespace kirari::app::play {

// Une vignette prête à dessiner : sa texture, la part qu'elle en occupe (u1, v1) et sa taille en pixels.
struct PreviewTile {
  ImTextureData* texture = nullptr;
  float u1 = 1.0F;
  float v1 = 1.0F;
  float width = 0.0F;
  float height = 0.0F;
};

// Les vignettes au survol de la barre (seek_previews.h). tile demande celle de at_us et rend la plus proche
// déjà prête ; rien tant qu'aucune ne l'est.
class BarPreviews {
 public:
  virtual ~BarPreviews() = default;
  virtual std::optional<PreviewTile> tile(std::int64_t at_us) = 0;
};

struct UiLook {
  float scale = 1.0F;            // échelle de l'écran (densité de pixels × échelle du bureau)
  std::string title;             // nom du fichier, en haut
  std::string next_title;        // l'épisode suivant que la fin lancera (lecture enchaînée), vide sinon
  std::string previous_episode;  // le titre de l'épisode d'avant dans le dossier, vide s'il n'y en a pas
  std::string next_episode;      // celui d'après, même sans lecture enchaînée
  bool remaining_time = false;   // le temps de la barre en temps restant (PlaySettings::remaining_time)
  // « Skip opening » (skip_offer.h) : à l'écran ; seul, barre cachée (1 au début du générique, puis s'efface)
  // ; rempli de 0 à 1 pendant le délai du passage automatique, négatif sans lui.
  bool skip_visible = false;
  float skip_offer = 0.0F;
  float skip_countdown = -1.0F;
  TrackMenu tracks;                 // menus des pistes audio et sous-titres
  bool keep_visible = false;        // le menu des paramètres est ouvert : la barre reste
  BarPreviews* previews = nullptr;  // les vignettes au survol ; nul : réglage coupé ou vidéo sans vignette
  std::optional<PreviewTile> next_image;  // l'image de la carte de l'épisode suivant (next_preview.h)
};

// Hauteur de la barre en bas de l'écran, en pixels : les sous-titres passent au-dessus quand elle
// est visible.
float controls_height(float scale);
// Hauteur du titre en haut de l'écran, en pixels : les lignes de mesure passent dessous.
float title_height(float scale);

// Ce que la superposition montre avant la lecture, pendant la préparation des moteurs : une fine
// barre à la place de la barre de progression, un libellé court et le pourcentage ; les détails
// (étape, temps, moteur) seulement avec les statistiques.
struct PrepareView {
  i18n::Translated label;            // « Préparation du moteur SPAN »
  std::optional<float> fraction;     // rien : durée inconnue (chargement), barre sans pourcentage
  std::string steps;                 // « Prêts : SPAN 0:42 », les préparations finies avant celle-ci
  std::vector<std::string> details;  // affichés avec les statistiques (Tab)
  bool show_details = false;
  // Non nul : le bouton « Annuler et regarder », qui le met à vrai (P3.10).
  bool* watch_now = nullptr;
  // Non nul : le bouton « Paramètres », qui le met à vrai ; le menu s'ouvre sur la préparation
  // (loading_settings.h).
  bool* open_settings = nullptr;
};
void draw_preparation(const PrepareView& view, const UiLook& look, std::int64_t now_us);

// Dessine la barre, le titre et le message bref s'ils sont visibles ; rend true si quelque chose
// l'est. Les tailles sont en pixels de la sortie, multipliées par look.scale.
bool draw_controls(Controls& controls, const ControlsView& view, const UiLook& look, std::int64_t now_us,
                   std::vector<Input>& actions);

}  // namespace kirari::app::play
