// Une ouverture de la chaîne (player_run.cpp) : moteurs, HDR, threads, session et boucle de
// main, jusqu'à la fin du fichier, q, ou un réglage qui demande de la rouvrir. Interne au lecteur :
// player.cpp enchaîne les ouvertures ; stopped_preparation est dans ui/loading_settings.cpp.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/engines/engine_switch.h"
#include "app/play/export/export_job.h"
#include "app/play/player/player_engines.h"
#include "app/play/settings/settings.h"
#include "core/types.h"

namespace kirari::app::play {

// Fin d'une ouverture de la chaîne : la lecture est finie (rien), ou le menu demande de la rouvrir
// avec ces réglages à cette position.
struct Reopen {
  PlaySettings settings;
  std::int64_t position_us = 0;
  bool paused = false;                  // la lecture était en pause : elle le reste
  std::optional<EngineChange> engines;  // onglet Moteurs : à faire avant de rouvrir
  std::optional<ExportJob> export_job;  // onglet Export : à faire avant de rouvrir
  bool calibrate = false;               // « Refaire le banc » : la calibration avant de rouvrir
  bool restart = false;  // un réglage posé au lancement (RestartPlayer) : play.toml écrit, puis la relance
  std::optional<std::filesystem::path> next_file;  // fichier glissé sur la fenêtre : le lire à la place
                                                   // (vide : l'accueil)
  std::optional<std::int64_t> next_start_us;       // l'instant où l'ouvrir (PlayFile) ; rien : la reprise
  bool next_paused = false;                        // l'ouvrir en pause (PlayFile)
  // L'assistant a écrit play.toml : rien à y réécrire, la vidéo rouverte le relit (A25-01).
  bool settings_written = false;
  // B29-01 : la fenêtre a changé d'écran ; le préréglage refait la chaîne pour lui (hauteur de travail,
  // multiplicateur) avant de rouvrir.
  bool rederive = false;
};

// Une préparation arrêtée sans refus de l'étage (player_engines.h : preparation_stopped) : la réouverture qui
// suit, vers la vidéo glissée (A08-08) ou avec les réglages du menu (loading_settings.h) ; rien sinon.
std::optional<Reopen> stopped_preparation(Player& p, const Refusal& refusal, const PlaySettings& settings,
                                          std::int64_t start_us, bool start_paused);

// Une ouverture de la chaîne : moteurs, HDR, threads, session et boucle de main, jusqu'à la
// fin du fichier, q, ou un réglage qui demande de la rouvrir. start_paused : la lecture rouverte
// attend l'utilisateur sur sa première image.
std::expected<std::optional<Reopen>, Refusal> run_chain(Player& p, PlaySettings settings,
                                                        std::int64_t start_us, bool start_paused = false);

}  // namespace kirari::app::play
