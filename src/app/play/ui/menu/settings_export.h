// L'onglet Export du menu des paramètres : la chaîne de l'export (les onglets Agrandissement et
// Interpolation, repris des réglages de la lecture), la résolution, le codec, la qualité et le fichier.
// « Exporter » pousse StartExport ; export_run.h fait le reste, la lecture fermée, puis la lecture reprend
// au même endroit.
#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "app/play/export/export_job.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

struct ExportDraft {
  ExportJob job;
  bool chain_set = false;         // job.chain reprise de la lecture à la première ouverture de l'onglet
  std::array<char, 4096> path{};  // le fichier, en UTF-8, en cours de saisie (P3.92 : chemins longs)
  bool path_edited = false;       // tant qu'il ne l'est pas, le nom suit la taille et la fréquence
  std::string named_for;          // la taille et la fréquence du nom proposé
  std::filesystem::path source;   // la vidéo dont l'onglet a repris la chaîne et le nom
  // Ce que le système de fichiers a dit du fichier de sortie (A23-13) : relu quand le chemin ou le codec
  // changent, ou une fois par seconde, pas à chaque image du panneau.
  struct PathCheck {
    std::filesystem::path output;
    std::filesystem::path source;
    exporter::Codec codec = exporter::Codec::Lossless;
    std::string problem;
    bool exists = false;
    std::chrono::steady_clock::time_point at{};
    bool valid = false;
  } check;
  // Le bouton Exporter vit dans le pied du panneau, toujours visible quelle que soit la hauteur de la page :
  // l'onglet prépare la tâche, le pied la lance (export_button).
  struct Ready {
    ExportJob job;
    bool replace = false;  // le fichier existe : le bouton le dit
    bool blocked = true;   // chemin ou taille refusés
  };
  std::optional<Ready> ready;
};

// La pastille « Expérimental » en tête de l'onglet : l'export n'est pas encore au point.
void export_experimental_note();
// Le bouton du pied, quand l'onglet Export est ouvert : rien à tracer avant que l'onglet ait préparé la
// tâche.
void export_button(ExportDraft& draft, std::vector<Input>& actions);
void export_tab(ExportDraft& draft, const PlaySettings& running, const SettingsChoices& choices);

}  // namespace kirari::app::play
