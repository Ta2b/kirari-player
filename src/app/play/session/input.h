// Touches SDL3 vers les commandes du lecteur : la carte de core/keys.h (espace, flèches…),
// plus les touches de la tranche verticale que core::Action ne porte pas encore : « f » (plein
// écran), Échap (quitter le plein écran), « q » (quitter), « m » (muet), haut et bas (volume),
// « j » (sous-titres suivants), « a » (piste audio suivante), « p » (paramètres),
// Page précédente et Page suivante (chapitre suivant et précédent, comme dans mpv).
// L'interface (ui.h) rend les mêmes actions.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <variant>

#include <SDL3/SDL_events.h>

#include "app/play/export/export_job.h"
#include "app/play/settings/settings.h"
#include "core/engines.h"
#include "core/keys.h"
#include "core/messages.h"

namespace kirari::app::play {

struct ToggleFullscreen {};
struct LeaveFullscreen {};
struct ToggleMute {};
struct VolumeStep {
  float delta = 0.0F;
};
struct SelectAudio {
  int track = -1;  // index du flux
};
struct SelectSubtitles {
  std::optional<int> track;  // rien : sous-titres désactivés
};
struct CycleAudio {};
// Chapitre suivant (+1) ou précédent (−1) : Page précédente et Page suivante, comme dans mpv.
struct StepChapter {
  int direction = 1;
};
struct CycleSubtitles {};
// Un fichier glissé sur la fenêtre (P3.85) : une vidéo (video_extensions(), la seule table des extensions),
// des sous-titres (.ass, .ssa, .srt) ou autre chose.
enum class DropKind : std::uint8_t { Video, Subtitles, Other };
struct Dropped {
  std::filesystem::path path;
  DropKind kind = DropKind::Other;
};
// Décalage des sous-titres (P3.72) : « z » −100 ms, « x » +100 ms, comme mpv ; du son avec audio (P3.79).
struct SubtitleDelayStep {
  int delta_ms = 0;
  bool audio = false;
};
struct ToggleSettings {};
// Épisode suivant (+1) ou précédent (−1) du dossier (episodes.h) : « n » et Maj + « n ».
struct StepEpisode {
  int direction = 1;
  bool restart_first = false;  // le bouton « précédent » : d'abord le début de l'épisode (après 3 s)
};
// Le temps de la barre : durée totale ou temps restant, au clic (retenu dans play.toml).
struct ToggleRemainingTime {};
// Passer le générique (opening ou ending) : « o ».
struct SkipCredits {};
// Capture d'écran en PNG (lot 5), comme mpv : « s » avec les sous-titres, Maj + « s » sans.
struct TakeScreenshot {
  bool subtitles = true;
};
// Réglages du menu des paramètres : en direct, ou confirmés pour rouvrir la chaîne.
struct ApplySettings {
  PlaySettings settings;
  bool reopen = false;
};
// « Appliquer (redémarre le lecteur) » : un réglage posé au lancement (settings.h : ChangeCost::Restart). Les
// réglages s'écrivent dans play.toml, puis le lecteur se relance sur la vidéo, au même endroit.
struct RestartPlayer {
  PlaySettings settings;
};
// Vidéo > Général, moteur : la chaîne sur un autre moteur installé (engine_switch.h), ou l'écran des
// moteurs rouvert ; la chaîne se rouvre ensuite au même endroit.
struct UseEngine {
  core::EngineId id = core::EngineId::Vulkan;
};
// Lire un autre fichier à cet instant, en pause ou non, ou l'accueil (file vide). Le panneau des paramètres
// reste ouvert.
struct PlayFile {
  std::filesystem::path file;
  std::int64_t start_us = 0;
  bool paused = false;
};
struct OpenEngineScreen {
  bool wizard = false;  // Vidéo > Général > « Relancer l'assistant » : les huit écrans, pas seulement
                        // les moteurs
};
using EngineChange = std::variant<UseEngine, OpenEngineScreen>;
// Onglet Export : la lecture se ferme, l'export se fait (export_run.h), puis la lecture reprend.
struct StartExport {
  ExportJob job;
};
// « Lancer la calibration » pendant la lecture (P3.12) : la lecture se ferme et libère la mémoire vidéo, la
// calibration mesure, puis la lecture reprend avec la chaîne trouvée.
struct StartCalibration {};
// « Réessayer » (décision 10) : les étages refusés ou annulés sont oubliés, la chaîne se rouvre au même
// endroit telle qu'elle est demandée (stage_fallback.h).
struct RetryStages {};
using Input = std::variant<Command, ToggleFullscreen, LeaveFullscreen, ToggleMute, VolumeStep, SelectAudio,
                           SelectSubtitles, CycleAudio, CycleSubtitles, SubtitleDelayStep, StepChapter,
                           StepEpisode, SkipCredits, TakeScreenshot, ToggleRemainingTime, ToggleSettings,
                           ApplySettings, RestartPlayer, UseEngine, OpenEngineScreen, StartExport, PlayFile,
                           StartCalibration, RetryStages>;

// L'action d'un événement SDL, ou rien. Fermer la fenêtre vaut cmd::Quit.
std::optional<Input> input_of(const SDL_Event& event, const core::KeyMap& keys);

// La touche neutre de core d'un code de touche SDL, ou rien pour une touche sans équivalent.
std::optional<core::Key> key_of(SDL_Keycode key);

}  // namespace kirari::app::play
