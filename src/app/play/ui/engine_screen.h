// L'assistant (first_run.h) dans la fenêtre du lecteur : au premier lancement, avec --first-run, ou relancé
// pendant la lecture depuis les paramètres ; puis settings.toml écrit. Et la bibliothèque du backend qui en
// découle, le moteur préféré des réseaux essayé en premier (engine_switch.h).
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "app/play/engines/backend_library.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/player_engines.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/ui.h"
#include "core/engines.h"
#include "core/settings.h"
#include "gpu/backend.h"

namespace kirari::app::play {

struct EngineScreen {
  PlaceboScreen& screen;
  PlayerUi& ui;
  const PlayOptions& options;
  const PlayerPaths& paths;
  std::filesystem::path engines_path;  // settings.toml
  bool restart_wizard =
      false;  // rouvert depuis les paramètres : l'assistant en entier, depuis le premier écran
};

// L'assistant jusqu'à « Terminer », puis settings.toml. during_playback : relancé pendant la lecture
// (« Annuler » n'y change rien). false : l'utilisateur a fermé la fenêtre.
std::expected<bool, Refusal> run_engine_screen(const EngineScreen& s, core::Settings& engines,
                                               bool during_playback, std::size_t& next_key,
                                               SnapshotPlan& snapshot);

// L'attente entre deux images de l'écran de bienvenue (A25-15) : 16 ms tant qu'un événement vient d'arriver
// ou qu'un essai (--keys, --snapshot) attend son heure, 250 ms après une seconde sans événement.
std::int32_t welcome_wait_ms(std::int64_t since_event_us, bool scripted);

// La calibration de la machine sur cette fenêtre, une barre de chargement et « Annuler et regarder » : les
// réglages calibrés, base tel quel si elle échoue ou s'annule, rien si la fenêtre se ferme.
std::optional<PlaySettings> calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                                const std::filesystem::path& data_dir, PlaySettings base);

// Les bibliothèques de backend livrées avec le lecteur ou de l'arbre de construction (présentes ou non).
std::vector<std::filesystem::path> backend_candidates(const PlayerPaths& paths);

// Les moteurs des réseaux dont la bibliothèque est sur le poste, pour l'encadré Moteur.
std::vector<core::EngineId> installed_switchable(const PlayerPaths& paths);

// La bibliothèque pour les moteurs choisis, celle du moteur préféré essayée en premier ; Vulkan
// reste le recours (BackendLibrary::choose).
std::expected<std::shared_ptr<BackendLibrary>, Refusal> open_backend(const PlayerPaths& paths,
                                                                     const core::Settings& engines,
                                                                     const gpu::BackendInit& probe);

// Ce que les paramètres ont demandé, entre deux ouvertures de la chaîne : le moteur des réseaux changé, ou
// l'assistant relancé ; puis la bibliothèque rouverte (l'ancienne reste si aucune ne s'ouvre) et p.notice
// dit le résultat. false : l'utilisateur a fermé la fenêtre.
std::expected<bool, Refusal> handle_engine_change(Player& p, const EngineChange& request);

// La ligne de l'onglet quand le moteur préféré a refusé ce GPU et qu'un autre le remplace ; vide sinon.
// A37-08 : TensorRT refusé, le pilote relu dit pourquoi (trop ancien, ou NVK).
std::string fallback_note(const core::Settings& engines, const std::filesystem::path& library,
                          const GpuFacts& gpu, std::optional<RefusalCode> refused = std::nullopt);

}  // namespace kirari::app::play
