// Petits pas de play() (player.cpp) : la machine que l'ouverture lit et celle vue de l'écran, la relance
// après perte du GPU, la reprise lue hors de la fenêtre, la chaîne refaite pour un nouvel écran.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/engines/backend_library.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/calibrated_chain.h"
#include "chain/plan/gpu_tier.h"
#include "core/engines.h"
#include "core/settings.h"

namespace kirari::app::play {

struct PlayerPaths;

// Ce que l'ouverture d'une vidéo lit de la machine pour le préréglage : sa tranche (la mesure de bench.toml
// si elle est de cette carte et de ce moteur, sinon l'estimation), l'exploration du banc et ses unités
// matricielles. Un essai du benchmark (bench_level) impose son niveau (ou l'estimé), sans exploration ni
// calibration ni réglage de play.toml (chosen passe en Auto), et joue la chaîne que l'Auto jouera à ce
// niveau : sans unités matricielles, ArtCNN C4F16 à la place de SPAN, comme la calibration
// (calibration_models).
struct OpeningMachine {
  Tier tier = Tier::Normal;
  const BenchResult* explored = nullptr;  // dans measured
  bool bench = false;
  bool matrices = true;
};
OpeningMachine opening_machine(const GpuFacts& here, const std::optional<BenchResult>& measured, bool on_cuda,
                               PlayOptions& file_options, PlaySettings& chosen);
// La machine vue de l'écran où est la fenêtre : à l'ouverture, et quand elle change d'écran (B29-01).
// explored : l'exploration du banc quand elle vaut pour cette carte ; calibrated : la calibration de l'écran
// ; matrices : Machine::matrices.
Machine machine_of(SDL_Window* window, Tier tier, const BenchResult* explored,
                   std::optional<CalibratedChain> calibrated, bool matrices);
// A31-02 : la relance après une perte du GPU, sauf une seconde dans la minute.
bool relaunch_allowed(bool lost_recently, std::int64_t launched_s);
// B29-08 : weakly_canonical et file_size sur un partage lent, hors du thread de la fenêtre.
std::optional<std::int64_t> resume_from(const std::filesystem::path& store,
                                        const std::filesystem::path& file);
// La machine à laquelle une calibration se compare (A25-02, A07-05), écran compris (hauteur et fréquence,
// C37-08).
CalibrationHost calibration_host(const GpuFacts& here, SDL_Window* window, const BackendLibrary* library,
                                 const std::optional<core::EngineId>& opened_for,
                                 const core::Settings& engines, const PlayerPaths& paths);
// B29-01 : la chaîne du préréglage pour le nouvel écran ; Personnalisé reste tel quel (apply_preset). Un
// raccourci de séance (Ctrl+I) garde son interpolation.
PlaySettings rederived(const PlaySettings& settings, const Machine& machine, const core::SourceInfo& source,
                       const PlayOptions& file_options, const KeptChoices& kept);

}  // namespace kirari::app::play
