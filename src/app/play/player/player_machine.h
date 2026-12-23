// Small steps of play() (player.cpp): the machine the opening reads and the one seen from the screen, the
// relaunch after a GPU loss, the resume point read off the window, the chain rebuilt for a new screen.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/backend_library.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/settings/settings.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/calibrated_chain.h"
#include "chain/plan/gpu_tier.h"
#include "core/engines.h"
#include "core/settings.h"

namespace kirari::app::play {

struct PlayerPaths;

// What the opening of a video reads from the machine for the preset: its tier (the bench.toml measurement if
// it is from this card and this engine, otherwise the estimate), the benchmark's exploration and its matrix
// units. A benchmark run (bench_level) imposes its level (or the estimated one), without exploration,
// calibration or play.toml setting (chosen goes to Auto), and plays the chain Auto will play at that level:
// without matrix units, ArtCNN C4F16 in place of SPAN, like the calibration (calibration_models).
struct OpeningMachine {
  Tier tier = Tier::Normal;
  const BenchResult* explored = nullptr;  // in measured
  bool bench = false;
  bool matrices = true;
  bool fast_precision = true;  // the engines' precision, fixed until the next launch
};
OpeningMachine opening_machine(const GpuFacts& here, const std::optional<BenchResult>& measured, bool on_cuda,
                               PlayOptions& file_options, PlaySettings& chosen);
// The machine as seen from the screen the window is on: at opening, and when it changes screen. explored: the
// benchmark's exploration when it holds for this card; calibrated: the screen's calibration; matrices:
// Machine::matrices; on_cuda: Machine::on_cuda.
Machine machine_of(SDL_Window* window, Tier tier, const BenchResult* explored,
                   std::optional<CalibratedChain> calibrated, bool matrices, bool on_cuda);
// The machine for the engine that plays now (now.on_cuda): the library opened for the video, then the Vulkan
// a refused kernel verdict moves the chain to. Its tier and exploration follow that engine; a benchmark run
// keeps its imposed level, without exploration or calibration.
Machine machine_playing(SDL_Window* window, const GpuFacts& here, const std::optional<BenchResult>& measured,
                        const OpeningMachine& opening, const std::filesystem::path& data_dir,
                        const CalibrationHost& now);
// The engine settings.toml asks for: CUDA when it is the preferred one and shipped with the player.
bool cuda_asked(const core::Settings& engines, const PlayerPaths& paths);
// What this launch may still relaunch after a device loss. Asked when the loss comes, not when the video
// opens: a second loss is only refused for kRelaunchAgainS, and the video plays on past it.
struct LossRight {
  bool scripted = false;        // a scripted run never relaunches
  bool after_loss = false;      // this launch is itself the relaunch of a loss (relaunched_after_loss)
  bool after_crash = false;     // of one that moved its chain to Vulkan (RelaunchReason::CudaCrash)
  std::int64_t launched_s = 0;  // seconds since the epoch

  // When a loss for this reason relaunches again, in seconds since the epoch. A chain that moves to Vulkan is
  // no repetition of the loss that brought here: its relaunch changes the engine. Once only: a chain that
  // would crash again under a kept crash must not loop.
  std::int64_t from_s(RelaunchReason reason) const;
  bool allows(RelaunchReason reason, std::int64_t now_s) const {
    return !scripted && now_s >= from_s(reason);
  }
};
LossRight loss_right(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened,
                     std::int64_t launched_s);
// weakly_canonical and file_size on a slow share, off the window's thread.
std::optional<std::int64_t> resume_from(const std::filesystem::path& store,
                                        const std::filesystem::path& file);
// The machine a calibration is compared with, screen included (height and refresh rate).
CalibrationHost calibration_host(const GpuFacts& here, SDL_Window* window, const BackendLibrary* library,
                                 const std::optional<core::EngineId>& opened_for,
                                 const core::Settings& engines, const PlayerPaths& paths);
// The preset's chain for the new screen; Custom stays as is (apply_preset). A session shortcut (Ctrl+I) keeps
// its interpolation.
PlaySettings rederived(const PlaySettings& settings, const Machine& machine, const core::SourceInfo& source,
                       const PlayOptions& file_options, const KeptChoices& kept);

}  // namespace kirari::app::play
