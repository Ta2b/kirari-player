// Small steps of play(): the contract and the references are in player_machine.h.
#include "app/play/player/player_machine.h"

#include <chrono>
#include <string>
#include <utility>

#include "app/play/engines/engine_switch.h"
#include "app/play/player/player.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/screen/host_facts.h"
#include "app/play/session/resume.h"
#include "app/play/settings/settings_options.h"
#include "core/log.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

OpeningMachine opening_machine(const GpuFacts& here, const std::optional<BenchResult>& measured, bool on_cuda,
                               PlayOptions& file_options, PlaySettings& chosen) {
  OpeningMachine out{.tier = effective_tier(here, measured, on_cuda),
                     .matrices = matrix_units(here),
                     .fast_precision = chosen.fast_precision};
  if (file_options.bench_level) {
    if (*file_options.bench_level >= 0) out.tier = static_cast<Tier>(*file_options.bench_level);
    file_options.bench_level = static_cast<int>(out.tier);
    chosen.preset = Preset::Auto;
    out.bench = true;
  } else if (measured && measured_here(*measured, here, on_cuda)) {
    out.explored = &*measured;
  }
  return out;
}

Machine machine_of(SDL_Window* window, Tier tier, const BenchResult* explored,
                   std::optional<CalibratedChain> calibrated, bool matrices, bool on_cuda) {
  return Machine{.tier = tier,
                 .display_height = display_height(window),
                 .display_hz = display_refresh_hz(window),
                 .explored_work_height = explored != nullptr ? explored->work_height : 0,
                 .explored_rife_model = explored != nullptr ? explored->rife_model : std::string(),
                 .calibrated = std::move(calibrated),
                 .display_width = display_width(window),
                 .matrices = matrices,
                 .on_cuda = on_cuda};
}

Machine machine_playing(SDL_Window* window, const GpuFacts& here, const std::optional<BenchResult>& measured,
                        const OpeningMachine& opening, const std::filesystem::path& data_dir,
                        const CalibrationHost& now) {
  const bool explored = !opening.bench && measured && measured_here(*measured, here, now.on_cuda);
  CalibrationHost host = now;
  host.fast_precision = opening.fast_precision;
  Machine machine =
      opening.bench
          ? machine_of(window, opening.tier, nullptr, std::nullopt, opening.matrices, now.on_cuda)
          : machine_of(window, effective_tier(here, measured, now.on_cuda), explored ? &*measured : nullptr,
                       calibrated_chain(data_dir, host), opening.matrices, now.on_cuda);
  machine.vulkan_lowered = lowered_under_vulkan(estimate_tier(here));
  return machine;
}

bool cuda_asked(const core::Settings& engines, const PlayerPaths& paths) {
  return engines.preferred[static_cast<std::size_t>(core::Usage::Upscale)] == core::EngineId::Cuda &&
         cuda_backend_present(paths);
}

std::int64_t LossRight::from_s(RelaunchReason reason) const {
  const bool changes_engine = reason == RelaunchReason::CudaCrash && !after_crash;
  return after_loss && !changes_engine ? launched_s + kRelaunchAgainS : 0;
}

LossRight loss_right(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened,
                     std::int64_t launched_s) {
  return {.scripted = scripted_run(options) || options.data_dir,
          .after_loss = relaunched_after_loss(options, reopened),
          .after_crash = options.relaunched == RelaunchedFor::CudaCrash ||
                         (reopened && reopened->reason == RelaunchReason::CudaCrash),
          .launched_s = launched_s};
}

std::optional<std::int64_t> resume_from(const std::filesystem::path& store,
                                        const std::filesystem::path& file) {
  return run_pumped_for<std::optional<std::int64_t>>("resume", std::chrono::milliseconds(5000), true,
                                                     [store, file] { return resume_position(store, file); })
      .value_or(std::nullopt);
}

PlaySettings rederived(const PlaySettings& settings, const Machine& machine, const core::SourceInfo& source,
                       const PlayOptions& file_options, const KeptChoices& kept) {
  PlaySettings out =
      settings_for(with_chain(settings, apply_preset(settings, machine, source)), file_options);
  if (kept.rife) {
    out.rife_factor = settings.rife_factor;
    out.rife_factor_den = settings.rife_factor_den;
  }
  log_channel("app")->info("chain rebuilt for this screen and engine ({} p, ×{})", out.work_height,
                           out.rife_factor);
  return out;
}

// The machine a calibration is compared with. The engine that will play SPAN and RIFE: the library already
// open if the choice has not moved since (opened_for), otherwise the preferred one if it is installed.
CalibrationHost calibration_host(const GpuFacts& here, SDL_Window* window, const BackendLibrary* library,
                                 const std::optional<core::EngineId>& opened_for,
                                 const core::Settings& engines, const PlayerPaths& paths) {
  const std::optional<core::EngineId> preferred =
      engines.preferred[static_cast<std::size_t>(core::Usage::Upscale)];
  const bool on_cuda = library != nullptr && preferred == opened_for
                           ? engine_of_library(library->path()) == core::EngineId::Cuda
                           : preferred == core::EngineId::Cuda && cuda_backend_present(paths);
  return {.gpu = here.name,
          .display_height = display_height(window),
          .on_cuda = on_cuda,
          .driver = here.driver,
          .display_hz = display_refresh_hz(window),
          .asks_cuda = cuda_asked(engines, paths)};
}

}  // namespace kirari::app::play
