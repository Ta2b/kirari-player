// The menu's fields drawn from the machine; the contract is in host_choices.h.
#include "app/play/ui/menu/host_choices.h"

#include <optional>
#include <string>
#include <utility>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/auto_calibration.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/player_machine.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/settings/paths.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/engine_screen.h"
#include "audio/devices.h"
#include "core/gpu_device.h"
#include "onnx/utf8.h"

namespace kirari::app::play {

void fill_host_choices(SettingsChoices& choices, const PlaceboScreen& screen, const PlayerPaths& paths,
                       const std::filesystem::path& settings_dir) {
  // The machine's tier for Video > General: the measurement of "Calibrate this machine" if it is from this
  // card, this driver branch and this engine, otherwise the estimate.
  std::optional<BenchResult> measured;
  if (auto bench = load_bench(paths::bench(settings_dir))) measured = std::move(*bench);
  const GpuFacts machine = gpu_facts(screen);
  const auto engines = load_engine_settings(paths::engine_settings(settings_dir));
  // The engine in service: the loaded library's, or on the home screen the preferred one if it is installed.
  choices.calibration_host = {
      .gpu = machine.name,
      .display_height = display_height(screen.window()),
      .on_cuda = choices.engine_in_use == core::EngineId::Cuda && cuda_backend_present(paths),
      .driver = machine.driver,
      .display_hz = display_refresh_hz(screen.window()),
      .asks_cuda = engines ? std::optional<bool>(cuda_asked(*engines, paths)) : std::nullopt};
  const CalibrationWish wish = stored_wish(engines ? *engines : core::Settings{}, settings_dir);
  choices.wish_span = wish.span;
  choices.wish_rife = wish.rife;
  const bool on_cuda = choices.calibration_host.on_cuda;
  choices.machine_tier = static_cast<int>(effective_tier(machine, measured, on_cuda));
  choices.estimated_tier = static_cast<int>(estimate_tier(machine).tier);
  const bool explored = measured && measured_here(*measured, machine, on_cuda);
  // The machine the player passes to apply_preset when a video opens (player.cpp), so that "Auto" chosen in
  // the panel gives the same chain.
  choices.explored_work_height = explored ? measured->work_height : 0;
  choices.explored_rife_model = explored ? measured->rife_model : std::string();
  choices.display_width = display_width(screen.window());  // a 21:9 screen is measured at its real size
  choices.calibrated = calibrated_chain(settings_dir, choices.calibration_host);
  choices.gpu_name = machine.name;
  choices.gpus = screen.device_names();
  choices.tensor_cores = machine.tensor_cores;
  choices.slow_networks = !matrix_units(machine);
  choices.luts_dir = paths::luts(paths);
  choices.switchable = installed_switchable(paths);
  choices.place = place_of(paths);
  choices.settings_dir = settings_dir;
  choices.bench_clip = paths::bench_clip(paths);
  refresh_host_choices(choices);
}

void refresh_host_choices(SettingsChoices& choices) {
  choices.audio_outputs.clear();
  for (const audio::AudioDevice& device : audio::playback_devices())
    choices.audio_outputs.push_back(
        {.name = device.name, .channels = device.channels, .is_default = device.is_default});
  choices.default_player_is_kirari = is_default_player(choices.place);
}

}  // namespace kirari::app::play
