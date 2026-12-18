// Video > General > "Bench results": the chains the machine calibration tried (machine_calibration.h), the
// one the player recommends, an Apply button per row, and a way to run the bench again. The results live in
// calibration.toml, next to play.toml.
#pragma once

#include <atomic>
#include <expected>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

struct MachineNote {
  bool read = false;                         // calibration.toml read again when the page opens
  std::optional<MachineCalibration> result;  // the last bench
  std::string problem;                       // the last bench run again failed: why
  std::shared_ptr<std::atomic<float>> fraction;
  std::shared_ptr<std::stop_source> stop;
  std::shared_ptr<std::future<std::expected<MachineCalibration, Refusal>>> pending;
  // A calibration run again from the panel: the chain the Auto follows from it (nothing if it is not
  // followed), in place of SettingsChoices::calibrated, read when the video opens. Missing: not run again.
  std::optional<std::optional<CalibratedChain>> fresh;
  MachineNote() = default;
  MachineNote(const MachineNote&) = delete;
  MachineNote& operator=(const MachineNote&) = delete;
  ~MachineNote();
  bool running() const { return pending != nullptr; }
};

// The section; d receives a row's applied chain (returns true: it applies at once, without "Apply"). actions
// receives the pause when the bench starts again.
bool bench_results_section(PlaySettings& d, const SettingsChoices& choices, MachineNote& bench,
                           std::vector<Input>& actions);

}  // namespace kirari::app::play
