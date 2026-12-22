// What the wizard's calibration measured on this card (calibration.toml, machine_calibration.h): in Auto, the
// chain keeps these bounds and still adapts to each video (source, frame rate, display). In its own header,
// without dependencies: auto_config.h applies it, the settings panel carries it.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace kirari::app::play {

// The working heights that calibration tries, from the lightest to the heaviest, up to that of the sequence
// (media/bench_clip.h: 1080p). 900p is not there: one more trial and engine for a downscale of the 1080p
// source that no display calls for. Calibrated Auto only goes down on these steps: another would play a size
// that calibration never measured.
inline constexpr std::array<int, 5> kCalibrationHeights{360, 480, 540, 720, 1080};
// The frame rate of the calibration sequence (media/bench_clip.h): its heights hold at this frame rate.
inline constexpr double kCalibrationFps = 24.0;

struct CalibratedChain {
  bool span = true;
  bool rife = true;
  int height = 0;          // the highest working resolution SPAN holds with the recommended chain
  std::string span_model;  // the measured SPAN, played in FP16; empty: the default model
  std::string rife_model;  // the measured RIFE; empty: RIFE 4.22 lite
  // The stages its search measured: a stage wanted now that it did not measure plays the estimate, bounded by
  // what it proved (auto_config.cpp: covers, bounded_estimate).
  bool tried_span = true;
  bool tried_rife = true;
  bool operator==(const CalibratedChain&) const = default;
};

// The machine as it is now, to judge whether a calibration still holds: the card, the display, the engine
// that plays SPAN and RIFE, and the driver.
struct CalibrationHost {
  std::string gpu;
  int display_height = 0;   // 0: unknown, not compared
  bool on_cuda = false;     // SPAN and RIFE go through CUDA (otherwise Vulkan)
  std::string driver;       // empty: unknown, not compared
  double display_hz = 0.0;  // the display refresh rate; 0: unknown, not compared
  // The engine asked for (settings.toml: CUDA preferred and shipped), compared with a calibration's
  // requested_engine: a CUDA that falls back to Vulkan (kernel verdict, refused driver) is still the CUDA
  // asked for. Unknown: on_cuda.
  std::optional<bool> asks_cuda;
  // "Check the kernels" now (PlaySettings::kernel_check); unknown: not compared.
  std::optional<bool> kernel_check;
  // The precision of the Vulkan engines now (PlaySettings::fast_precision); unknown: not compared.
  std::optional<bool> fast_precision;
};

// What Auto does with a calibration. Followed: its bounds apply. The others: Auto keeps its estimate, and the
// bench table says why.
enum class CalibrationUse : std::uint8_t {
  Followed,
  OldVersion,      // written by a version whose trials or verdict differ from these
  OnBattery,       // measured on battery: throttled card
  OtherMachine,    // another card or another display (its height, its refresh rate)
  OtherEngine,     // measured under Vulkan and played under CUDA, or the reverse: its bounds do not hold
  OtherChecks,     // measured under Vulkan with "Check the kernels" the other way: another cost per frame
  OtherPrecision,  // measured under Vulkan at another precision: likewise
};

}  // namespace kirari::app::play
