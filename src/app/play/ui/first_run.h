// The first-launch assistant (wizard.h: Welcome, what you watch, your picture, comfort, the bench, the
// result): the GPU as Vulkan sees it, the engines core::recommend_engines preselects for it (Vulkan always).
// Its end writes settings.toml (chosen engines, first_run_done); --first-run shows it again, like "Run the
// setup assistant again" during playback.
//
// SPAN and RIFE go through CUDA on an NVIDIA card that chose it, otherwise through the Vulkan backend. What
// changes is reported in the log.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/wizard.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "core/engines.h"
#include "core/gpu_device.h"
#include "core/settings.h"

namespace kirari::app::play {

class CalibrationRun;

// Why the driver prevents CUDA (NVIDIA driver too old, or NVK); empty otherwise, and outside NVIDIA.
std::string cuda_driver_problem(const GpuFacts& gpu);
// "NVIDIA GeForce RTX 4070 Ti · 12 GB · Tensor cores"
std::string gpu_line(const GpuFacts& gpu);

// Resizable BAR (or Smart Access Memory): "active, 16 GB", "inactive, 256 MB", or nothing when the card is
// not a card with dedicated memory or the driver exposes no visible heap.
std::string rebar_text(const GpuFacts& gpu);
// Resizable BAR known and inactive, whatever the language of rebar_text.
bool rebar_inactive(const GpuFacts& gpu);

// What is already on this machine.
struct EnginesHere {
  // The system whose screen offers the engines: the host's, or the one a test checks.
  core::Os os = core::kHostOs;
  bool on_cuda = false;  // kirari_backend_cuda backend found
};

struct EngineRow {
  core::EngineOffer offer;
  bool usable = false;  // present and accepted by the driver
  // Refused by the driver only (too old): kept chosen, so that the player tries it at each launch and takes
  // it once the driver is updated; until then Vulkan plays, and the fallback note says why.
  bool waits_for_driver = false;
  bool chosen = false;
  std::string status;  // "shipped with the player", or what prevents it
};

// The Engines lines of the assistant's summary: the engines kept, and the engine recommended for this card
// that is not taken, with its reason.
std::vector<std::string> engines_summary(const std::vector<EngineRow>& rows);

struct FirstRunView {
  std::string gpu;
  std::vector<EngineRow> engines;
  bool done = false;       // "Finish"
  bool cancelled = false;  // "Cancel" (during playback only): nothing changes
  // Opened during playback, the whole assistant included: "Cancel" returns to playback, closing the window is
  // no longer the only way out.
  bool during_playback = false;
  // The first-launch assistant (wizard.h).
  Wizard wizard;
  WizardFacts facts;
  std::string tier_line;     // "Estimated level: Fast"
  std::string tier_detail;   // what Auto plays there with the choices made (tier_summary)
  std::string display_line;  // "Display 2160p · 165 Hz"
  // Remakes the texts translated at construction (GPU line, level, screen, engine state) when the interface
  // language changes at the Welcome screen.
  std::function<void(FirstRunView&)> retranslate;
  // The calibration of the "Settings for this PC" screen (calibration_run.h), started by its button only;
  // empty before that.
  std::shared_ptr<CalibrationRun> bench;
  bool bench_asked = false;  // "Calibrate this PC" pressed, not yet started
  // "Stop" pressed: the trial player in progress ends before a new measure may start on the same card.
  bool bench_stopping = false;
  bool bench_on_battery = false;     // on battery on that screen: the calibration waits for mains power
  std::int64_t battery_read_us = 0;  // read again every few seconds there: plugged in, the button wakes up
  bool report_copied = false;        // "Copy the results" pressed
  GpuFacts card;                     // named in the report of a failed measure
  bool video_waiting = false;        // a video given at launch starts at the end of the assistant
  // The assistant run again on a display already measured: without a new measure, Auto plays that profile
  // rather than the estimate (wizard.h: profile_followed), and keeping it is the recommended way
  // (profile_kept).
  bool profile_followed = false;
  bool profile_kept = false;
  // On the keyboard, the fitting screen reached with a choice to make: the focus goes to its recommended way,
  // "Next" waiting for that choice.
  bool focus_way = false;
};

// The recommend_engines lines for this GPU, chosen according to the preselection at the first launch,
// according to current's choice afterwards (Vulkan always).
FirstRunView first_run_view(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& current = {});

// "HDR colours" and the texts that name the grade follow the window's display, from its peak in nits as
// playback decides it (hdr_wanted). Not from what the last frame was shown in: a first launch without a file
// has shown none yet.
void follow_display(FirstRunView& view, HdrMode mode, bool forced_sdr, std::optional<double> peak_nits);

// settings with the chosen engines, those present, the preferred ones that follow, and first_run_done.
core::Settings settings_after(const FirstRunView& view, core::Settings settings);

// Will the chain of these engines play under CUDA? Its module installed, CUDA preferred for upscaling, and a
// rendering card that runs it (an RTX, its driver: cuda_driver_problem): otherwise Vulkan plays, like at
// opening. The preference does not move: CUDA plays again as soon as an RTX renders.
bool plays_on_cuda(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& engines);
// The engine the next video opens with, for the menu and the report before any video: the preferred one, or
// Vulkan in place of a CUDA that will not play (plays_on_cuda). Nothing when the settings prefer none.
std::optional<core::EngineId> engine_to_open(const GpuFacts& gpu, const EnginesHere& here,
                                             const core::Settings& engines);
// The level the assistant shows, calibrates from and freezes in the by-hand settings: the estimate for the
// engine that will play (estimate_for_engine), the one playback and the menu take.
Tier wizard_tier(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& engines);

// id is one of the engines chosen at the welcome screen.
bool chosen(const core::Settings& settings, core::EngineId id);

// The backend libraries to try, in order: CUDA's only if its engine was chosen, Vulkan staying the fallback.
std::vector<std::filesystem::path> backends_within(std::span<const std::filesystem::path> candidates,
                                                   const core::Settings& engines);

// The chain the chosen engines allow: without CUDA or Vulkan, neither SPAN nor RIFE. notes says what changed.
PlaySettings within_engines(PlaySettings settings, const core::Settings& engines,
                            std::vector<std::string>& notes);
// "Vulkan, CUDA", for the Engine box.
std::string chosen_line(const core::Settings& engines);

std::string_view engine_label(core::EngineId id);

// Draws the assistant's screens (wizard.h), centred in the current ImGui frame; view.done becomes true on
// "Finish", view.cancelled on "Cancel".
void draw_wizard(FirstRunView& view, float scale, ImTextureData* logo);

}  // namespace kirari::app::play
