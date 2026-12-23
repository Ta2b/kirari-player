// The calibration screen's drawing, in two stages: the measure (the bar, the time spent, the trial in
// progress and the trials done, "Stop"), then the result (stage by stage what is kept and why, "Copy the
// results"). calibration_screen.cpp runs it; the assistant's calibration step draws the same progress
// (draw_calibration_progress). Also the words the settings, the notices and the copied results use for the
// profile.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/calibration_offer.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/ui/calibration_run.h"

namespace kirari::app::play {

enum class CalibrationStage : unsigned char {
  Running,  // the measure, with "Stop"
  Done,     // what was kept, or why nothing was: "Continue"
};

struct CalibrationView {
  CalibrationStage stage = CalibrationStage::Running;
  // The measure.
  CalibrationProgress progress;
  // The result.
  bool failed = false;
  std::string headline;
  std::vector<StageVerdict> verdicts;
  std::string note;  // under the verdicts: nothing held, a profile not saved, a failure
  bool offer_without_steady =
      false;                // a stage removed with stabilization on: "Measure without stabilization"
  std::string report;       // the trials as calibration_report writes them, those played before a failure too
  bool copied = false;      // "Copy the results" was pressed: the screen says where they went
  bool custom = false;      // the user's own settings: "Apply the calibrated profile" or "Keep my settings"
  bool not_saved = false;   // no profile was written: measured on battery, or the disk refused it
  bool on_battery = false;  // on battery now: no new measure starts
  // The answers, set by the buttons.
  bool stop = false;            // "Stop"
  bool stopping = false;        // "Stop" was pressed: the trial in progress ends, the screen keeps drawing
  bool close = false;           // "Continue", "Apply the calibrated profile"
  bool keep_mine = false;       // "Keep my settings"
  bool without_steady = false;  // "Measure without stabilization"
};

// The measure on screen left a profile Auto follows: neither a failure nor a measure on battery does.
bool profile_saved(const CalibrationView& view);
// "Apply the calibrated profile" is offered to the user's own settings only after a measure that saved a
// profile Auto follows: after a failure, a measure on battery or a file that could not be written, there is
// none to apply, and "Continue" keeps their settings.
bool apply_offered(const CalibrationView& view);

// The title of a finished measure on the calibration screen: whether its profile was saved.
std::string result_headline(const MachineCalibration& calibration);
// The sentence under a finished measure's verdicts, on the calibration screen and on the assistant's result:
// measured on battery or not written (nothing saved), nothing held, otherwise what was kept and lowered for
// speed (calibration_notice).
std::string result_note(const MachineCalibration& calibration);

// Draws the screen in the current ImGui frame, centred in the window.
void draw_calibration(CalibrationView& view, float scale);

// The bar, the time spent, the trial in progress, the trials done and an engine being prepared.
void draw_calibration_progress(const CalibrationProgress& progress);

// A chain in the user's words: "Sharper from 720p, smoother motion".
std::string chain_words(const ChainCandidate& chain);

// Why the profile of this display is not up to date, in one sentence; empty when it is.
std::string profile_reason(ProfileState state, const std::optional<MachineCalibration>& measured,
                           const CalibrationHost& host, const WantedMeasure& wanted);

// The profile in one line, for Video > General: its date, card, display and chain.
std::string profile_line(const MachineCalibration& calibration);

// A trial's figures as the report and the menu's table show them, on the scale of the verdict: the losses in
// % of the target's frames when the file has them (of the presentations otherwise), and like the average no
// frame rate above the target, which the presentations of a 144 Hz display exceed.
double shown_loss_percent(const CandidateTrial& trial);
double shown_low_fps(const CandidateTrial& trial);

// The results to share (a message, a forum post, a bug report): the version, the card, its driver branch,
// the engine and the display, what was kept, then each trial with its frame rates and verdict, as a Markdown
// table. Nothing that names the user or their files.
// failure: why a run did not finish, said in place of what was kept (the trials played until then).
std::string calibration_report(const MachineCalibration& calibration, std::string_view failure = {});
// Why a calibration did not finish, in the user's words: a trial player that stopped or took too long says
// so rather than the generic sentence of its refusal code.
std::string failure_words(const Refusal& refusal);
// "Copy the results": the report to the clipboard, and the line under the button says it was copied. copied:
// kept by the caller while the screen shows.
void draw_copy_results(const std::string& report, bool& copied);

// While a measure runs, its window draws at most twice a second (the bar moves once a second) and a moving
// mouse alone draws nothing: each frame is drawn on the card being measured and counts in the trials. input:
// a click, a key or the wheel since the last frame, answered at once.
inline constexpr std::int64_t kMeasuringFrameUs = 500'000;
constexpr bool measuring_frame_due(std::int64_t now_us, std::int64_t last_shown_us, bool input) {
  return input || now_us - last_shown_us >= kMeasuringFrameUs;
}

}  // namespace kirari::app::play
