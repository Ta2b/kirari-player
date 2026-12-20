// The calibration screen's drawing, in three stages: the question (why now, what will be measured, how
// long), the measure (the bar, the time spent, the trial in progress and the trials done, "Stop"), then the
// result (stage by stage what is kept, and why). calibration_screen.cpp runs it; the assistant's calibration
// step draws the same progress (draw_calibration_progress). Also the words the settings use for the profile.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "app/play/bench/calibration_offer.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/ui/calibration_run.h"

namespace kirari::app::play {

enum class CalibrationStage : unsigned char {
  Ask,      // "Calibrate now" or "Later"
  Running,  // the measure, with "Stop"
  Done,     // what was kept, or why nothing was: "Continue"
};

struct CalibrationView {
  CalibrationStage stage = CalibrationStage::Ask;
  // The question.
  std::string why;      // why it is asked now (profile_reason)
  bool sharper = true;  // the choices measured, editable here
  bool smoother = true;
  bool steadier = true;
  bool at_startup = false;     // asked at startup: the "Don't offer again" box is shown
  bool never_again = false;    // that box
  bool video_waiting = false;  // a video given at launch opens once the screen ends
  // The measure.
  CalibrationProgress progress;
  // The result.
  bool failed = false;
  std::string headline;
  std::vector<StageVerdict> verdicts;
  std::string note;                   // under the verdicts: nothing held, measured on battery, a failure
  bool offer_without_steady = false;  // a stage removed with stability on: "Measure without stability"
  bool custom = false;  // the user's own settings: "Apply the calibrated profile" or "Keep my settings"
  // The answers, set by the buttons.
  bool start = false;           // "Calibrate now"
  bool later = false;           // "Later"
  bool stop = false;            // "Stop"
  bool close = false;           // "Continue", "Apply the calibrated profile"
  bool keep_mine = false;       // "Keep my settings"
  bool without_steady = false;  // "Measure without stability"
};

// Draws the screen in the current ImGui frame, centred in the window.
void draw_calibration(CalibrationView& view, float scale);

// The bar, the time spent, the trial in progress, the trials done and an engine being prepared.
void draw_calibration_progress(const CalibrationProgress& progress);

// What "Later" leaves, said on the question before it is chosen: the settings kept, the video waiting, the
// question at the next launch or no longer.
const char* later_words(const CalibrationView& view);

// A chain in the user's words: "Sharper from 720p, smoother motion".
std::string chain_words(const ChainCandidate& chain);

// Why the profile of this display is not up to date, in one sentence; empty when it is.
std::string profile_reason(ProfileState state, const std::optional<MachineCalibration>& measured,
                           const CalibrationHost& host, const WantedMeasure& wanted);

// The profile in one line, for Video > General: its date, card, display and chain.
std::string profile_line(const MachineCalibration& calibration);

}  // namespace kirari::app::play
