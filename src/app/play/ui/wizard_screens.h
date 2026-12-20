// The content of the assistant's six screens (wizard.h); the frame, the bar and the bottom buttons are in
// first_run_wizard.cpp.
#pragma once

#include "app/play/ui/first_run.h"

namespace kirari::app::play {

void draw_welcome(FirstRunView& view, Wizard& wizard);
void draw_watching(Wizard& wizard);
void draw_picture(Wizard& wizard);
void draw_comfort(const FirstRunView& view, Wizard& wizard);
void draw_bench(FirstRunView& view, Wizard& wizard);
void draw_result(FirstRunView& view, Wizard& wizard);

// The calibration is running: "Next" waits for it to end or for "Stop".
bool bench_running(const FirstRunView& view);
// "Next" waits on the calibration screen: while it runs, and before "Start the calibration" or "Skip".
bool bench_blocks_next(const FirstRunView& view);

}  // namespace kirari::app::play
