// The content of the assistant's six screens (wizard.h); the frame, the bar and the bottom buttons are in
// first_run_wizard.cpp.
#pragma once

#include "app/play/ui/first_run.h"

namespace kirari::app::play {

void draw_welcome(FirstRunView& view, Wizard& wizard);
void draw_watching(Wizard& wizard);
void draw_picture(Wizard& wizard);
void draw_comfort(Wizard& wizard);
void draw_bench(FirstRunView& view, Wizard& wizard);
// The fitting screen once its measure succeeded.
void draw_measured(FirstRunView& view, Wizard& wizard);
void draw_result(FirstRunView& view, Wizard& wizard);

// The calibration is running: "Next" waits for it to end or for "Stop".
bool bench_running(const FirstRunView& view);
// The fitting screen shows its three ways: nothing measured yet, or a measure that failed.
bool way_to_choose(const FirstRunView& view);
// The fitting screen is left: a measure in progress is stopped, and its end waited for on the way back, as
// after "Stop".
void leave_bench(FirstRunView& view);
// Back on it, no measure asked: one finished with the same tastes stays, its profile written at the end;
// other tastes (stale), a stop or a failure need a new one. One still stopping stays too: its trial player
// holds the card, and a new measure beside it would be wrong.
void back_on_bench(FirstRunView& view, bool stale);
// "Next" waits on the fitting screen: while the calibration runs, and until one of the three ways is taken.
bool bench_blocks_next(const FirstRunView& view);

}  // namespace kirari::app::play
