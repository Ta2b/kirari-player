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
void draw_result(const FirstRunView& view, const Wizard& wizard);

// The bench is running: "Next" waits for it to end or for "Cancel and keep the estimate".
bool bench_running(const FirstRunView& view);

}  // namespace kirari::app::play
