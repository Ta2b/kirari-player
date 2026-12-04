// Le contenu des six écrans de l'assistant (wizard.h) ; le cadre, la barre et les boutons du bas sont dans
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

// Le banc tourne : « Suivant » attend sa fin ou « Annuler et garder l'estimation ».
bool bench_running(const FirstRunView& view);

}  // namespace kirari::app::play
