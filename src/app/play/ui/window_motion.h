// Le mouvement d'une fenêtre ImGui entière, après son tracé : agrandie depuis un point, ou décalée, sans rien
// changer à sa mise en page (ImGui ne sait ni agrandir ni décaler une fenêtre sans la remettre en page, ce
// qui ferait sauter ses barres de défilement). Les sommets et les découpes déjà tracés de la fenêtre et de
// ses filles sont transformés : p' = pivot + (p − pivot) × scale + offset. Le pointeur, lui, vise la place
// d'arrivée : la transformation ne dure qu'une animation.
#pragma once

#include <imgui.h>

struct ImGuiWindow;

namespace kirari::app::play {

// À appeler après End (ou EndChild) de root, avant ImGui::Render.
void transform_window(const ImGuiWindow* root, ImVec2 pivot, float scale, ImVec2 offset);

}  // namespace kirari::app::play
