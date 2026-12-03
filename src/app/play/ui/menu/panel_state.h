// L'état de mise en page du menu des paramètres (P5.27) : il suit le contexte ImGui, qui le porte dans
// io.UserData (PlayerUi le pose à la création du contexte), et non des variables statiques. Sans ImGui ici :
// ui.h l'inclut.
#pragma once

#include <functional>
#include <string>

struct ImFont;

namespace kirari::app::play::panel {

struct State {
  bool page_open = false;             // entre begin_page et end_page
  bool group_open = false;            // un encadré de section ouvert dans la page
  float cell_top = 0.0F;              // le haut de la case d'encadrés en cours
  int cell_box = 0;                   // le rang de l'encadré dans sa case (plusieurs s'empilent)
  int cell_boxes = 1;                 // le nombre d'encadrés de la case à l'image précédente
  bool boxes_open = false;            // entre begin_boxes et end_boxes : les encadrés d'une ligne s'alignent
  bool dim = false;                   // un curseur qui s'applique en direct est tenu : le panneau s'efface
  const char* group_title = nullptr;  // le titre de l'encadré ouvert, posé dans sa bordure à sa fermeture
  // La police grasse des titres d'infobulle (ui_fonts.cpp : load_fonts) ; nulle sans FreeType : le titre est
  // alors tracé deux fois, décalé d'un pixel.
  ImFont* bold = nullptr;
  // Le libellé du dernier réglage changé, pour « Annuler : … » (note_row) : row_changed, posé par le
  // panneau autour de sa page, dit si le brouillon a changé depuis la ligne précédente.
  std::function<bool()> row_changed;
  std::string row_label;      // la ligne en cours
  std::string changed_label;  // la ligne qui a changé le brouillon, vide après sa prise par l'historique
};

}  // namespace kirari::app::play::panel
