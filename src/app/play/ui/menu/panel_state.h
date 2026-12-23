// The layout state of the settings menu: it follows the ImGui context, which carries it in io.UserData
// (PlayerUi sets it when creating the context), and not static variables. Without ImGui here: ui.h includes
// it.
#pragma once

#include <functional>
#include <string>

struct ImFont;

namespace kirari::app::play::panel {

struct State {
  bool page_open = false;   // between begin_page and end_page
  bool group_open = false;  // a section box open in the page
  float cell_top = 0.0F;    // the top of the current box cell
  int cell_box = 0;         // the box's rank in its cell (several stack up)
  int cell_boxes = 1;       // the number of boxes of the cell in the previous frame
  bool boxes_open = false;  // between begin_boxes and end_boxes: the boxes of a row align
  int columns = 2;          // of the boxes and the grids: one in a page too narrow for two
  bool dim = false;         // a slider that applies live is held: the panel fades out
  bool exporting = false;   // the Export tab draws the chain: nothing reloads, tips say nothing of it
  const char* group_title = nullptr;  // the title of the open box, placed in its border when it closes
  // The bold font of the tooltip titles (ui_fonts.cpp: load_fonts); null without FreeType: the title is then
  // drawn twice, shifted by a pixel.
  ImFont* bold = nullptr;
  // The label of the last changed setting, for "Undo: …" (note_row): row_changed, set by the panel around its
  // page, says whether the draft changed since the previous row.
  std::function<bool()> row_changed;
  std::string row_label;      // the current row
  std::string changed_label;  // the row that changed the draft, empty once taken by the history
};

}  // namespace kirari::app::play::panel
