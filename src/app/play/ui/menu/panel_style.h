// The colours, notes and section titles shared by the settings menu and its tabs.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>

#include <imgui.h>
#include <imgui_internal.h>  // GetCurrentTable: the label column of a grid

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/panel_fields.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/menu/panel_toggle.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::panel {

using play::french_spaces;

// --- Text ---

// The default settings, against which a setting is written in bold and reset by a right click. Built at first
// use: a static PlaySettings built while the program loaded froze the language defaults before the system's
// language was read.
inline const PlaySettings& defaults() {
  static const PlaySettings value;
  return value;
}

// The menu's layout state (panel_state.h), carried by the ImGui context.
inline State& state() {
  return *static_cast<State*>(ImGui::GetIO().UserData);
}

// The bold font during the object's life, if modified and if the atlas has it.
class BoldIf {
 public:
  explicit BoldIf(bool modified) {
    const auto* s = static_cast<const State*>(ImGui::GetIO().UserData);
    pushed_ = modified && s != nullptr && s->bold != nullptr;
    if (pushed_) ImGui::PushFont(s->bold, 0.0F);
  }
  ~BoldIf() {
    if (pushed_) ImGui::PopFont();
  }
  BoldIf(const BoldIf&) = delete;
  BoldIf& operator=(const BoldIf&) = delete;

 private:
  bool pushed_ = false;
};

// In a settings page (begin_page … end_page), each section is a titled box; elsewhere, a title and a rule.
inline bool& page_open() {
  return state().page_open;
}
inline bool& group_open() {
  return state().group_open;
}

// A text between the groups of a page of rows stands in line with their titles.
class PageInset {
 public:
  PageInset()
      : inset_(ImGui::GetIO().UserData != nullptr && page_open() && !group_open() && wants_rows()
                   ? page_inset()
                   : 0.0F) {
    if (inset_ <= 0.0F) return;
    ImGui::Indent(inset_);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - inset_);
  }
  ~PageInset() {
    if (inset_ <= 0.0F) return;
    ImGui::PopTextWrapPos();
    ImGui::Unindent(inset_);
  }
  PageInset(const PageInset&) = delete;
  PageInset& operator=(const PageInset&) = delete;

 private:
  float inset_;
};

// A wrapped text, with French typography: every sentence that is written goes through here, or through note()
// and tip(), never through ImGui::TextWrapped directly.
inline void wrapped(const std::string& text) {
  const std::string shown = french_spaces(text);
  ImGui::TextWrapped("%s", shown.c_str());
}
inline void wrapped(const char* text) {
  wrapped(std::string(text));
}

inline void note(const char* text) {
  const std::string shown = french_spaces(text);
  const PageInset inset;
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().text_secondary);
  ImGui::TextWrapped("%s", shown.c_str());
  ImGui::PopStyleColor();
}
inline void note(const std::string& text) {
  note(text.c_str());
}

// --- Texts wider than their box ---

// A control's text broken between two words into lines of at most width, its identifier kept behind "###":
// ImGui draws the text of a button or of a checkbox on the lines it is given, and a box cuts what goes past
// its edge.
inline std::string broken_label(const char* label, float width) {
  const std::string shown(label, ImGui::FindRenderedTextEnd(label));
  const char* at = shown.c_str();
  const char* end = at + shown.size();
  std::string lines;
  while (at < end) {
    const char* cut = ImGui::GetFont()->CalcWordWrapPosition(ImGui::GetFontSize(), at, end, width);
    if (!lines.empty()) lines += '\n';
    lines.append(at, cut);
    for (at = cut; at < end && *at == ' ';) ++at;
  }
  return lines + "###" + label;
}
inline float label_width(const char* label) {
  return ImGui::CalcTextSize(label, nullptr, true).x;
}

inline float button_width(const char* label) {
  return label_width(label) + 2.0F * ImGui::GetStyle().FramePadding.x;
}

// ImGui places items at whole pixels: a text that fits its place exactly may be given a pixel less.
inline constexpr float kPixel = 1.0F;

// A button and a checkbox as ImGui draws them, on several lines when the text is wider than the place left.
inline bool button(const char* label) {
  const float room = ImGui::GetContentRegionAvail().x - 2.0F * ImGui::GetStyle().FramePadding.x;
  return ImGui::Button(label_width(label) <= room + kPixel ? label : broken_label(label, room).c_str());
}
inline bool checkbox(const char* label, bool* value) {
  if (rows_open()) return switch_row(label, *value);
  const float room = ImGui::GetContentRegionAvail().x - toggle_size().x -
                     ImGui::GetStyle().ItemInnerSpacing.x - 2.0F * theme::unit();
  const std::string shown = label_width(label) <= room + kPixel ? label : broken_label(label, room);
  return toggle(shown.c_str(), *value);
}

// Places the button `label` (to come) on the last item's line if it fits, otherwise on the next line: a row
// of buttons does not overflow the frame when the window is narrow or the scale large.
inline void same_line_if_fits(const char* label) {
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + button_width(label) <= right)
    ImGui::SameLine();
}

// A combo box as ImGui draws it, its current choice cut with "…" when the field is narrower: the open list
// gives the whole names.
inline bool begin_combo(const char* id, const char* preview, ImGuiComboFlags flags = 0) {
  const std::string shown(preview, ImGui::FindRenderedTextEnd(preview));
  if (theme::look().chevron) return themed_combo(id, shown, flags);
  // A small triangle instead of ImGui's button.
  const float u = theme::unit();
  const float width = ImGui::CalcItemWidth();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const float room = width - 2.0F * ImGui::GetStyle().FramePadding.x - 18.0F * u;
  ImDrawList* list = ImGui::GetWindowDrawList();
  const bool open = ImGui::BeginCombo(id, ellipsize(shown, room).c_str(),
                                      whole_list(flags) | ImGuiComboFlags_NoArrowButton);
  const ImVec2 middle{at.x + width - ImGui::GetStyle().FramePadding.x - 5.0F * u,
                      at.y + ImGui::GetFrameHeight() * 0.5F};
  list->AddTriangleFilled({middle.x - 5.0F * u, middle.y - 2.7F * u},
                          {middle.x + 5.0F * u, middle.y - 2.7F * u}, {middle.x, middle.y + 3.3F * u},
                          ImGui::GetColorU32(ImGuiCol_Text));
  return open;
}

// --- Pages and boxes ---

// A box's frame, its title placed in the top border, like Dolphin's QGroupBox: a thin rule with rounded
// corners, like the rest of the interface, interrupted by the bold title.
inline void frame_group(const char* title, ImVec2 min, ImVec2 max) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const ImU32 line = ImGui::GetColorU32(theme::colors().line);
  max.x -= 1.0F;  // the right rule stays in the child window, outside the scrollbar
  const float unit = theme::unit();
  if (state().bold != nullptr) ImGui::PushFont(state().bold, 0.0F);
  const ImVec2 text = ImGui::CalcTextSize(title);
  const float start = min.x + 10.0F * unit;
  const float gap = 4.0F * unit;
  const float r = 6.0F * unit;
  // From the end of the title, clockwise, to its start (angles in twelfths of a turn: 0 on the right, 3 at
  // the bottom, 6 on the left, 9 at the top).
  draw->PathLineTo(ImVec2(start + text.x + gap, min.y));
  draw->PathArcToFast(ImVec2(max.x - r, min.y + r), r, 9, 12);
  draw->PathArcToFast(ImVec2(max.x - r, max.y - r), r, 0, 3);
  draw->PathArcToFast(ImVec2(min.x + r, max.y - r), r, 3, 6);
  draw->PathArcToFast(ImVec2(min.x + r, min.y + r), r, 6, 9);
  draw->PathLineTo(ImVec2(start - gap, min.y));
  draw->PathStroke(line, ImDrawFlags_None, 1.0F);
  draw->AddText(ImVec2(start, min.y - text.y * 0.5F), ImGui::GetColorU32(theme::colors().heading),
                title);  // greyed with the box
  if (state().bold != nullptr) ImGui::PopFont();
}

// The boxes of the same row end at the same height, like the QGroupBox of a QGridLayout in Dolphin: a cell
// can stack several, its last one stretches down to the bottom of the row's tallest cell. Each cell notes its
// natural height (its content, not its imposed size, so that the row shrinks when a box folds); the row keeps
// the previous frame's maximum, the cell its number of boxes.
inline ImGuiID box_row_key() {
  return ImGui::GetID(1000 + ImGui::TableGetRowIndex());
}
inline ImGuiID box_cell_key() {
  return ImGui::GetID(2000 + ImGui::TableGetRowIndex() * 8 + ImGui::TableGetColumnIndex());
}
inline float box_row_height() {
  ImGuiStorage* storage = ImGui::GetStateStorage();
  const ImGuiID used = box_row_key();
  const ImGuiID frame = used + 2U;
  if (storage->GetInt(frame, -1) != ImGui::GetFrameCount()) {
    storage->SetFloat(used, storage->GetFloat(used + 1U, 0.0F));
    storage->SetFloat(used + 1U, 0.0F);
    storage->SetInt(frame, ImGui::GetFrameCount());
  }
  return storage->GetFloat(used, 0.0F);
}
inline bool in_boxes() {
  return state().boxes_open && ImGui::GetCurrentTable() != nullptr;
}
// The last box of its cell stretches: the height it lacks to end with the row.
inline float box_min_height() {
  const float row = box_row_height();
  const int index = state().cell_box++;
  if (index + 1 != state().cell_boxes) return 0.0F;
  return std::max(0.0F, row - (ImGui::GetCursorScreenPos().y - state().cell_top));
}
inline void note_box_bottom(float bottom) {
  ImGuiStorage* storage = ImGui::GetStateStorage();
  const ImGuiID tallest = box_row_key() + 1U;
  storage->SetFloat(tallest, std::max(storage->GetFloat(tallest, 0.0F), bottom - state().cell_top));
  storage->SetInt(box_cell_key(), state().cell_box);
}

inline void end_group() {
  if (rows_open()) {
    end_rows();
  } else if (group_open()) {
    ImGui::PopItemWidth();
    ImGuiWindow* box = ImGui::GetCurrentWindow();
    const float bottom = box->DC.CursorMaxPos.y + box->WindowPadding.y;
    // The frame and its title are drawn in the box, over its opaque background: drawn behind, in the page,
    // the background hid the lower half of the title. The title goes past the top of the box: the clipping is
    // the page's.
    if (state().group_title != nullptr) {
      const ImGuiWindow* page = box->ParentWindow != nullptr ? box->ParentWindow : box;
      ImGui::PushClipRect(page->ClipRect.Min, page->ClipRect.Max, false);
      frame_group(state().group_title, box->Pos, ImVec2(box->Pos.x + box->Size.x, box->Pos.y + box->Size.y));
      ImGui::PopClipRect();
    }
    ImGui::EndChild();
    if (in_boxes()) note_box_bottom(bottom);
  }
  group_open() = false;
}
inline void begin_page() {
  page_open() = true;
  group_open() = false;
}
inline void end_page() {
  end_group();
  page_open() = false;
}

// --- Labels, grids and side-by-side boxes ---

// The width of a box's or a grid cell's label column: the longest label of the previous frame, kept in
// ImGui's storage, so that the fields of a column align without leaving a gap between a short label and its
// field (like Dolphin's QGridLayout).
inline float label_column(float text) {
  ImGuiStorage* storage = ImGui::GetStateStorage();
  const int column = ImGui::GetCurrentTable() != nullptr ? ImGui::TableGetColumnIndex() : -1;
  const ImGuiID used = ImGui::GetID(column) + 1U;  // the previous frame's width
  const ImGuiID widest = used + 1U;                // this frame's maximum
  const ImGuiID frame = used + 2U;
  if (storage->GetInt(frame, -1) != ImGui::GetFrameCount()) {
    storage->SetFloat(used, storage->GetFloat(widest, text));
    storage->SetFloat(widest, 0.0F);
    storage->SetInt(frame, ImGui::GetFrameCount());
  }
  storage->SetFloat(widest, std::max(storage->GetFloat(widest), text));
  return std::max(storage->GetFloat(used), text);
}

// Where a field would start after this label, from the left of its box or its cell: its label column, which a
// label that finds no place in it does not widen.
inline float label_end(const std::string& shown) {
  const int column = ImGui::GetCurrentTable() != nullptr ? ImGui::TableGetColumnIndex() : -1;
  const float used = ImGui::GetStateStorage()->GetFloat(ImGui::GetID(column) + 1U);
  return std::max(used, ImGui::CalcTextSize(shown.c_str()).x) + ImGui::GetStyle().ItemSpacing.x * 2.0F;
}

// A setting row starts: if the draft changed since the previous one, it is the one that changed it
// (State::changed_label). Called by left() and check(); empty label to close the page.
inline void note_row(const char* label) {
  if (ImGui::GetIO().UserData == nullptr) return;
  State& st = state();
  if (st.row_changed && st.row_changed() && !st.row_label.empty()) st.changed_label = st.row_label;
  const std::string_view whole(label);
  st.row_label = french_spaces(std::string(whole.substr(0, whole.find("##"))));
}

// The row's name where its label alone would not tell it: "Engine", in two boxes.
inline void rename_row(const char* name) {
  if (ImGui::GetIO().UserData != nullptr) state().row_label = french_spaces(name);
}

// A field's label on the left, in a column as in Dolphin, and the field right after: returns the hidden
// identifier to pass to the widget, `panel::begin_combo(panel::left(label).c_str(), …)`. The same in a box
// and in the assistant. wanted: the width the widget asks for in a row, when it is more than the usual one.
inline std::string left(const char* label, float wanted = 0.0F) {
  note_row(label);
  if (ImGui::GetIO().UserData == nullptr) return label;
  const std::string_view whole(label);
  const std::string shown = french_spaces(std::string(whole.substr(0, whole.find("##"))));
  if (rows_open()) {
    next_row();
    row_name(shown, std::max(field_width(), std::min(wanted, row_width() * 0.68F)));
    ImGui::SetNextItemWidth(-1.0F);
    return "##" + std::string(whole);
  }
  const ImGuiStyle& style = ImGui::GetStyle();
  const float start = ImGui::GetCursorScreenPos().x;
  const float column = label_column(ImGui::CalcTextSize(shown.c_str()).x) + style.ItemSpacing.x * 2.0F;
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted(shown.c_str());
  ImGui::SameLine(0.0F, 0.0F);
  ImGui::SetCursorScreenPos(ImVec2(start + column, ImGui::GetCursorScreenPos().y));
  ImGui::SetNextItemWidth(-1.0F);  // the field fills the rest of its cell or its row, as in Dolphin
  return "##" + std::string(whole);
}
inline std::string left(const std::string& label) {
  return left(label.c_str());
}
// That of a list, whose choice shown is preview.
inline std::string left(const char* label, const char* preview) {
  return left(label, list_width(preview));
}
// That of a slider whose value can be as long as longest: its rail keeps a length to aim on.
inline std::string left_of_slider(const char* label, const std::string& longest) {
  float value = 0.0F;
  {
    const BoldIf bold(true);  // as any value but the default is written
    value = label_width(longest.c_str());
  }
  return left(label, value + ImGui::GetStyle().ItemSpacing.x + 120.0F * theme::unit());
}
// A combo box, its label on the left (left).
inline bool combo(const char* label, const char* preview) {
  return begin_combo(left(label, preview).c_str(), preview);
}

// The button that brings a whole group back to its defaults. In rows, a row of its own that says so: under
// the last setting, it looked like that setting's.
inline bool group_reset(const char* name, const char* button_label) {
  if (rows_open()) {
    next_row();
    row_name(french_spaces(name), button_width(button_label));
  }
  return button(button_label);
}

// A line of a combo box (ImGui::Selectable). ImGui's hover took the accent tint of the selected line, barely
// lighter: hovered just above it, the two lines made a single block. The hover of another line is neutral,
// that of buttons and fields; the selected line keeps its accent and lightens clearly under the pointer.
// Outside a popup window, ImGui's line as it is.
inline bool option(const char* label, bool selected, ImGuiSelectableFlags flags = 0, ImVec2 size = {},
                   ImVec4 ink = theme::colors().text) {
  if ((ImGui::GetCurrentWindow()->RootWindow->Flags & ImGuiWindowFlags_Popup) == 0)
    return ImGui::Selectable(label, selected, flags, size);
  // Hovered in the previous frame: a theme whose hover is white writes the line in black.
  const theme::Palette& c = theme::colors();
  const bool hovered = ImGui::GetCurrentContext()->HoveredIdPreviousFrame == ImGui::GetID(label);
  ImGui::PushStyleColor(ImGuiCol_Text, hovered && !selected ? c.on_item_hover
                                       : hovered && c.chosen_hover.x > 0.99F && c.chosen_hover.w > 0.99F
                                           ? c.on_item_hover
                                       : selected ? c.on_chosen
                                                  : ink);
  ImGui::PushStyleColor(ImGuiCol_HeaderHovered, selected ? c.chosen_hover : c.item_hover);
  ImGui::PushStyleColor(ImGuiCol_HeaderActive, selected ? c.chosen_hover : c.raised_active);
  const bool chosen = ImGui::Selectable(label, selected, flags, size);
  ImGui::PopStyleColor(3);
  if (selected && ImGui::IsWindowAppearing()) {  // a long list opens at its choice, the arrows start there
    ImGui::SetScrollHereY();
    ImGui::SetItemDefaultFocus();
  }
  if (selected && theme::look().mark == theme::Mark::Bar) {
    const ImVec2 lo = ImGui::GetItemRectMin();
    const float middle = (lo.y + ImGui::GetItemRectMax().y) * 0.5F;
    const float u = theme::unit();
    ImGui::GetWindowDrawList()->AddRectFilled({lo.x, middle - 8.0F * u}, {lo.x + 3.0F * u, middle + 8.0F * u},
                                              ImGui::GetColorU32(theme::accent()), 1.5F * u);
  }
  return chosen;
}

inline void section(const char* title) {
  if (page_open()) {
    end_group();
    if (wants_rows()) {
      begin_rows(title);
      group_open() = true;
      return;
    }
    // The title is placed in the top border at closing (frame_group): here, the room for its half-height.
    ImGui::Dummy(ImVec2(0.0F, ImGui::GetFontSize() * 0.5F));
    state().group_title = title;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(ImGui::GetStyle().WindowPadding.x + 2.0F, ImGui::GetFontSize()));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0F * theme::unit());
    ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors().surface);
    if (in_boxes())
      ImGui::SetNextWindowSizeConstraints(ImVec2(0.0F, box_min_height()), ImVec2(FLT_MAX, FLT_MAX));
    // A box follows its content and never scrolls: it is the page that scrolls.
    ImGui::BeginChild(title, ImVec2(0, 0),
                      ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    // A box is a child window: the width of fields starts again from its default. The labels (to the right of
    // the field) keep 44 % of the width, enough for the longest ones without cutting them.
    ImGui::PushItemWidth(-ImGui::GetContentRegionAvail().x * 0.44F);
    group_open() = true;
    return;
  }
  ImGui::Spacing();
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().heading);
  ImGui::TextUnformatted(title);
  ImGui::PopStyleColor();
  ImGui::Separator();
}

// Two settings side by side in a box, like Dolphin's grids (one in a narrow page, State::columns): each
// cell() opens the next cell, from left to right then to the next row. A label on the left (left) goes into
// its cell. Two equal columns separated by a fixed gap; the fields fill their cell, as in Dolphin, and two
// neighbouring settings are only separated by this gap.
inline bool begin_grid(const char* id = "##grille") {
  if (rows_open()) return true;  // a row per setting: nothing side by side
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,
                      ImVec2(ImGui::GetFontSize() * 1.25F, ImGui::GetStyle().CellPadding.y));
  const bool open = ImGui::BeginTable(
      id, state().columns,
      ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_NoPadOuterX);
  ImGui::PopStyleVar();
  return open;
}
inline void cell() {
  if (rows_open()) return next_row();
  ImGui::TableNextColumn();
}
inline void end_grid() {
  if (!rows_open()) ImGui::EndTable();
}

// Boxes side by side, two per row or one in a narrow page (State::columns): next_box() before each section,
// end_boxes() at the end.
// first: the width of the first column, against 1 for the second, where its choices need more room.
inline bool begin_boxes(float first = 1.0F) {
  end_group();
  if (wants_rows()) return true;  // the groups follow each other
  const float gap = ImGui::GetStyle().ItemSpacing.x;
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(gap * 0.5F, 0.0F));
  const bool open = ImGui::BeginTable(
      "##encadres", state().columns,
      ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_NoPadOuterX);
  ImGui::PopStyleVar();
  if (open && first != 1.0F && state().columns == 2) {
    ImGui::TableSetupColumn("##first", ImGuiTableColumnFlags_WidthStretch, first);
    ImGui::TableSetupColumn("##second", ImGuiTableColumnFlags_WidthStretch, 1.0F);
  }
  state().boxes_open = open;
  return open;
}
inline void next_box() {
  end_group();
  if (wants_rows()) return;
  ImGui::TableNextColumn();
  state().cell_top = ImGui::GetCursorScreenPos().y;
  state().cell_box = 0;
  state().cell_boxes = ImGui::GetStateStorage()->GetInt(box_cell_key(), 1);
}
inline void end_boxes() {
  end_group();
  if (wants_rows()) return;
  state().boxes_open = false;
  ImGui::EndTable();
}

// --- Sliders ---

// A greyed control (BeginDisabled) loses the accent: tick, handle and pressed choice turn to the grey of
// greyed text, so that an inactive setting does not read as chosen. The colours are popped at destruction.
class GreyIfDisabled {
 public:
  GreyIfDisabled()
      : pushed_((ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0 ? 4 : 0) {
    if (pushed_ == 0) return;
    const ImVec4 grey = ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
    ImGui::PushStyleColor(ImGuiCol_CheckMark, grey);
    ImGui::PushStyleColor(ImGuiCol_SliderGrab, grey);
    ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, grey);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_Button));
  }
  ~GreyIfDisabled() { ImGui::PopStyleColor(pushed_); }
  GreyIfDisabled(const GreyIfDisabled&) = delete;
  GreyIfDisabled& operator=(const GreyIfDisabled&) = delete;

 private:
  int pushed_;
};

// A slider in the manner of Dolphin: a thin rail over the whole width, a handle, and the value written at the
// end, outside the rail, or before it in a row. `value` is the text of the current value ("144 fps"); its
// room is reserved for at least three characters, and for `longest`, the widest text the slider can show, so
// that the rail does not move with the value, under the pointer that drags its handle. `draw` draws the ImGui
// slider (without text) at the set width; `ratio` gives the value from 0 to 1.
template <class Draw, class Ratio>
bool dolphin_slider(const char* id, const std::string& value, const std::string& longest, Draw draw,
                    Ratio ratio) {
  const ImGuiStyle& style = ImGui::GetStyle();
  const bool classic = theme::current() == UiTheme::Classic;
  const bool before = rows_open();
  const float unit = theme::unit();
  float text = std::max(ImGui::CalcTextSize(value.c_str()).x, ImGui::GetFontSize() * 2.5F);
  if (!longest.empty()) {
    const BoldIf bold(true);  // wider, and any value but the default is written in it
    text = std::max(text, ImGui::CalcTextSize(longest.c_str()).x);
  }
  const float width =
      std::max(ImGui::GetFontSize() * 4.0F, ImGui::GetContentRegionAvail().x - text - style.ItemSpacing.x);
  ImVec2 at = ImGui::GetCursorScreenPos();
  const float left = at.x;
  if (before) {
    at.x += text + style.ItemSpacing.x;
    ImGui::SetCursorScreenPos(at);
  }
  const float mid = at.y + ImGui::GetFrameHeight() * 0.5F;
  // The rail, under the handle: drawn before the slider, whose background is transparent.
  if (classic)
    ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, mid - 1.5F * unit),
                                              ImVec2(at.x + width, mid + 1.5F * unit),
                                              ImGui::GetColorU32(ImGuiCol_FrameBgActive), 2.0F * unit);
  const float grab = (classic ? 10.0F : theme::look().slider.grab()) * unit;
  ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
  ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0, 0, 0, 0));
  ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0, 0, 0, 0));
  ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, grab);
  ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, 5.0F * unit);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0F);
  // The slider's text is hidden (the value is written at the end), except during keyboard input (Ctrl +
  // click), which shows it in the field.
  const bool typing = ImGui::GetCurrentContext()->TempInputId == ImGui::GetID(id);
  ImGui::PushStyleColor(ImGuiCol_Text, typing ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : ImVec4(0, 0, 0, 0));
  ImGui::SetNextItemWidth(width);
  bool changed = false;
  {
    const GreyIfDisabled grey;
    if (!classic) {
      ImGui::PushStyleColor(ImGuiCol_SliderGrab, ImVec4(0, 0, 0, 0));
      ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, ImVec4(0, 0, 0, 0));
    }
    changed = draw();
    if (!classic) ImGui::PopStyleColor(2);
  }
  ImGui::PopStyleVar(3);
  ImGui::PopStyleColor(4);
  if (!classic && !typing)
    draw_slider(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), ratio(), grab,
                ImGui::IsItemHovered() || ImGui::IsItemActive(), ImGui::IsItemActive());
  // The value is drawn without being an item: the last item stays the slider, for live_preview, tip and
  // IsItemActive.
  const ImVec2 end = ImGui::GetItemRectMax();
  const float y = at.y + (ImGui::GetFrameHeight() - ImGui::GetFontSize()) * 0.5F;
  const float x = before ? left + text - ImGui::CalcTextSize(value.c_str()).x : end.x + style.ItemSpacing.x;
  ImGui::GetWindowDrawList()->AddText(ImVec2(x, y), ImGui::GetColorU32(ImGuiCol_Text), value.c_str());
  return changed;
}

// Flags: AlwaysClamp by default; without it, Ctrl + click can enter a value outside the rail (the audio
// delay).
inline bool slider_int(const char* id, int* v, int lo, int hi, const std::string& value,
                       ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp,
                       const std::string& longest = {}) {
  return dolphin_slider(
      id, value, longest, [&] { return ImGui::SliderInt(id, v, lo, hi, "%d", flags); },
      [&] { return static_cast<float>(*v - lo) / static_cast<float>(std::max(hi - lo, 1)); });
}
inline bool slider_float(const char* id, float* v, float lo, float hi, const std::string& value) {
  return dolphin_slider(
      id, value, {}, [&] { return ImGui::SliderFloat(id, v, lo, hi, "%.2f", ImGuiSliderFlags_AlwaysClamp); },
      [&] { return (*v - lo) / (hi - lo); });
}

// After a slider that applies live: held, it fades out the panel, to see the image change underneath.
inline void live_preview() {
  // The Export tab changes nothing on the screen: the panel stays opaque.
  if (ImGui::IsItemActive() && !state().exporting) state().dim = true;
}

// --- "Advanced" band, buttons and badges ---

// The "Advanced" band at the bottom of a tab: a title and a rule, then the boxes of the rare settings, always
// visible.
inline void advanced_header() {
  end_group();
  ImGui::Dummy(ImVec2(0.0F, ImGui::GetFontSize() * 0.8F));
  const PageInset inset;
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().text_secondary);
  ImGui::TextUnformatted(i18n::tr("Advanced"));
  ImGui::PopStyleColor();
  // The rule goes on from the title, on its line.
  const float middle = std::round((ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) * 0.5F);
  const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  ImGui::GetWindowDrawList()->AddLine({ImGui::GetItemRectMax().x + 10.0F * theme::unit(), middle},
                                      {right, middle}, ImGui::GetColorU32(theme::colors().line));
}

// A badge at the cursor: the text on a tinted rounded rectangle. Green recommended, blue fast, purple fine,
// amber heavy, red experimental. The measurements follow the font size, hence the interface scale.
inline ImVec2 badge_size(const char* text) {
  const ImVec2 size = ImGui::CalcTextSize(text);
  return {size.x + 10.0F * theme::unit(), size.y + 2.0F * theme::unit()};
}
inline void badge_here(const char* text, ImVec4 color) {
  const ImVec2 box = badge_size(text);
  const float unit = theme::unit();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(at, ImVec2(at.x + box.x, at.y + box.y),
                      ImGui::GetColorU32(theme::with_alpha(color, 0.28F)), 4.0F * unit);
  draw->AddText(ImVec2(at.x + 5.0F * unit, at.y + unit), ImGui::GetColorU32(color), text);
  ImGui::Dummy(box);
}

// The same on the last item's line, in its middle (field or plain text). One that does not fit at the end of
// the line goes to the next one instead of being cut by the panel's edge ("Recommen…").
inline void badge(const char* text, ImVec4 color) {
  const ImVec2 box = badge_size(text);
  const float line = ImGui::GetItemRectSize().y;
  ImGui::SameLine();
  if (ImGui::GetContentRegionAvail().x < box.x)
    ImGui::NewLine();
  else
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (line - box.y) * 0.5F);
  badge_here(text, color);
}

}  // namespace kirari::app::play::panel
