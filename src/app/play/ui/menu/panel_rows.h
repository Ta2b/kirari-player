// The settings as rows, for the themes where each one has its own (theme::Rows::Cards): its name on the left,
// with a line that describes it, and its control at the right edge. The rows of a group touch or stand apart
// (theme::Look::row_gap); their backgrounds are drawn once their height is known, in a layer under the
// controls. panel_style.h goes through here when rows_open() holds; the pages do not know which it is.
#pragma once

#include <string>
#include <string_view>

namespace kirari::app::play::panel {

// The theme lays its settings out in rows.
bool wants_rows();
// The same, inside an open group.
bool rows_open();

// The group: its title above it, its rows, then its last row closed. Between the two, the content of the
// group goes into rows, one per next_row; what comes before the first one has a row of its own.
void begin_rows(const char* title);
void end_rows();

// How far the texts between the groups stand from the sides of the page: like the titles above the groups.
float page_inset();

// Another row starts, unless the current one is still empty.
void next_row();

// The name of a setting, on the left; the cursor is then where its control starts, `width` pixels before the
// right edge: field_width, or what a wider one needs.
void row_name(const std::string& name, float width);
float field_width();
float row_width();  // without the margins

// The name and its description over the control, which takes the width of the row.
void row_name_above(const std::string& name);

// A switch over the whole row, name included. True if it was toggled.
bool switch_row(const char* label, bool& value);

// The line under the name of the last row_name or switch_row: the first sentence of the setting's text, when
// it holds on two lines. True if it was written.
bool describe_row(std::string_view text, bool greyed);
std::string_view first_sentence(std::string_view text);

// The arrow that takes the setting of the last item back to its default, before its control. The last item
// stays the control, for its tooltip.
bool reset_arrow();

}  // namespace kirari::app::play::panel
