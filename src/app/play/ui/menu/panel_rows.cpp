// The settings as rows (panel_rows.h).
#include "app/play/ui/menu/panel_rows.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>
#include <string_view>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/panel_toggle.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/window_tip.h"

namespace kirari::app::play::panel {
namespace {

constexpr float kDescription = 0.87F;  // the size of the line under a name, × the font
constexpr float kResetRoom = 30.0F;    // before a control, in points: the arrow that resets it

State& layout() {
  return *static_cast<State*>(ImGui::GetIO().UserData);
}

float pad_y() {
  const float least = theme::look().row_least * theme::unit();
  return std::max(5.0F * theme::unit(), std::floor((least - ImGui::GetFrameHeight()) * 0.5F));
}

float content_right() {
  return ImGui::GetCurrentWindow()->ContentRegionRect.Max.x;
}

void open_row() {
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  RowState& rows = layout().rows;
  rows.top = window->DC.CursorPos.y;
  rows.content = rows.top + pad_y();
  rows.named = false;
  rows.above = false;
  rows.text_bottom = 0.0F;
  window->DC.CursorPos = {window->ContentRegionRect.Min.x, rows.content};
}

bool row_empty() {
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  return window->DC.CursorPos.y <= layout().rows.content;
}

// The background of a row: rounded like the group where it starts and ends it, like a row elsewhere.
void draw_row(ImVec2 min, ImVec2 max, bool first, bool last) {
  const theme::Look& look = theme::look();
  const float u = theme::unit();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const auto color = [](ImVec4 c) {
    c.w *= layout().rows.alpha;
    return ImGui::ColorConvertFloat4ToU32(c);
  };
  const ImU32 fill = color(theme::colors().surface);
  if ((fill & IM_COL32_A_MASK) != 0) {
    const float middle = std::floor((min.y + max.y) * 0.5F);
    list->AddRectFilled(min, {max.x, middle}, fill, (first ? look.group_round : look.row_round) * u,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled({min.x, middle}, max, fill, (last ? look.group_round : look.row_round) * u,
                        ImDrawFlags_RoundCornersBottom);
  }
  if (look.row_gap == 0.0F && !first && !look.blocks)
    list->AddLine({min.x, min.y}, {max.x, min.y}, color(theme::colors().line), std::max(1.0F, u));
  // The outline goes around the whole group: the last row knows where it ends.
  if (look.group_edge > 0.0F && last)
    list->AddRect({min.x, ImGui::GetCurrentWindow()->Pos.y}, max, color(theme::colors().line),
                  look.group_round * u, ImDrawFlags_None, look.group_edge * u);
}

void close_row(bool last) {
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  RowState& rows = layout().rows;
  if (row_empty()) {
    window->DC.CursorPos.y = rows.top;
    return;
  }
  const float u = theme::unit();
  const float written = window->DC.CursorPos.y - ImGui::GetStyle().ItemSpacing.y;
  const float bottom = std::round(std::max(
      {rows.top + theme::look().row_least * u, written + pad_y(), rows.text_bottom + pad_y() * 0.8F}));
  window->DrawList->ChannelsSetCurrent(0);
  draw_row({window->Pos.x, rows.top}, {window->Pos.x + window->Size.x, bottom}, rows.count == 0, last);
  window->DrawList->ChannelsSetCurrent(1);
  ++rows.count;
  window->DC.CursorPos.y = bottom + (last ? 0.0F : theme::look().row_gap * u);
  window->DC.CursorMaxPos.y = std::max(window->DC.CursorMaxPos.y, bottom);
}

// Where a name goes: the height its text took in the previous frame, description included, decides of the
// middle of the row, on which its control is centred.
struct NamePlace {
  float text = 0.0F;  // the top of the name
  float height = 0.0F;
  float text_height = 0.0F;  // of the name and its description
};
NamePlace place_name(const std::string& name, float width) {
  RowState& rows = layout().rows;
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  const float line = ImGui::CalcTextSize(name.c_str(), nullptr, false, width).y;
  rows.key = ImGui::GetID((name + "##row").c_str());
  const float text = std::max(line, ImGui::GetStateStorage()->GetFloat(rows.key, line));
  const float height = std::max(text, ImGui::GetFrameHeight());
  const float top = window->DC.CursorPos.y;
  rows.named = true;
  rows.text_left = window->DC.CursorPos.x;
  rows.text_width = width;
  rows.text_bottom = top + std::floor((height - text) * 0.5F) + line;
  ImGui::GetStateStorage()->SetFloat(rows.key, line);  // describe_row makes it taller
  return {.text = top + std::floor((height - text) * 0.5F), .height = height, .text_height = text};
}

std::string shown_name(const char* label) {
  return french_spaces(std::string(label, ImGui::FindRenderedTextEnd(label)));
}

}  // namespace

bool wants_rows() {
  return theme::look().rows == theme::Rows::Cards;
}

bool rows_open() {
  return ImGui::GetIO().UserData != nullptr && layout().rows.open;
}

float page_inset() {
  return (theme::look().blocks ? theme::look().row_pad : 2.0F) * theme::unit();
}

void begin_rows(const char* title) {
  const float u = theme::unit();
  const theme::Look& look = theme::look();
  State& state = layout();
  ImGui::Dummy({0.0F, (ImGui::GetCurrentWindow()->DC.CursorPos.y >
                               ImGui::GetCurrentWindow()->ContentRegionRect.Min.y + 1.0F
                           ? 8.0F
                           : 0.0F) *
                          u});
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + page_inset());
  const bool strong = look.strong_headings && state.bold != nullptr;
  if (strong) ImGui::PushFont(state.bold, 0.0F);
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().heading);
  ImGui::TextUnformatted(title);
  ImGui::PopStyleColor();
  if (strong) ImGui::PopFont();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(look.row_pad * u, 0.0F));
  // A group follows its content and never scrolls: it is the page that scrolls.
  ImGui::BeginChild(title, ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  ImGui::PopStyleVar();
  ImGui::PushItemWidth(-FLT_MIN);
  state.rows = {.open = true, .alpha = ImGui::GetStyle().Alpha};
  ImGui::GetWindowDrawList()->ChannelsSplit(2);
  ImGui::GetWindowDrawList()->ChannelsSetCurrent(1);
  open_row();
}

void end_rows() {
  close_row(true);
  layout().rows.open = false;
  ImGui::GetWindowDrawList()->ChannelsMerge();
  ImGui::PopItemWidth();
  ImGui::EndChild();
}

void next_row() {
  if (row_empty()) return;
  close_row(false);
  open_row();
}

float row_width() {
  return content_right() - ImGui::GetCurrentWindow()->ContentRegionRect.Min.x;
}

float field_width() {
  const float u = theme::unit();
  const float whole = row_width();
  return std::min(std::clamp(whole * 0.46F, 150.0F * u, 260.0F * u), whole * 0.55F);
}

void row_name(const std::string& name, float width) {
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  const float text =
      std::max(content_right() - width - kResetRoom * theme::unit() - window->DC.CursorPos.x, 1.0F);
  const float top = window->DC.CursorPos.y;
  const NamePlace place = place_name(name, text);
  ImGui::SetCursorScreenPos({window->DC.CursorPos.x, place.text});
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + text);
  ImGui::TextUnformatted(name.c_str());
  ImGui::PopTextWrapPos();
  ImGui::SetCursorScreenPos(
      {content_right() - width, top + std::floor((place.height - ImGui::GetFrameHeight()) * 0.5F)});
}

void row_name_above(const std::string& name) {
  const float text = std::max(row_width() - kResetRoom * theme::unit(), 1.0F);
  const ImVec2 at = ImGui::GetCurrentWindow()->DC.CursorPos;
  RowState& rows = layout().rows;
  const NamePlace place = place_name(name, text);
  // As tall as its text, not as a control, which is under it.
  const float shift = place.text - at.y;
  const float line = rows.text_bottom - place.text;
  rows.text_bottom -= shift;
  rows.above = true;
  ImGui::RenderTextWrapped(at, name.c_str(), nullptr, text);
  const float written = place.text_height > 0.0F ? place.text_height : line;
  ImGui::SetCursorScreenPos({at.x, at.y + written + 8.0F * theme::unit()});
}

// A switch and, as in Windows' settings, its state in words before it.
float switch_width() {
  const float words = std::max(ImGui::CalcTextSize(i18n::tr("On")).x, ImGui::CalcTextSize(i18n::tr("Off")).x);
  return toggle_size().x + (theme::look().toggle_words ? words + 12.0F * theme::unit() : 0.0F);
}

bool switch_row(const char* label, bool& value) {
  next_row();
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  const ImVec2 at = window->DC.CursorPos;
  const float right = content_right();
  const ImVec2 size = toggle_size();
  const std::string name = shown_name(label);
  const float width = std::max(right - switch_width() - (kResetRoom + 12.0F) * theme::unit() - at.x, 1.0F);
  const NamePlace place = place_name(name, width);
  ImGui::SetNextItemAllowOverlap();  // the arrow that resets it is over the row
  const bool pressed = ImGui::InvisibleButton(label, {right - at.x, place.height});
  if (pressed) {
    value = !value;
    ImGui::MarkItemEdited(ImGui::GetItemID());
  }
  ImGui::RenderTextWrapped({at.x, place.text}, name.c_str(), nullptr, width);
  draw_toggle(ImGui::GetWindowDrawList(), {right - size.x, at.y + std::floor((place.height - size.y) * 0.5F)},
              ImGui::GetItemID(), value, ImGui::IsItemHovered());
  if (theme::look().toggle_words) {
    const char* word = i18n::tr(value ? "On" : "Off");
    const ImVec2 wide = ImGui::CalcTextSize(word);
    ImGui::RenderText(
        {right - size.x - 12.0F * theme::unit() - wide.x, at.y + std::floor((place.height - wide.y) * 0.5F)},
        word);
  }
  return pressed;
}

std::string_view first_sentence(std::string_view text) {
  for (std::size_t at = text.find('.'); at != std::string_view::npos; at = text.find('.', at + 1))
    if (at + 1 == text.size() || text[at + 1] == ' ') return text.substr(0, at);
  return text;
}

bool describe_row(std::string_view text, bool greyed) {
  RowState& rows = layout().rows;
  if (!rows_open() || !rows.named || !theme::look().describes) return false;
  rows.named = false;
  const std::string line = french_spaces(std::string(first_sentence(text)));
  const float size = ImGui::GetFontSize() * kDescription;
  ImFont* font = ImGui::GetFont();
  const ImVec2 taken =
      font->CalcTextSizeA(size, FLT_MAX, rows.text_width, line.data(), line.data() + line.size());
  if (line.empty() || taken.y > size * 2.5F) return false;
  const float top = rows.text_bottom + 2.0F * theme::unit();
  ImVec4 color = greyed ? theme::colors().text_disabled : theme::colors().text_secondary;
  ImGui::GetWindowDrawList()->AddText(font, size, {rows.text_left, top}, ImGui::GetColorU32(color),
                                      line.data(), line.data() + line.size(), rows.text_width);
  ImGuiStorage* storage = ImGui::GetStateStorage();
  storage->SetFloat(rows.key, storage->GetFloat(rows.key) + 2.0F * theme::unit() + taken.y);
  rows.text_bottom = top + taken.y;
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  window->DC.CursorPos.y =
      std::max(window->DC.CursorPos.y, rows.text_bottom + ImGui::GetStyle().ItemSpacing.y);
  return true;
}

bool reset_arrow() {
  if (!rows_open() || !theme::has_icon(Icon::Undo)) return false;
  ImGuiContext& g = *ImGui::GetCurrentContext();
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  const ImGuiLastItemData item = g.LastItemData;
  const ImVec2 cursor = window->DC.CursorPos;
  const ImVec2 widest = window->DC.CursorMaxPos;
  const float u = theme::unit();
  const float side = 26.0F * u;
  // A switch answers on its whole row: the arrow stands before the switch, and over the row.
  const bool whole = item.Rect.Min.x <= window->ContentRegionRect.Min.x + 1.0F;
  const float control = whole ? item.Rect.Max.x - switch_width() : item.Rect.Min.x;
  const RowState& rows = layout().rows;
  // Under its name, a control leaves the place at the end of the name's line.
  const ImVec2 at =
      rows.above ? ImVec2{content_right() - side, rows.content - 4.0F * u}
                 : ImVec2{control - side - 4.0F * u, (item.Rect.Min.y + item.Rect.Max.y - side) * 0.5F};
  const ImRect box{at, {at.x + side, at.y + side}};
  constexpr const char* kReset = "##reset";
  const ImGuiID id = ImHashStr(kReset, 0, item.ID != 0 ? item.ID : layout().rows.key);
  bool pressed = false;
  if (ImGui::ItemAdd(box, id)) {
    bool hovered = false;
    bool held = false;
    pressed = ImGui::ButtonBehavior(box, id, &hovered, &held);
    if (hovered) {
      window->DrawList->AddRectFilled(box.Min, box.Max, ImGui::GetColorU32(theme::colors().item_hover),
                                      theme::look().frame_round * u);
      draw_tip_beside(i18n::tr("Reset to default"));
    }
    draw_icon(window->DrawList, Icon::Undo, box.GetCenter(), 16.0F * u,
              ImGui::GetColorU32(hovered ? theme::colors().on_item_hover : theme::colors().text_secondary));
  }
  window->DC.CursorPos = cursor;
  window->DC.CursorMaxPos = widest;
  g.LastItemData = item;
  return pressed;
}

}  // namespace kirari::app::play::panel
