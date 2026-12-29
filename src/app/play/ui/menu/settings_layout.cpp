// The settings menu of the themes that do not follow Classic's columns (theme::Nav): the pages in a column
// with their icons, or the categories in a rail, a strip with the page's title, and the page. The pages
// themselves, what applies and the undo are those of settings_panel.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/page_list.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

namespace kirari::app::play {
namespace {

// --- Pages ---

Icon icon_of(Page page) {
  switch (page) {
    case Page::Application:
      return Icon::Apps;
    case Page::Statistics:
      return Icon::Screen;
    case Page::Online:
      return Icon::Globe;
    case Page::VideoGeneral:
      return Icon::Preset;
    case Page::Upscaling:
      return Icon::Upscale;
    case Page::Interpolation:
      return Icon::Motion;
    case Page::Image:
      return Icon::Image;
    case Page::Audio:
      return Icon::Speaker;
    case Page::Subtitles:
      return Icon::Subtitles;
    case Page::Languages:
      return Icon::Translate;
    case Page::Export:
      return Icon::Export;
  }
  return Icon::Gear;
}

// The tile behind the icon, where the theme has one, as macOS's System Settings colours its own.
ImVec4 tile_of(Page page) {
  switch (page) {
    case Page::Application:
    case Page::VideoGeneral:
      return theme::rgb(0x8E8E93);
    case Page::Statistics:
    case Page::Upscaling:
      return theme::rgb(0x0A84FF);
    case Page::Online:
      return theme::rgb(0x2FB14F);
    case Page::Interpolation:
      return theme::rgb(0xF08A1D);
    case Page::Image:
      return theme::rgb(0xE8336D);
    case Page::Audio:
      return theme::rgb(0xE5423A);
    case Page::Subtitles:
      return theme::rgb(0x6460E0);
    case Page::Languages:
      return theme::rgb(0x9A54D8);
    case Page::Export:
      return theme::rgb(0x1F9CB0);
  }
  return theme::rgb(0x8E8E93);
}

const SettingsPage& page_at(int index) {
  return kPages[static_cast<std::size_t>(index)];
}

// A page's name out of its category: "General" says nothing alone.
const char* flat_name(int index) {
  const SettingsPage& page = page_at(index);
  return i18n::tr(page.id == Page::VideoGeneral ? page.category : page.name);
}

// The pages after which the column takes a breath: around the categories with several of them, and before the
// export.
bool starts_block(int index) {
  if (index == 0) return false;
  const int category = category_of(index);
  const int before = category_of(index - 1);
  return category != before &&
         (page_count(category) > 1 || page_count(before) > 1 || category == category_count() - 1);
}

// --- Buttons of the strips ---

// A button with only an icon; its text comes under the pointer. The last item is the button.
bool icon_button(const char* id, Icon icon, ImVec2 centre, float side, const char* text) {
  const ImRect box{{centre.x - side * 0.5F, centre.y - side * 0.5F},
                   {centre.x + side * 0.5F, centre.y + side * 0.5F}};
  ImGui::SetCursorScreenPos(box.Min);
  const bool pressed = ImGui::InvisibleButton(id, box.GetSize());
  const bool hovered = ImGui::IsItemHovered();
  const float round = std::min(theme::look().frame_round * theme::unit(), side * 0.5F);
  if (hovered)
    ImGui::GetWindowDrawList()->AddRectFilled(box.Min, box.Max,
                                              ImGui::GetColorU32(theme::colors().item_hover), round);
  draw_icon(ImGui::GetWindowDrawList(), icon, box.GetCenter(), 18.0F * theme::unit(),
            ImGui::GetColorU32(hovered ? theme::colors().on_item_hover : theme::colors().text));
  if (text != nullptr && *text != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    ImGui::SetTooltip("%s", text);
  return pressed;
}

// The font of a title, `size` times the interface's.
class TitleFont {
 public:
  explicit TitleFont(float size) {
    ImFont* bold = panel::state().bold;
    ImGui::PushFont(bold != nullptr ? bold : ImGui::GetFont(), ImGui::GetStyle().FontSizeBase * size);
  }
  ~TitleFont() { ImGui::PopFont(); }
  TitleFont(const TitleFont&) = delete;
  TitleFont& operator=(const TitleFont&) = delete;
};

// An empty strip that moves the window, in place of ImGui's title bar.
void drag_strip(const char* id, ImVec2 min, ImVec2 max) {
  ImGui::SetCursorScreenPos(min);
  ImGui::SetNextItemAllowOverlap();
  ImGui::InvisibleButton(id, {std::max(max.x - min.x, 1.0F), std::max(max.y - min.y, 1.0F)});
  if (ImGui::IsItemActivated()) ImGui::StartMouseMovingWindow(ImGui::GetCurrentWindow()->RootWindow);
}

struct Ends {
  ImVec2 min;
  ImVec2 max;
};

void rounded_side(ImDrawList* list, Ends box, ImVec4 color, float round, ImDrawFlags corners) {
  list->AddRectFilled(box.min, box.max, ImGui::GetColorU32(color), round, corners);
}

}  // namespace

// --- Places ---

SettingsPanel::Layout SettingsPanel::lay_out(float scale) const {
  const theme::Look& look = theme::look();
  const ImVec2 pos = ImGui::GetWindowPos();
  const ImVec2 size = ImGui::GetWindowSize();
  Layout out;
  out.left = pos.x;
  out.top = pos.y;
  out.right = pos.x + size.x;
  out.bottom = pos.y + size.y;
  out.header = look.header * scale;
  // Too narrow for the names beside a page: the icons alone, or a tighter column without icons.
  out.compact = look.nav == theme::Nav::List && size.x < 640.0F * scale;
  float side = look.side_width * scale;
  if (out.compact) side = (theme::has_icon(Icon::Apps) ? 56.0F : 130.0F) * scale;
  out.page_left = out.left + side + (look.blocks ? 4.0F * scale : 0.0F);
  out.side_right = out.left + side;
  // What a setting does, in a pane of its own, when the page keeps enough room beside it.
  const float pane = size.x * 0.26F;
  if (look.tips_beside && size.x - side - pane > 520.0F * scale) out.pane = pane;
  out.page_right = out.right - out.pane;
  return out;
}

void SettingsPanel::draw_backdrop(const Layout& at, float scale) const {
  const theme::Look& look = theme::look();
  const theme::Palette& c = theme::colors();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float round = ImGui::GetStyle().WindowRounding;
  const ImU32 line = ImGui::GetColorU32(c.line);
  if (look.blocks) {
    rounded_side(list, {{at.left, at.top}, {at.side_right, at.bottom}}, c.side, round,
                 ImDrawFlags_RoundCornersAll);
    rounded_side(list, {{at.page_left, at.top}, {at.right, at.bottom}}, c.page, round,
                 ImDrawFlags_RoundCornersAll);
    list->AddLine({at.left, at.top + at.header}, {at.side_right, at.top + at.header}, line);
    list->AddLine({at.page_left, at.top + at.header}, {at.right, at.top + at.header}, line);
    return;
  }
  if (look.side_inset > 0.0F) {
    // A pane laid on the window, its rim lit from above.
    const float in = look.side_inset * scale;
    const float inner = std::max(round - in, 0.0F);
    const Ends box{{at.left + in, at.top + in}, {at.side_right - in * 0.5F, at.bottom - in}};
    list->AddRectFilled(box.min, box.max, ImGui::GetColorU32(c.side), inner);
    list->AddRect(box.min, box.max, line, inner);
  } else if (std::abs(c.side.x - c.page.x) > 0.001F) {
    rounded_side(list, {{at.left, at.top}, {at.side_right, at.bottom}}, c.side, round,
                 ImDrawFlags_RoundCornersLeft);
    rounded_side(list, {{at.page_left, at.top}, {at.right, at.bottom}}, c.page, round,
                 ImDrawFlags_RoundCornersRight);
    list->AddLine({at.side_right, at.top}, {at.side_right, at.bottom}, line);
  } else if (look.nav == theme::Nav::List) {
    list->AddLine({at.side_right, at.top}, {at.side_right, at.bottom}, line);
  }
  if (at.pane > 0.0F) list->AddLine({at.page_right, at.top}, {at.page_right, at.bottom}, line);
  if (look.window_edge > 0.0F)
    list->AddRect({at.left, at.top}, {at.right, at.bottom}, line, round, ImDrawFlags_None,
                  std::max(1.0F, look.window_edge * scale));
}

// --- The column of pages ---

void SettingsPanel::go_to(int page) {
  page_ = page;
  select_tab_ = page;
}

void SettingsPanel::draw_list_item(int index, float width, float scale, bool compact) {
  const theme::Look& look = theme::look();
  const theme::Palette& c = theme::colors();
  const Page id = page_at(index).id;
  const float height = look.side_item * scale;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  ImDrawList* list = ImGui::GetWindowDrawList();
  if (ImGui::InvisibleButton(page_at(index).name, {width, height})) go_to(index);
  const bool on = index == page_;
  const bool hovered = ImGui::IsItemHovered();
  const float round = ImGui::GetStyle().SelectableRounding;
  if (hovered && !on)
    list->AddRectFilled(at, {at.x + width, at.y + height}, ImGui::GetColorU32(c.item_hover), round);
  const ImVec4 ink = on ? c.on_chosen : hovered ? c.on_item_hover : c.text;
  // All the pages have their icon, or none: Minimal's are words.
  const bool icon = theme::has_icon(Icon::Apps);
  float x = at.x + 12.0F * scale;
  const float middle = at.y + height * 0.5F;
  if (icon) {
    const float size = (look.tiles ? 13.0F : std::min(look.side_item * 0.55F, 24.0F)) * scale;
    const ImVec2 centre{compact ? at.x + width * 0.5F : x + (look.tiles ? 11.0F * scale : size * 0.5F),
                        middle};
    if (look.tiles)
      list->AddRectFilled({centre.x - 10.5F * scale, centre.y - 10.5F * scale},
                          {centre.x + 10.5F * scale, centre.y + 10.5F * scale},
                          ImGui::GetColorU32(tile_of(id)), 6.0F * scale);
    draw_icon(list, icon_of(id), centre, size,
              ImGui::GetColorU32(look.tiles ? ImVec4(1.0F, 1.0F, 1.0F, 1.0F) : ink));
    x += (look.tiles ? 22.0F * scale : size) + 11.0F * scale;
  }
  if (compact && icon) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", flat_name(index));
    return;
  }
  const std::string name = ellipsize(flat_name(index), at.x + width - x - 6.0F * scale);
  list->AddText({x, std::round(middle - ImGui::GetFontSize() * 0.5F)}, ImGui::GetColorU32(ink), name.c_str());
}

void SettingsPanel::draw_list_nav(const Layout& at, float scale) {
  const theme::Look& look = theme::look();
  const theme::Palette& c = theme::colors();
  const float in = look.side_inset * scale;
  drag_strip("##side_strip", {at.left + in, at.top + in}, {at.side_right, at.top + at.header});
  if (!at.compact) {
    const TitleFont font(look.place == theme::Place::Full ? look.title : 1.0F);
    const char* title = i18n::tr("Settings");
    const float room = at.side_right - at.left;
    const float left = look.title_centred ? (room - ImGui::CalcTextSize(title).x) * 0.5F : 20.0F * scale + in;
    ImGui::GetWindowDrawList()->AddText(
        {std::round(at.left + left),
         std::round(at.top + in * 0.5F + (at.header - ImGui::GetFontSize()) * 0.5F)},
        ImGui::GetColorU32(c.text), title);
  }
  const float pad = 8.0F * scale;
  ImGui::SetCursorScreenPos({at.left + in, at.top + at.header});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, 4.0F * scale));
  ImGui::BeginChild("##categories",
                    {at.side_right - at.left - in * 1.5F, at.bottom - at.top - at.header - in},
                    ImGuiChildFlags_AlwaysUseWindowPadding);
  ImGui::PopStyleVar();
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0F, 2.0F * scale));
  const float width = ImGui::GetContentRegionAvail().x;
  // Where each line starts: the background of the current one slides under the names.
  std::array<float, kPages.size()> tops{};
  const float origin = ImGui::GetCursorScreenPos().y;
  float y = 0.0F;
  const float block = (look.list_rules ? 13.0F : 0.0F) * scale;
  for (int i = 0; i < kPageCount; ++i) {
    if (starts_block(i)) y += block;
    tops[static_cast<std::size_t>(i)] = y;
    y += (look.side_item + 2.0F) * scale;
  }
  const float target = tops[static_cast<std::size_t>(page_)];
  if (!std::exchange(highlight_set_, true)) highlight_.value = target;
  const float lit = origin + highlight_.step(target, ImGui::GetIO().DeltaTime, 380.0F, 0.85F);
  ImDrawList* list = ImGui::GetWindowDrawList();
  const ImVec2 min{ImGui::GetCursorScreenPos().x, lit};
  const ImVec2 max{min.x + width, lit + look.side_item * scale};
  const float round = ImGui::GetStyle().SelectableRounding;
  list->AddRectFilled(min, max, ImGui::GetColorU32(c.chosen), round);
  if (look.mark == theme::Mark::Outline) list->AddRect(min, max, ImGui::GetColorU32(theme::accent()), round);
  if (look.mark == theme::Mark::Bar) {
    const float middle = (min.y + max.y) * 0.5F;
    list->AddRectFilled({min.x, middle - 8.0F * scale}, {min.x + 3.0F * scale, middle + 8.0F * scale},
                        ImGui::GetColorU32(theme::accent()), 1.5F * scale);
  }
  for (int i = 0; i < kPageCount; ++i) {
    const float top = origin + tops[static_cast<std::size_t>(i)];
    if (block > 0.0F && starts_block(i)) {
      const float rule = std::round(top - block * 0.5F - 1.0F * scale);
      list->AddLine({min.x + 4.0F * scale, rule}, {max.x - 4.0F * scale, rule}, ImGui::GetColorU32(c.line));
    }
    ImGui::SetCursorScreenPos({min.x, top});
    draw_list_item(i, width, scale, at.compact);
  }
  ImGui::PopStyleVar();
  ImGui::EndChild();
}

// --- The rail of categories ---

void SettingsPanel::draw_rail_nav(const Layout& at, float scale) {
  const theme::Palette& c = theme::colors();
  drag_strip("##side_strip", {at.left, at.top}, {at.side_right, at.top + at.header * 0.5F});
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float width = at.side_right - at.left;
  const float height = std::min(theme::look().side_item * scale + 14.0F * scale,
                                (at.bottom - at.top - 32.0F * scale) / static_cast<float>(category_count()));
  // In a low window the names would run into the icons: they go to the tooltip.
  const bool named = height >= 54.0F * scale;
  const float half_pill = std::min(16.0F * scale, height * 0.5F - 1.0F);
  const int current = category_of(page_);
  hover_.resize(static_cast<std::size_t>(category_count()), 0.0F);
  for (int category = 0; category < category_count(); ++category) {
    const auto index = static_cast<std::size_t>(category);
    const int first = first_page(category);
    const ImVec2 top{at.left, at.top + 16.0F * scale + height * static_cast<float>(category)};
    ImGui::SetCursorScreenPos(top);
    if (ImGui::InvisibleButton(page_at(first).category, {width, height}) && category != current) {
      const int remembered = category_page_[index];
      go_to(remembered >= 0 ? remembered : first);
    }
    const bool on = category == current;
    // The pill opens from the middle around the current category's icon.
    hover_[index] = approach(hover_[index], on ? 1.0F : 0.0F, ImGui::GetIO().DeltaTime, 22.0F);
    const ImVec2 centre{top.x + width * 0.5F, top.y + (named ? 18.0F * scale : height * 0.5F)};
    const auto pill = [&](float half, ImVec4 color) {
      list->AddRectFilled({centre.x - half, centre.y - half_pill}, {centre.x + half, centre.y + half_pill},
                          ImGui::GetColorU32(color), half_pill);
    };
    if (ImGui::IsItemHovered() && !on) pill(28.0F * scale, c.item_hover);
    if (hover_[index] > 0.0F)
      pill((16.0F + 12.0F * hover_[index]) * scale, theme::with_alpha(c.chosen, hover_[index]));
    // The video's own is not that of its first page, a set of sliders.
    draw_icon(list, category == category_of(3) ? Icon::Motion : icon_of(page_at(first).id), centre,
              22.0F * scale, ImGui::GetColorU32(theme::mix(c.text_secondary, c.on_chosen, hover_[index])));
    const std::string name = i18n::tr(page_at(first).category);
    if (!named) {
      ImGui::SetItemTooltip("%s", name.c_str());
      continue;
    }
    const float size = ImGui::GetFontSize() * 0.76F;
    const float wide = ImGui::GetFont()->CalcTextSizeA(size, 1e6F, 0.0F, name.c_str()).x;
    list->AddText(ImGui::GetFont(), size, {std::round(centre.x - wide * 0.5F), centre.y + 20.0F * scale},
                  ImGui::GetColorU32(on ? c.text : c.text_secondary), name.c_str());
  }
}

// --- The strip over the page ---

bool SettingsPanel::draw_header(const Layout& at, float scale) {
  const theme::Look& look = theme::look();
  const bool rail = look.nav == theme::Nav::Rail;
  drag_strip("##page_strip", {at.page_left, at.top}, {at.page_right, at.top + at.header});
  const float middle = at.top + at.header * 0.5F;
  const float side = std::min(34.0F * scale, at.header - 6.0F * scale);
  const float margin = std::max(look.page_pad, 12.0F) * scale;
  float right = at.right - 10.0F * scale - side * 0.5F;
  const bool closed = icon_button("#CLOSE", Icon::Close, {right, middle}, side, i18n::tr("Close"));
  // The pane at the right has no buttons of its own: undo and redo stay over the settings.
  if (at.pane > 0.0F) right = at.page_right - 10.0F * scale + side * 0.5F;
  // Undo and redo, which say in their tooltip the setting they take back.
  const auto undo_button = [&](const char* id, Icon icon, bool possible, const std::string& text) {
    right -= side + 2.0F * scale;
    ImGui::BeginDisabled(!possible);
    const bool pressed = icon_button(id, icon, {right, middle}, side, text.c_str());
    ImGui::EndDisabled();
    return pressed;
  };
  const std::string& redo = history_.redo_label();
  if (undo_button("##redo", Icon::Redo, history_.can_redo(),
                  redo.empty() ? i18n::tr("Redo") : i18n::tr_format("Redo: {}", redo)))
    draft_ = history_.redo(draft_);
  const std::string& undo = history_.undo_label();
  if (undo_button("##undo", Icon::Undo, history_.can_undo(),
                  undo.empty() ? i18n::tr("Undo") : i18n::tr_format("Undo: {}", undo)))
    draft_ = history_.undo(draft_);
  const float buttons = right - side * 0.5F - 8.0F * scale;

  const TitleFont font(look.title);
  const std::string name =
      ellipsize(rail ? i18n::tr(page_at(page_).category) : flat_name(page_), buttons - at.page_left - margin);
  const float wide = ImGui::CalcTextSize(name.c_str()).x;
  float left = at.page_left + margin;
  if (look.title_centred) left = std::max(left, (at.page_left + at.page_right - wide) * 0.5F);
  left = std::min(left, std::max(buttons - wide, at.page_left + margin));
  ImGui::GetWindowDrawList()->AddText({std::round(left), std::round(middle - ImGui::GetFontSize() * 0.5F)},
                                      ImGui::GetColorU32(ImGuiCol_Text), name.c_str());
  // Short messages go beside the title, on the wider side when it is centred.
  const float gap = 16.0F * scale;
  toast_slot_ = {.left = left + wide + gap,
                 .top = middle - side * 0.5F,
                 .right = buttons,
                 .bottom = middle + side * 0.5F};
  if (const float before = left - gap; before - (at.page_left + gap) > toast_slot_.right - toast_slot_.left) {
    toast_slot_.left = at.page_left + gap;
    toast_slot_.right = before;
  }
  return closed;
}

// The pages of the category, as connected buttons (Nav::Rail). Returns the height they take.
float SettingsPanel::draw_page_parts(const Layout& at, float scale) {
  const int category = category_of(page_);
  const int count = page_count(category);
  if (theme::look().nav != theme::Nav::Rail || count < 2) return 0.0F;
  std::array<const char*, 4> names{};
  static_assert(page_count(category_of(3)) <= 4);
  const int first = first_page(category);
  for (int i = 0; i < count; ++i) names[static_cast<std::size_t>(i)] = i18n::tr(page_at(first + i).name);
  int chosen = page_ - first;
  const float margin = theme::look().page_pad * scale;
  ImGui::SetCursorScreenPos({at.page_left + margin, at.top + at.header});
  ImGui::PushItemWidth(at.page_right - at.page_left - 2.0F * margin);
  if (panel::parts("##pages", chosen, {names.data(), static_cast<std::size_t>(count)})) go_to(first + chosen);
  ImGui::PopItemWidth();
  return ImGui::GetFrameHeight() + 10.0F * scale;
}

// What the last setting pointed at does and costs (theme::Look::tips_beside).
void SettingsPanel::draw_explained(const Layout& at, float scale) {
  if (at.pane <= 0.0F) return;
  panel::State& state = panel::state();
  if (shown_page_ != explained_page_) state.explained = {};
  explained_page_ = shown_page_;
  const float margin = 26.0F * scale;
  ImGui::SetCursorScreenPos({at.page_right, at.top + at.header});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(margin, 6.0F * scale));
  ImGui::BeginChild("##explained", {at.pane, at.bottom - at.top - at.header},
                    ImGuiChildFlags_AlwaysUseWindowPadding);
  ImGui::PopStyleVar();
  if (state.explained.title.empty()) {
    panel::note(i18n::tr("Point at a setting to read what it does."));
  } else {
    panel::write_explained(state.explained);
  }
  ImGui::EndChild();
}

}  // namespace kirari::app::play
