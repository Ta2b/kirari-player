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
#include "app/play/ui/menu/panel_choice.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/strip_parts.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/window_tip.h"

namespace kirari::app::play {
namespace {

using panel::drag_strip;
using panel::TitleFont;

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
  const bool video = page.id == Page::VideoGeneral && !theme::look().block_names;
  return i18n::tr(video ? page.category : page.name);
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

// The name of the block a page starts (theme::Look::block_names).
const char* block_name(int index) {
  const int category = category_of(index);
  const bool alone = page_count(category) == 1 && category != category_count() - 1;
  return i18n::tr(alone ? "Sound and text" : page_at(index).category);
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

namespace {

constexpr float kRailName = 0.76F;    // of a category under its icon, in the text's size
constexpr float kNameBefore = 12.0F;  // around the icon and the name of a page in the column, in points
constexpr float kNameAfter = 6.0F;
constexpr float kColumnPad = 8.0F;
constexpr float kLeastPage = 380.0F;  // of the page, for a name and its control side by side

float icon_room() {
  const theme::Look& look = theme::look();
  if (!theme::has_icon(Icon::Apps)) return 0.0F;
  return (look.tiles ? 22.0F : std::min(look.side_item * 0.55F, 24.0F)) + 11.0F;
}

// The column that shows its longest name whole: the font is the user's choice, some are much wider than the
// theme's.
float names_width(float scale) {
  const theme::Look& look = theme::look();
  const bool rail = look.nav == theme::Nav::Rail;
  float widest = 0.0F;
  const auto measure = [&] {
    for (int i = 0; i < kPageCount; ++i)
      widest = std::max(widest, ImGui::CalcTextSize(rail ? i18n::tr(page_at(i).category) : flat_name(i)).x);
  };
  measure();
  if (rail) return widest * kRailName + 12.0F * scale;
  if (look.chosen_strong) {
    const TitleFont font(1.0F);
    measure();
  }
  return widest + (kNameBefore + icon_room() + kNameAfter + 2.0F * kColumnPad + look.screen_edge) * scale +
         ImGui::GetStyle().ScrollbarSize + 1.0F;
}

}  // namespace

SettingsPanel::Layout SettingsPanel::lay_out(float scale) const {
  const theme::Look& look = theme::look();
  const ImVec2 pos = ImGui::GetWindowPos();
  const ImVec2 size = ImGui::GetWindowSize();
  Layout out;
  out.left = pos.x;
  out.top = pos.y;
  out.right = pos.x + size.x;
  out.bottom = pos.y + size.y;
  out.bar = look.title_bar * scale;
  out.header = look.header * scale;
  out.edge = look.screen_edge * scale;
  // Too narrow for the names beside a page: the icons alone, or a tighter column without icons.
  const float names = names_width(scale);
  float side = std::max(look.side_width * scale, std::min(names, size.x * 0.36F));
  out.compact = look.nav == theme::Nav::List &&
                (size.x < 640.0F * scale || size.x - side < (kLeastPage + 2.0F * look.page_pad) * scale);
  if (out.compact)
    side = theme::has_icon(Icon::Apps) ? 56.0F * scale + out.edge
                                       : std::max(130.0F * scale, std::min(names, size.x * 0.32F));
  out.page_left = out.left + side + (look.blocks ? 4.0F * scale : 0.0F);
  out.side_right = out.left + side;
  // What a setting does, in a pane of its own, when the page keeps enough room beside it.
  const float pane = size.x * 0.26F;
  if (look.tips_beside && size.x - side - pane > 520.0F * scale) out.pane = pane;
  out.page_right = out.right - out.pane;
  // The column alone says which page is open; without its names, the page does.
  out.titled = look.page_titled || out.compact;
  out.page_top = out.top + out.bar + (out.titled ? out.header : std::max(out.edge, 24.0F * scale));
  out.foot = look.undo == theme::UndoAt::Foot ? 52.0F * scale : 0.0F;
  out.undo = look.undo;
  if (out.undo == theme::UndoAt::Side) {
    const float rail =
        32.0F * scale + static_cast<float>(category_count()) * (look.side_item + 14.0F) * scale;
    const bool room = look.nav == theme::Nav::Rail ? size.y - rail > 84.0F * scale : !out.compact;
    if (!room) out.undo = theme::UndoAt::Header;
  }
  if (out.undo == theme::UndoAt::Side) out.side_foot = (out.edge > 0.0F ? 82.0F : 46.0F) * scale;
  return out;
}

void SettingsPanel::draw_backdrop(const Layout& at, float scale) const {
  const theme::Look& look = theme::look();
  const theme::Palette& c = theme::colors();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float round = ImGui::GetStyle().WindowRounding;
  const ImU32 line = ImGui::GetColorU32(c.line);
  const float body = at.top + at.bar;
  if (look.blocks) {
    // Without a video, what shows through the blocks is the home page: words behind words.
    if (backdrop_ == PanelBackdrop::Screen)
      list->AddRectFilled({at.left, at.top}, {at.right, at.bottom},
                          ImGui::GetColorU32(theme::with_alpha(c.page, 1.0F)), round);
    rounded_side(list, {{at.left, at.top}, {at.side_right, at.bottom}}, c.side, round,
                 ImDrawFlags_RoundCornersAll);
    rounded_side(list, {{at.page_left, at.top}, {at.right, at.bottom}}, c.page, round,
                 ImDrawFlags_RoundCornersAll);
    list->AddLine({at.left, at.top + at.header}, {at.side_right, at.top + at.header}, line);
    list->AddLine({at.page_left, at.top + at.header}, {at.right, at.top + at.header}, line);
    return;
  }
  if (look.panel.on()) {
    // Over glass, only what navigates is glass: the settings are read on a plain ground.
    rounded_side(list, {{at.left, at.top}, {at.side_right, at.bottom}}, c.side, round,
                 ImDrawFlags_RoundCornersLeft);
    rounded_side(list, {{at.page_left, at.top}, {at.right, at.bottom}}, c.page, round,
                 ImDrawFlags_RoundCornersRight);
    list->AddLine({at.side_right, at.top}, {at.side_right, at.bottom}, line);
  } else if (look.close == theme::Close::Caption) {
    // WinUI's content layer: a lighter sheet on the window, rounded where it meets the title bar and the
    // column.
    const Ends sheet{{at.page_left, body}, {at.right, at.bottom}};
    const float corner = 8.0F * scale;
    list->PushClipRect(sheet.min, sheet.max, true);
    list->AddRectFilled(sheet.min, {sheet.max.x, sheet.max.y - round}, ImGui::GetColorU32(c.page), corner,
                        ImDrawFlags_RoundCornersTopLeft);
    list->AddRectFilled({sheet.min.x, sheet.max.y - round}, sheet.max, ImGui::GetColorU32(c.page), round,
                        ImDrawFlags_RoundCornersBottomRight);
    list->AddRect(sheet.min, {sheet.max.x + corner, sheet.max.y + corner}, line, corner,
                  ImDrawFlags_RoundCornersTopLeft, std::max(1.0F, scale));
    list->PopClipRect();
  } else if (std::abs(c.side.x - c.page.x) > 0.001F) {
    const bool bar = at.bar > 0.0F;
    rounded_side(list, {{at.left, body}, {at.side_right, at.bottom}}, c.side, round,
                 bar ? ImDrawFlags_RoundCornersBottomLeft : ImDrawFlags_RoundCornersLeft);
    rounded_side(list, {{at.page_left, body}, {at.right, at.bottom}}, c.page, round,
                 bar ? ImDrawFlags_RoundCornersBottomRight : ImDrawFlags_RoundCornersRight);
    list->AddLine({at.side_right, body}, {at.side_right, at.bottom}, line);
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
  float x = at.x + kNameBefore * scale;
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
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) draw_tip_beside(flat_name(index));
    return;
  }
  const std::string name = ellipsize(flat_name(index), at.x + width - x - kNameAfter * scale);
  const TitleFont font(1.0F, on && look.chosen_strong);
  list->AddText({x, std::round(middle - ImGui::GetFontSize() * 0.5F)}, ImGui::GetColorU32(ink), name.c_str());
}

const char* SettingsPanel::page_title() const {
  const SettingsPage& page = page_at(page_);
  const bool category = theme::look().nav == theme::Nav::Rail || page.id == Page::VideoGeneral;
  return i18n::tr(category ? page.category : page.name);
}

// "Settings" over the column, where nothing else names the window.
void SettingsPanel::draw_side_title(const Layout& at, float scale) const {
  const theme::Look& look = theme::look();
  if (at.compact || at.bar > 0.0F || look.close == theme::Close::Lights) return;
  const float room = at.side_right - at.left;
  const TitleFont font(look.side_title);
  const char* title = i18n::tr("Settings");
  float left = 20.0F * scale;
  if (look.title_centred) left = (room - ImGui::CalcTextSize(title).x) * 0.5F;
  if (look.close == theme::Close::Back) left = at.edge + 54.0F * scale;
  ImGui::GetWindowDrawList()->AddText(
      {std::round(at.left + left), std::round(at.top + (at.header - ImGui::GetFontSize()) * 0.5F)},
      ImGui::GetColorU32(theme::colors().text), title);
}

bool SettingsPanel::draw_list_nav(const Layout& at, float scale) {
  const theme::Look& look = theme::look();
  const theme::Palette& c = theme::colors();
  // Under a title bar, the pages start at once.
  const float list_top = at.bar > 0.0F ? at.top + at.bar + 4.0F * scale : at.top + at.header;
  if (at.bar <= 0.0F) drag_strip("##side_strip", {at.left, at.top}, {at.side_right, list_top});
  draw_side_title(at, scale);
  const bool closed = draw_side_close(at, scale);
  draw_side_undo(at, scale);
  const float pad = kColumnPad * scale;
  ImGui::SetCursorScreenPos({at.left + at.edge, list_top});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, 4.0F * scale));
  ImGui::BeginChild("##categories", {at.side_right - at.left - at.edge, at.bottom - list_top - at.side_foot},
                    ImGuiChildFlags_AlwaysUseWindowPadding);
  ImGui::PopStyleVar();
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0F, 2.0F * scale));
  const float width = ImGui::GetContentRegionAvail().x;
  // Where each line starts: the background of the current one slides under the names.
  std::array<float, kPages.size()> tops{};
  const float origin = ImGui::GetCursorScreenPos().y;
  float y = 0.0F;
  const bool named = look.block_names && !at.compact;
  const float block = (named ? 26.0F : look.list_rules ? 13.0F : look.block_gap) * scale;
  for (int i = 0; i < kPageCount; ++i) {
    if (starts_block(i) || (named && i == 0)) y += block;
    tops[static_cast<std::size_t>(i)] = y;
    y += (look.side_item + 2.0F) * scale;
  }
  const float target = tops[static_cast<std::size_t>(page_)];
  if (!std::exchange(highlight_set_, true)) highlight_.value = target;
  // The page opened by its number or by the history may be out of a low window's column.
  if (const int last = std::exchange(listed_page_, page_); last != page_ || ImGui::IsWindowAppearing())
    ImGui::ScrollToRect(
        ImGui::GetCurrentWindow(),
        {{0.0F, origin + target - 8.0F * scale}, {1.0F, origin + target + (look.side_item + 8.0F) * scale}},
        ImGuiScrollFlags_KeepVisibleEdgeY);
  const float lit = origin + highlight_.step(target, ImGui::GetIO().DeltaTime, 380.0F, 0.85F);
  ImDrawList* list = ImGui::GetWindowDrawList();
  const ImVec2 min{ImGui::GetCursorScreenPos().x, lit};
  const ImVec2 max{min.x + width, lit + look.side_item * scale};
  const float round = ImGui::GetStyle().SelectableRounding;
  list->AddRectFilled(min, max, ImGui::GetColorU32(c.chosen), round);
  if (look.mark == theme::Mark::Bar) {
    const float middle = (min.y + max.y) * 0.5F;
    list->AddRectFilled({min.x, middle - 8.0F * scale}, {min.x + 3.0F * scale, middle + 8.0F * scale},
                        ImGui::GetColorU32(theme::accent()), 1.5F * scale);
  }
  for (int i = 0; i < kPageCount; ++i) {
    const float top = origin + tops[static_cast<std::size_t>(i)];
    if (named && (i == 0 || starts_block(i))) {
      const TitleFont font(1.0F);
      list->AddText({min.x + 12.0F * scale, std::round(top - 4.0F * scale - ImGui::GetFontSize())},
                    ImGui::GetColorU32(c.text), block_name(i));
    } else if (look.list_rules && starts_block(i)) {
      const float rule = std::round(top - block * 0.5F - 1.0F * scale);
      list->AddLine({min.x + 4.0F * scale, rule}, {max.x - 4.0F * scale, rule}, ImGui::GetColorU32(c.line));
    }
    ImGui::SetCursorScreenPos({min.x, top});
    draw_list_item(i, width, scale, at.compact);
  }
  ImGui::PopStyleVar();
  ImGui::EndChild();
  return closed;
}

// --- The rail of categories ---

void SettingsPanel::draw_rail_nav(const Layout& at, float scale) {
  const theme::Palette& c = theme::colors();
  drag_strip("##side_strip", {at.left, at.top}, {at.side_right, at.top + 16.0F * scale});
  draw_side_undo(at, scale);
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
    draw_icon(list, category == category_of(3) ? Icon::Screen : icon_of(page_at(first).id), centre,
              22.0F * scale, ImGui::GetColorU32(theme::mix(c.text_secondary, c.on_chosen, hover_[index])));
    const std::string name = i18n::tr(page_at(first).category);
    if (!named) {
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) draw_tip_beside(name);
      continue;
    }
    const float size = theme::text_size(kRailName);
    const float wide = ImGui::GetFont()->CalcTextSizeA(size, 1e6F, 0.0F, name.c_str()).x;
    list->AddText(ImGui::GetFont(), size, {std::round(centre.x - wide * 0.5F), centre.y + 20.0F * scale},
                  ImGui::GetColorU32(on ? c.text : c.text_secondary), name.c_str());
  }
}

// The pages of the category, as connected buttons (Nav::Rail). Returns the height they take.
float SettingsPanel::draw_page_parts(const Layout& at, float scale) {
  const int category = category_of(page_);
  const int count = page_count(category);
  if (theme::look().nav != theme::Nav::Rail || count < 2) return 0.0F;
  std::array<panel::Choice, 4> names{};
  static_assert(page_count(category_of(3)) <= 4);
  const int first = first_page(category);
  for (int i = 0; i < count; ++i) names[static_cast<std::size_t>(i)].name = i18n::tr(page_at(first + i).name);
  int chosen = page_ - first;
  const float margin = theme::look().page_pad * scale;
  ImGui::SetCursorScreenPos({at.page_left + margin, at.page_top});
  // As wide as the page: a child gives the row its room.
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetStyle().FramePadding.x, 11.0F * scale));
  const float height = ImGui::GetFrameHeight();
  ImGui::BeginChild("##pages", {at.page_right - at.page_left - 2.0F * margin - 8.0F * scale, height});
  if (panel::segments("##parts", chosen, {names.data(), static_cast<std::size_t>(count)},
                      ImGui::GetContentRegionAvail().x, true))
    go_to(first + chosen);
  ImGui::EndChild();
  ImGui::PopStyleVar();
  return height + 10.0F * scale;
}

// What the last setting pointed at does and costs (theme::Look::tips_beside).
void SettingsPanel::draw_explained(const Layout& at, float scale) {
  if (at.pane <= 0.0F) return;
  panel::State& state = panel::state();
  if (shown_page_ != explained_page_) state.explained = {};
  explained_page_ = shown_page_;
  const float margin = 26.0F * scale;
  const float top = at.top + std::max(at.edge, at.header * 0.5F) + 14.0F * scale;
  ImGui::SetCursorScreenPos({at.page_right, top});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(margin, 6.0F * scale));
  ImGui::BeginChild("##explained", {at.pane - at.edge * 0.5F, at.bottom - top},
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
