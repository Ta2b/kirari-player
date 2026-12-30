// The menu of the picture enhancements (picture_menu.h): lines with a switch, or tiles where the design
// system gathers its quick settings so (Windows 11's, macOS's Control Centre).
#include "app/play/ui/overlay/picture_menu.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/panel_fields.h"
#include "app/play/ui/menu/panel_toggle.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/overlay/track_menu.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/factor.h"
#include "chain/plan/source_fit.h"
#include "render/grade_params.h"

namespace kirari::app::play::overlay {
namespace {

// --- What the chain does ---

std::string lines_text(int height) {
  return height >= 2100 ? "4K" : resolution_text(height);
}

int upscaled_height(const SettingsChoices& choices) {
  const OpenedChain* chain = choices.chain();
  return chain != nullptr && chain->output_height > 0 ? chain->output_height : choices.source_height;
}

bool interpolates(const PlaySettings& d, const SettingsChoices& choices) {
  const Factor factor = factor_of(d);
  return factor.num > factor.den && choices.interpolates() && !motion_off_for_rate(d, choices.source_fps);
}

// The rate aimed at: the display's in Auto, or the video's by the factor.
double shown_rate(const PlaySettings& d, const SettingsChoices& choices) {
  if (!interpolates(d, choices)) return choices.source_fps;
  if (d.rife_auto && choices.display_hz > 0.0)
    return d.auto_cap > 0 ? std::min<double>(d.auto_cap, choices.display_hz) : choices.display_hz;
  const Factor factor = factor_of(d);
  return choices.source_fps * factor.num / factor.den;
}

std::string rate_text(double rate) {
  return std::format("{:.0f} fps", rate);
}

// A label without its identifier: what follows "##" tells two languages' genders apart.
std::string shown_label(std::string_view whole) {
  const std::string text = i18n::tr(std::string(whole).c_str());
  return text.substr(0, text.find("##"));
}

// --- The stages ---

struct Stage {
  Icon icon = Icon::Enhance;
  const char* name = "";
  std::string state;
  bool on = false;
  bool usable = true;  // it can be turned on for this video, on this machine
  SettingsSpot page = SettingsSpot::Video;
  void (*flip)(PlaySettings&) = nullptr;
};

void flip_motion(PlaySettings& d) {
  const Factor factor = factor_of(d);
  const bool on = factor.num > factor.den;
  d.rife_auto = !on;
  d.rife_factor = on ? 0 : kAutoFactor;
  d.rife_factor_den = 1;
}

std::array<Stage, 6> stages(const PlaySettings& d, const SettingsChoices& choices) {
  const auto off_or = [](bool on, std::string state) { return on ? std::move(state) : i18n::tr("Off"); };
  const bool upscales = upscale_on(d, choices);
  const bool moves = interpolates(d, choices);
  const bool graded = d.grade && !choices.source_hdr;
  const bool steadied = d.temporal_fix != TemporalFix::Off;
  return {{
      {.icon = Icon::Upscale,
       .name = i18n::tr("Upscaling"),
       .state = off_or(upscales, lines_text(upscaled_height(choices))),
       .on = upscales,
       .usable = upscales || upscale_on(
                                 [&] {
                                   PlaySettings asked = d;
                                   asked.upscale = true;
                                   return asked;
                                 }(),
                                 choices),
       .page = SettingsSpot::Upscaling,
       .flip = [](PlaySettings& s) { s.upscale = !s.upscale; }},
      {.icon = Icon::Motion,
       .name = i18n::tr("Interpolation"),
       .state = off_or(moves, rate_text(shown_rate(d, choices))),
       .on = moves,
       .usable = choices.interpolates() && anime_rate(choices.source_fps),
       .page = SettingsSpot::Interpolation,
       .flip = flip_motion},
      {.icon = Icon::Stabilize,
       .name = i18n::tr("Stabilization"),
       .state = shown_label(label(d.temporal_fix)),
       .on = steadied,
       .page = SettingsSpot::Upscaling,
       .flip =
           [](PlaySettings& s) {
             s.temporal_fix = s.temporal_fix == TemporalFix::Off ? TemporalFix::Normal : TemporalFix::Off;
           }},
      {.icon = Icon::Hdr,
       .name = i18n::tr("HDR"),
       .state =
           d.hdr_mode == HdrMode::Auto ? i18n::tr("Auto") : off_or(d.hdr_mode == HdrMode::On, i18n::tr("On")),
       .on = d.hdr_mode != HdrMode::Off,
       .page = SettingsSpot::Video,
       .flip =
           [](PlaySettings& s) { s.hdr_mode = s.hdr_mode == HdrMode::Off ? HdrMode::Auto : HdrMode::Off; }},
      {.icon = Icon::Palette,
       .name = i18n::tr("Anime grade"),
       .state = off_or(graded, i18n::tr("On")),
       .on = graded,
       .usable = !choices.source_hdr,
       .page = SettingsSpot::Image,
       .flip = [](PlaySettings& s) { s.grade = !s.grade; }},
      {.icon = Icon::Moon,
       .name = i18n::tr("Night mode"),
       .state = off_or(d.audio_night, i18n::tr("On")),
       .on = d.audio_night,
       .page = SettingsSpot::Audio,
       .flip = [](PlaySettings& s) { s.audio_night = !s.audio_night; }},
  }};
}

// The change of this frame goes to the player, at the cost the settings menu announces for it.
void apply(Overlay& o, const PlaySettings& before, PlaySettings wanted) {
  if (wanted == before) return;
  wanted.preset = preset_after_edit(before, wanted);
  const SettingsChoices& choices = *o.look.choices;
  switch (change_between(before, wanted, choices.rife_loaded, choices.chain()).cost) {
    case ChangeCost::Restart:
      o.actions.emplace_back(RestartPlayer{.settings = std::move(wanted)});
      return;
    case ChangeCost::Reopen:
      o.actions.emplace_back(ApplySettings{.settings = std::move(wanted), .reopen = true});
      return;
    case ChangeCost::Live:
    case ChangeCost::None:
      o.actions.emplace_back(ApplySettings{.settings = std::move(wanted)});
      return;
  }
}

// --- Drawing ---

struct Drawn {
  Overlay& o;
  PlaySettings& wanted;
  const SettingsChoices& choices;
  float width = 0.0F;    // of the content
  float tallest = 0.0F;  // it can be without scrolling
};

void text_at(ImVec2 left_middle, std::string_view text, float size, ImVec4 color, bool strong = false) {
  ImFont* font = strong ? theme::strong_font() : ImGui::GetFont();
  const float height = ImGui::GetFontSize() * size;
  ImGui::GetWindowDrawList()->AddText(font, height,
                                      {std::round(left_middle.x), std::round(left_middle.y - height * 0.5F)},
                                      ImGui::GetColorU32(color), text.data(), text.data() + text.size());
}

// The room the item under the pointer takes; its background when it is lit.
bool hover_back(ImVec2 min, ImVec2 max, float round) {
  const bool over = ImGui::IsItemHovered();
  if (over)
    ImGui::GetWindowDrawList()->AddRectFilled(min, max, ImGui::GetColorU32(theme::colors().item_hover),
                                              round);
  return over;
}

// The height of a line, in points: that of the lists of the design system.
float line_height() {
  switch (theme::current()) {
    case UiTheme::Minimal:
      return 36.0F;
    case UiTheme::Adwaita:
      return 48.0F;
    case UiTheme::Salon:
      return 52.0F;
    case UiTheme::Breeze:
      return 38.0F;
    case UiTheme::Classic:
    case UiTheme::Fluent:
    case UiTheme::Material:
    case UiTheme::MacOS:
    case UiTheme::Glass:
      break;
  }
  return 44.0F;
}

void stage_line(const Drawn& d, const Stage& stage, float line) {
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  const float height = line * u;
  const float out = 8.0F * u;  // the lit background goes past the content
  const ImVec2 at = ImGui::GetCursorScreenPos();
  ImGui::PushID(stage.name);
  ImGui::BeginDisabled(!stage.usable);
  if (ImGui::InvisibleButton("##line", {d.width, height})) stage.flip(d.wanted);
  // A white line would hide a white switch: the pointer only veils it then.
  const bool veiled = theme::look().toggle == theme::Toggle::Switch && c.item_hover.w > 0.9F;
  const bool hovered = ImGui::IsItemHovered();
  ImGui::GetWindowDrawList()->AddRectFilled(
      {at.x - out, at.y}, {at.x + d.width + out, at.y + height},
      ImGui::GetColorU32(!hovered ? ImVec4{}
                         : veiled ? theme::with_alpha(c.item_hover, 0.12F)
                                  : c.item_hover),
      theme::look().item_round * u);
  const bool over = hovered && !veiled;
  const ImVec4 ink = over ? c.on_item_hover : c.text;
  const ImVec4 quiet = over ? c.on_item_hover : c.text_secondary;
  const float cy = at.y + height * 0.5F;
  ImDrawList* list = ImGui::GetWindowDrawList();
  draw_icon(list, stage.icon, {at.x + 11.0F * u, cy}, 20.0F * u, ImGui::GetColorU32(ink));
  text_at({at.x + 38.0F * u, cy}, stage.name, 1.0F, ink);
  const ImVec2 toggle = panel::toggle_size();
  const float left = at.x + d.width - toggle.x;
  text_at({left - 16.0F * u - ImGui::CalcTextSize(stage.state.c_str()).x * 0.94F, cy}, stage.state, 0.94F,
          quiet);
  panel::draw_toggle(list, {left, cy - toggle.y * 0.5F}, ImGui::GetItemID(), stage.on, hovered);
  ImGui::EndDisabled();
  ImGui::PopID();
}

// The saturation: its name, a rail, its value.
void saturation_line(const Drawn& d, float height) {
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  const core::Range<int> range = render::grade_limits::kAnimePercent;
  int& value = d.wanted.grade_values.anime_saturation;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const float cy = at.y + height * u * 0.5F;
  const char* name = i18n::tr("Saturation");
  ImGui::BeginDisabled(!d.wanted.grade || d.choices.source_hdr);
  text_at({at.x, cy}, name, 1.0F, c.text);
  const std::string shown = std::format("{} %", value);
  const float right = at.x + d.width - ImGui::CalcTextSize("200 %").x - 10.0F * u;
  const float left = at.x + std::max(ImGui::CalcTextSize(name).x + 14.0F * u, 78.0F * u);
  text_at({at.x + d.width - ImGui::CalcTextSize(shown.c_str()).x, cy}, shown, 1.0F, c.text_secondary);
  ImGui::SetCursorScreenPos({left, at.y});
  ImGui::InvisibleButton("##saturation", {std::max(right - left, 1.0F), height * u});
  const float grab = theme::look().slider.grab() * u;
  if (ImGui::IsItemActive()) {
    const float t = std::clamp(
        (ImGui::GetIO().MousePos.x - left - grab * 0.5F) / std::max(right - left - grab, 1.0F), 0.0F, 1.0F);
    // A short stop on 100 %, the reference.
    const int asked = range.lo + static_cast<int>(std::lround(t * static_cast<float>(range.hi - range.lo)));
    value = std::abs(asked - 100) <= 3 ? 100 : asked;
  }
  panel::draw_slider({left, at.y}, {right, at.y + height * u},
                     static_cast<float>(value - range.lo) / static_cast<float>(range.hi - range.lo), grab,
                     ImGui::IsItemHovered(), ImGui::IsItemActive());
  ImGui::EndDisabled();
  ImGui::SetCursorScreenPos({at.x, at.y + height * u});
  ImGui::Dummy({0.0F, 0.0F});
}

// The preset in a list against the right edge, `width` points wide.
void preset_list(const Drawn& d, float width) {
  const float u = theme::unit();
  const std::string shown = preset_text(d.wanted, d.wanted.preset, d.choices);
  ImGui::SetNextItemWidth(width * u);
  const ImVec2 gap = theme::look().item_gap;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {gap.x * u, gap.y * u});
  if (panel::themed_combo("##preset", shown)) {
    preset_options(d.wanted, d.choices);
    ImGui::EndCombo();
  }
  ImGui::PopStyleVar();
}

// The width of the list of presets, in points, in each of the three layouts.
constexpr float kLinesList = 172.0F;
constexpr float kQuickList = 180.0F;
constexpr float kControlList = 168.0F;

void preset_line(const Drawn& d, float height, float width) {
  const float u = theme::unit();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  text_at({at.x, at.y + height * u * 0.5F}, i18n::tr("Quality preset"), 1.0F, theme::colors().text);
  // Without a frame, the list ends where its text does.
  if (theme::look().flat_lists)
    width =
        std::min(width, ImGui::CalcTextSize(preset_text(d.wanted, d.wanted.preset, d.choices).c_str()).x / u +
                            2.0F * theme::look().frame_pad.x + 24.0F);
  ImGui::SetCursorScreenPos(
      {at.x + d.width - width * u, at.y + std::floor((height * u - ImGui::GetFrameHeight()) * 0.5F)});
  preset_list(d, width);
  ImGui::SetCursorScreenPos({at.x, at.y + height * u});
  ImGui::Dummy({0.0F, 0.0F});
}

// "All settings", as a line of the menu.
void settings_line(Overlay& o, float width, float height) {
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  const float out = 8.0F * u;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  if (ImGui::InvisibleButton("##all", {width, height * u})) {
    o.actions.emplace_back(ToggleSettings{.at = SettingsSpot::Video});
    ImGui::CloseCurrentPopup();
  }
  const bool over =
      hover_back({at.x - out, at.y}, {at.x + width + out, at.y + height * u}, theme::look().item_round * u);
  text_at({at.x, at.y + height * u * 0.5F}, i18n::tr("All settings"), 1.0F,
          over ? c.on_item_hover : theme::accent_text());
}

constexpr float kTitle = 34.0F;  // the heights of the title and of the rule, in points
constexpr float kRule = 9.0F;
constexpr float kLastLine = 0.86F;  // "All settings", as a share of the other lines

void rule(const Drawn& d, float out) {
  const float u = theme::unit();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const float y = std::round(at.y + 4.0F * u);
  ImGui::GetWindowDrawList()->AddRectFilled({at.x - out * u, y},
                                            {at.x + d.width + out * u, y + std::max(1.0F, u)},
                                            ImGui::GetColorU32(theme::colors().line));
  ImGui::Dummy({0.0F, kRule * u});
}

void draw_lines(const Drawn& d) {
  const float u = theme::unit();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  text_at({at.x, at.y + 14.0F * u}, i18n::tr("Picture enhancements"), 1.07F, theme::colors().text, true);
  ImGui::Dummy({d.width, kTitle * u});
  // In a low window the lines come closer before they have to scroll.
  const float line = std::clamp((d.tallest / u - kTitle - kRule) / (8.0F + kLastLine), 30.0F, line_height());
  for (const Stage& stage : stages(d.wanted, d.choices)) stage_line(d, stage, line);
  saturation_line(d, line);
  rule(d, 0.0F);
  preset_line(d, line, kLinesList);
  settings_line(d.o, d.width, line * kLastLine);
}

// --- Tiles, as in Windows 11's quick settings ---

constexpr float kQuickPad = 24.0F;
constexpr float kTileGap = 12.0F;
constexpr float kQuickName = 0.86F;  // of the text's size

void quick_tile(const Drawn& d, const Stage& stage, ImVec2 at, ImVec2 size) {
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float round = 4.0F * u;
  const float split = std::round(at.x + size.x * 0.65F);
  ImGui::PushID(stage.name);
  ImGui::BeginDisabled(!stage.usable);
  ImGui::SetCursorScreenPos(at);
  if (ImGui::InvisibleButton("##tile", {split - at.x, size.y})) stage.flip(d.wanted);
  const bool over = ImGui::IsItemHovered();
  ImGui::SetCursorScreenPos({split, at.y});
  if (ImGui::InvisibleButton("##page", {at.x + size.x - split, size.y})) {
    d.o.actions.emplace_back(ToggleSettings{.at = stage.page});
    ImGui::CloseCurrentPopup();
  }
  const bool over_page = ImGui::IsItemHovered();
  const ImVec2 end{at.x + size.x, at.y + size.y};
  const ImVec4 fill = stage.on ? theme::accent() : c.raised;
  const ImVec4 ink = stage.on ? theme::on_accent() : c.text;
  const ImVec4 veil = stage.on ? ImVec4(1.0F, 1.0F, 1.0F, 0.16F) : ImVec4(1.0F, 1.0F, 1.0F, 0.06F);
  list->AddRectFilled(at, end, ImGui::GetColorU32(fill), round);
  if (over)
    list->AddRectFilled(at, {split, end.y}, ImGui::GetColorU32(veil), round, ImDrawFlags_RoundCornersLeft);
  if (over_page)
    list->AddRectFilled({split, at.y}, end, ImGui::GetColorU32(veil), round, ImDrawFlags_RoundCornersRight);
  list->AddRectFilled({split, at.y}, {split + std::max(1.0F, u), end.y},
                      ImGui::GetColorU32(theme::with_alpha(ink, 0.18F)));
  if (!stage.on)
    list->AddRect(at, end, ImGui::GetColorU32(c.line), round, ImDrawFlags_None, std::max(1.0F, u));
  const float cy = at.y + size.y * 0.5F;
  draw_icon(list, stage.icon, {(at.x + split) * 0.5F, cy}, 20.0F * u, ImGui::GetColorU32(ink));
  draw_icon(list, Icon::Right, {(split + end.x) * 0.5F, cy}, 14.0F * u, ImGui::GetColorU32(ink));
  const float middle = (at.x + end.x) * 0.5F;
  const auto under = [&](std::string_view text, float y, ImVec4 color) {
    const float wide = ImGui::CalcTextSize(text.data(), text.data() + text.size()).x * kQuickName;
    text_at({middle - wide * 0.5F, y}, text, kQuickName, color);
  };
  under(stage.name, end.y + 14.0F * u, c.text);
  under(stage.state, end.y + 30.0F * u, c.text_secondary);
  ImGui::EndDisabled();
  ImGui::PopID();
}

void draw_quick_settings(const Drawn& d) {
  const float u = theme::unit();
  const float gap = kTileGap * u;
  const ImVec2 from = ImGui::GetCursorScreenPos();
  const ImVec2 tile{(d.width - 2.0F * gap) / 3.0F, 48.0F * u};
  int index = 0;
  for (const Stage& stage : stages(d.wanted, d.choices)) {
    const auto column = static_cast<float>(index % 3);
    const int line = index / 3;
    quick_tile(d, stage, {from.x + column * (tile.x + gap), from.y + static_cast<float>(line) * 102.0F * u},
               tile);
    ++index;
  }
  ImGui::SetCursorScreenPos({from.x, from.y + 202.0F * u});
  preset_line(d, 40.0F, kQuickList);
  saturation_line(d, 40.0F);
  // The foot, a step darker: what the chain does, and the settings.
  const ImVec2 window = ImGui::GetWindowPos();
  const float wide = ImGui::GetWindowWidth();
  const float round = ImGui::GetStyle().PopupRounding;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const float top = std::round(at.y + 12.0F * u);
  const float height = 48.0F * u;
  const ImVec2 min{window.x, top};
  const ImVec2 max{window.x + wide, top + height};
  ImDrawList* list = ImGui::GetWindowDrawList();
  list->PushClipRect(min, max);
  list->AddRectFilled(min, max, ImGui::GetColorU32({0.0F, 0.0F, 0.0F, 0.22F}), round,
                      ImDrawFlags_RoundCornersBottom);
  list->AddRectFilled(min, {max.x, min.y + std::max(1.0F, u)}, ImGui::GetColorU32({0.0F, 0.0F, 0.0F, 0.30F}));
  list->PopClipRect();
  const float cy = top + height * 0.5F;
  text_at({at.x, cy}, picture_text(d.o, true), 0.86F, theme::colors().text);
  const float side = 36.0F * u;
  ImGui::SetCursorScreenPos({at.x + d.width - side + 14.0F * u, cy - side * 0.5F});
  if (ImGui::InvisibleButton("##all", {side, side})) {
    d.o.actions.emplace_back(ToggleSettings{.at = SettingsSpot::Video});
    ImGui::CloseCurrentPopup();
  }
  hover_back(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), 4.0F * u);
  draw_icon(list, Icon::Gear, {at.x + d.width + 14.0F * u - side * 0.5F, cy}, 18.0F * u,
            ImGui::GetColorU32(theme::colors().text));
  // It ends the menu, whose margin does not go under it.
  ImGui::GetCurrentWindow()->DC.CursorMaxPos.y = max.y - kQuickPad * u;
}

// --- Tiles, as in macOS's Control Centre ---

constexpr float kControlTile = 58.0F;
constexpr float kControlText = kControlTile + 7.0F;  // after the disc
constexpr float kControlName = 0.93F;                // of the text's size
constexpr float kControlPad = 18.0F;

void control_back(const Drawn& d, ImVec2 min, ImVec2 max, float round) {
  Panel panel{.fill = theme::rgb(0x1C1C20, 0.92F), .edge = theme::rgb(0xFFFFFF, 0.20F), .round = round};
  panel.shadow = 12.0F;
  panel.pane = &theme::look().menus;
  draw_panel(d.o, ImGui::GetWindowDrawList(), min, max, panel);
}

void control_tile(const Drawn& d, const Stage& stage, ImVec2 at, ImVec2 size) {
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  const ImVec2 end{at.x + size.x, at.y + size.y};
  control_back(d, at, end, size.y * 0.5F / u);
  ImGui::PushID(stage.name);
  ImGui::BeginDisabled(!stage.usable);
  ImGui::SetCursorScreenPos(at);
  if (ImGui::InvisibleButton("##tile", size)) stage.flip(d.wanted);
  hover_back(at, end, size.y * 0.5F);
  ImDrawList* list = ImGui::GetWindowDrawList();
  const ImVec2 disc{at.x + size.y * 0.5F, at.y + size.y * 0.5F};
  // On glass, what is on turns white and its glyph takes the accent; before, the disc took it.
  const bool lens = theme::look().menus.on();
  const ImVec4 lit = lens ? ImVec4(1.0F, 1.0F, 1.0F, 1.0F) : theme::accent();
  const ImVec4 glyph = lens ? theme::accent_deep() : theme::on_accent();
  list->AddCircleFilled(disc, (lens ? 20.0F : 22.0F) * u,
                        ImGui::GetColorU32(stage.on ? lit : ImVec4(1.0F, 1.0F, 1.0F, 0.18F)));
  draw_icon(list, stage.icon, disc, (lens ? 22.0F : 24.0F) * u,
            ImGui::GetColorU32(stage.on ? glyph : c.text));
  const float x = at.x + kControlText * u;
  text_at({x, disc.y - 8.0F * u}, stage.name, kControlName, c.text, true);
  text_at({x, disc.y + 9.0F * u}, stage.state, 0.84F, c.text);
  ImGui::EndDisabled();
  ImGui::PopID();
}

// The rail in a control's pane: the whole height of it, as wide as the menu, or on glass a thin line without
// a knob, its value beside the name.
void control_slider(const Drawn& d, ImVec2 at, ImVec2 size) {
  const bool lens = theme::look().menus.on();
  const float u = theme::unit();
  const theme::Palette& c = theme::colors();
  control_back(d, at, {at.x + size.x, at.y + size.y}, 26.0F);
  const core::Range<int> range = render::grade_limits::kAnimePercent;
  int& value = d.wanted.grade_values.anime_saturation;
  ImGui::BeginDisabled(!d.wanted.grade || d.choices.source_hdr);
  const float pad = (lens ? 20.0F : 13.0F) * u;
  text_at({at.x + pad, at.y + 20.0F * u}, i18n::tr("Saturation"), 0.95F, c.text, true);
  ImVec2 min{at.x + pad, at.y + 36.0F * u};
  ImVec2 max{at.x + size.x - pad, at.y + size.y - (lens ? 8.0F * u : pad)};
  ImGui::SetCursorScreenPos(min);
  ImGui::InvisibleButton("##saturation", {max.x - min.x, max.y - min.y});
  if (lens) {
    const float middle = std::round((min.y + max.y) * 0.5F) - 2.0F * u;
    min.y = middle - 4.0F * u;
    max.y = middle + 4.0F * u;
  }
  if (ImGui::IsItemActive()) {
    const float t = std::clamp((ImGui::GetIO().MousePos.x - min.x) / (max.x - min.x), 0.0F, 1.0F);
    const int asked = range.lo + static_cast<int>(std::lround(t * static_cast<float>(range.hi - range.lo)));
    value = std::abs(asked - 100) <= 3 ? 100 : asked;
  }
  const float share = static_cast<float>(value - range.lo) / static_cast<float>(range.hi - range.lo);
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float round = (max.y - min.y) * 0.5F;
  list->AddRectFilled(min, max, ImGui::GetColorU32({1.0F, 1.0F, 1.0F, 0.18F}), round);
  const float x = min.x + (max.x - min.x) * share;
  // Cut by a clip: the left end keeps the round of the track at any value.
  list->PushClipRect(min, {x, max.y}, true);
  list->AddRectFilled(min, max, ImGui::GetColorU32({1.0F, 1.0F, 1.0F, 0.96F}), round);
  list->PopClipRect();
  const std::string shown = std::format("{} %", value);
  const float wide = ImGui::CalcTextSize(shown.c_str()).x;
  if (lens) {
    text_at({max.x - wide * 0.95F, at.y + 20.0F * u}, shown, 0.95F, c.text_secondary);
    ImGui::EndDisabled();
    return;
  }
  const float text_x = max.x - 12.0F * u - wide;
  text_at({text_x, (min.y + max.y) * 0.5F}, shown, 1.0F,
          x > text_x ? theme::rgb(0x1C1C20) : theme::with_alpha(c.text, 0.86F), true);
  ImGui::EndDisabled();
}

// "All settings" in a capsule of its own under the others, as Control Centre ends on "Edit Controls".
void settings_capsule(const Drawn& d, ImVec2 top, float height) {
  const float u = theme::unit();
  const char* text = i18n::tr("All settings");
  constexpr float kText = 0.92F;
  const float wide = ImGui::CalcTextSize(text).x * kText;
  const ImVec2 min{std::round(top.x + (d.width - wide) * 0.5F - 16.0F * u), top.y};
  const ImVec2 max{min.x + wide + 32.0F * u, top.y + height};
  control_back(d, min, max, height * 0.5F / u);
  ImGui::SetCursorScreenPos(min);
  if (ImGui::InvisibleButton("##all", {max.x - min.x, height})) {
    d.o.actions.emplace_back(ToggleSettings{.at = SettingsSpot::Video});
    ImGui::CloseCurrentPopup();
  }
  hover_back(min, max, height * 0.5F);
  text_at({min.x + 16.0F * u, min.y + height * 0.5F}, text, kText, theme::colors().text);
}

void draw_control_centre(const Drawn& d) {
  const float u = theme::unit();
  const bool lens = theme::look().menus.on();
  float slider = (lens ? 66.0F : 82.0F) * u;
  const float foot = (lens ? 48.0F : 82.0F) * u;
  const float last = lens ? 28.0F * u : 0.0F;
  // In a low window the panes come closer before they have to scroll.
  const float room = d.tallest - 3.0F * kControlTile * u - slider - foot - last;
  const float gaps = lens ? 5.0F : 4.0F;
  const float gap = std::floor(std::clamp(room / gaps, kTileGap * 0.5F * u, kTileGap * u));
  slider -= std::clamp(gap * gaps - room, 0.0F, 14.0F * u);
  const ImVec2 from = ImGui::GetCursorScreenPos();
  const ImVec2 tile{(d.width - gap) * 0.5F, kControlTile * u};
  int index = 0;
  for (const Stage& stage : stages(d.wanted, d.choices)) {
    const auto column = static_cast<float>(index % 2);
    const int line = index / 2;
    control_tile(d, stage,
                 {from.x + column * (tile.x + gap), from.y + static_cast<float>(line) * (tile.y + gap)},
                 tile);
    ++index;
  }
  float y = from.y + 3.0F * (tile.y + gap);
  control_slider(d, {from.x, y}, {d.width, slider});
  y += slider + gap;
  control_back(d, {from.x, y}, {from.x + d.width, y + foot}, 22.0F);
  const Drawn inside{
      .o = d.o, .wanted = d.wanted, .choices = d.choices, .width = d.width - 2.0F * kControlPad * u};
  ImGui::SetCursorScreenPos({from.x + kControlPad * u, y + 6.0F * u});
  preset_line(inside, 36.0F, kControlList);
  float bottom = y + foot;
  if (lens) {
    settings_capsule(d, {from.x, bottom + gap}, last);
    bottom += gap + last;
  } else {
    ImGui::SetCursorScreenPos({from.x + kControlPad * u, y + 42.0F * u});
    settings_line(d.o, inside.width, 34.0F);
  }
  ImGui::SetCursorScreenPos({from.x, bottom});
  ImGui::Dummy({0.0F, 0.0F});
}

// The width of the content and the margins around it, in points.
struct Frame {
  float width = 0.0F;
  ImVec2 pad{20.0F, 14.0F};
  void (*draw)(const Drawn&) = draw_lines;
  bool bare = false;  // the tiles float, nothing behind them
};

// What the preset's name and its list take side by side, in points.
float preset_room(float list) {
  return ImGui::CalcTextSize(i18n::tr("Quality preset")).x / theme::unit() + 14.0F + list;
}

// The longest name of an enhancement, in points: a translation can be half as long again as the English.
float longest_name(ImFont* font, float size) {
  float widest = 0.0F;
  for (const Stage& stage : stages({}, {}))
    widest = std::max(widest, font->CalcTextSizeA(ImGui::GetFontSize() * size, FLT_MAX, 0.0F, stage.name).x);
  return widest / theme::unit();
}

Frame frame_of(UiTheme theme) {
  switch (theme) {
    case UiTheme::Fluent:
      return {.width = std::max({310.0F, preset_room(kQuickList),
                                 3.0F * longest_name(ImGui::GetFont(), kQuickName) + 2.0F * kTileGap}),
              .pad = {kQuickPad, kQuickPad},
              .draw = draw_quick_settings};
    case UiTheme::MacOS:
    case UiTheme::Glass:
      return {.width = std::max(
                  {338.0F, preset_room(kControlList) + 2.0F * kControlPad,
                   2.0F * (kControlText + longest_name(theme::strong_font(), kControlName) + kControlPad) +
                       kTileGap}),
              .pad = {0.0F, 0.0F},
              .draw = draw_control_centre,
              .bare = true};
    case UiTheme::Salon:
      return {.width = std::max(380.0F, preset_room(kLinesList)), .pad = {24.0F, 18.0F}};
    case UiTheme::Classic:
    case UiTheme::Material:
    case UiTheme::Minimal:
    case UiTheme::Adwaita:
    case UiTheme::Breeze:
      break;
  }
  return {.width = std::max(304.0F, preset_room(kLinesList))};
}

}  // namespace

std::string picture_text(const Overlay& o, bool whole) {
  const PlaySettings& d = *o.look.settings;
  const SettingsChoices& choices = *o.look.choices;
  const std::string rate = choices.source_fps > 0.0 ? rate_text(shown_rate(d, choices)) : std::string();
  const std::string own = choices.source_height > 0 ? lines_text(choices.source_height) : std::string();
  const std::string made = upscale_on(d, choices) ? lines_text(upscaled_height(choices)) : own;
  std::string text = whole && made != own ? own + " → " + made : made;
  if (!text.empty() && !rate.empty()) text += " · ";
  return text + rate;
}

void picture_menu(Overlay& o, float right, float edge) {
  if (o.look.settings == nullptr || o.look.choices == nullptr || !ImGui::IsPopupOpen(kPictureMenu)) return;
  const Frame frame = frame_of(theme::current());
  const float u = theme::unit();
  const float width = std::min((frame.width + 2.0F * frame.pad.x) * u, o.screen.x - o.px(16.0F));
  const bool below = edge < o.screen.y * 0.25F;
  const float tallest = std::max((below ? o.screen.y - edge : edge) - o.px(8.0F), ImGui::GetFrameHeight());
  ImGui::SetNextWindowPos({std::max(right, o.px(8.0F) + width), edge}, ImGuiCond_Always,
                          {1.0F, below ? 0.0F : 1.0F});
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, tallest});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {frame.pad.x * u, frame.pad.y * u});
  if (frame.bare) ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 0.0F);
  const bool open = ImGui::BeginPopup(
      kPictureMenu,
      frame.bare ? ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar : ImGuiWindowFlags_None);
  ImGui::PopStyleVar(frame.bare ? 2 : 1);
  if (!open) return;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0F, 0.0F});
  if (frame.bare) {
    // The shadows of its panes go past its edges, but not its lines when it scrolls in a low window.
    const ImVec2 at = ImGui::GetWindowPos();
    const bool scrolls = ImGui::GetScrollMaxY() > 0.0F;
    ImGui::GetWindowDrawList()->PushClipRect(
        {0.0F, scrolls ? at.y : 0.0F}, {o.screen.x, scrolls ? at.y + ImGui::GetWindowHeight() : o.screen.y});
  }
  PlaySettings wanted = *o.look.settings;
  frame.draw({.o = o,
              .wanted = wanted,
              .choices = *o.look.choices,
              .width = width - 2.0F * frame.pad.x * u,
              .tallest = tallest - 2.0F * frame.pad.y * u});
  if (frame.bare) ImGui::GetWindowDrawList()->PopClipRect();
  ImGui::PopStyleVar();
  ImGui::EndPopup();
  apply(o, *o.look.settings, std::move(wanted));
}

}  // namespace kirari::app::play::overlay
