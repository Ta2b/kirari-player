// The interface's themes (General > Application). A theme is a palette, a set of shapes and the layout
// choices that the menu's shared pieces read (menu/panel_style.h); its playback bar has a file of its own
// (overlay/). Every screen takes its colours from here, so that a theme never leaves a corner of another one
// behind.
//
// References: Classic is Kirari's own, drawn from its logo (navy steps, a cyan accent); Fluent, Windows 11's
// Media Player and WinUI 3's settings pages; Material, Material 3 expressive and YouTube's player, its tonal
// palettes computed from each accent; Minimal, mpv's uosc; Adwaita, GNOME's Showtime and preferences
// (libadwaita named colours); Salon, Netflix on a television since its 2025 redesign; MacOS, macOS 15: its
// QuickTime Player, System Settings and Control Centre; Glass, macOS 27's Liquid Glass: the player of the TV
// app, System Settings and Control Centre; Breeze, KDE's Breeze Dark.
//
// Saturated colours and opaque backgrounds everywhere: a player is watched in the dark, next to a bright
// image.
#pragma once

#include <cstdint>

#include <imgui.h>

namespace kirari::app::play {
enum class AccentColor : std::uint8_t;  // settings.h
enum class UiTheme : std::uint8_t;      // settings.h
}  // namespace kirari::app::play

namespace kirari::app::play::theme {

// --- Accent ---

// What is clicked or chosen. active: handle held; deep: background of a selection, white text on it; text: an
// accent-coloured text on the window; on: the ink of a control filled with accent.
struct Accent {
  ImVec4 accent;
  ImVec4 active;
  ImVec4 deep;
  ImVec4 text;
  ImVec4 on;
};

// --- Palette ---

// The backgrounds go up in steps: window, group, control, hover, press.
struct Palette {
  ImVec4 window;
  ImVec4 side;     // the navigation column
  ImVec4 page;     // behind the settings, beside the column
  ImVec4 popup;    // lists, menus and tooltips
  ImVec4 surface;  // a group of settings, or one row where each has its own card
  ImVec4 raised;   // fields, buttons, tabs
  ImVec4 raised_hover;
  ImVec4 raised_active;
  ImVec4 rail;  // the part of a slider still to come
  ImVec4 line;  // borders, rules, separators
  ImVec4 text;
  ImVec4 text_secondary;  // states and units, under the settings
  ImVec4 text_disabled;
  ImVec4 heading;       // section titles: a title, not a link
  ImVec4 chosen;        // the current item of a list or of the navigation
  ImVec4 chosen_hover;  // the same under the pointer
  ImVec4 on_chosen;
  ImVec4 item_hover;  // another item of the list under the pointer
  ImVec4 on_item_hover;
  ImVec4 good;  // recommended, everywhere
  ImVec4 warn;  // to read, not an error
};

// --- Shapes and layout ---

enum class Nav : std::uint8_t {
  Tabs,  // a column of categories, a row of tabs beside it
  List,  // every page in a column, with its icon
  Rail,  // the categories as icons over their names, connected buttons for the pages
};
enum class Rows : std::uint8_t {
  Columns,  // labels in a column, fields after them, titled boxes two by two
  Cards,    // one setting per row, its control at the right edge
};
// Of the menu over a video. Edge: a sheet over the whole height at the right, the bar beside it.
enum class Place : std::uint8_t { Side, Edge, Centre, Full };
enum class Mark : std::uint8_t { Fill, Bar };  // of the current item, besides its background
enum class Toggle : std::uint8_t { Box, Switch, Dot };
// What closes the menu: a cross at the right of its strip, bare or on a disc, macOS's lights over the column,
// an arrow before its title, or the cross of a window's title bar, KWin's or Windows'.
enum class Close : std::uint8_t { Cross, Disc, Lights, Back, Window, Caption };
// Where undo and redo stand: at either end of the page's strip, under the column, or under the page.
enum class UndoAt : std::uint8_t { Header, Start, Side, Foot };

// A switch, in points. knob_width 0: a disc.
struct SwitchShape {
  float width = 40.0F;
  float height = 20.0F;
  float border = 0.0F;
  float knob_off = 12.0F;
  float knob_on = 12.0F;
  float knob_width = 0.0F;
  bool check = false;    // a tick in the knob once on
  bool neutral = false;  // on in the text's colour, not in the accent
  ImVec4 track;          // off
  ImVec4 edge;           // off
  ImVec4 knob;           // off
  ImVec4 knob_lit;       // on
  ImVec4 ring;           // around the knob, on or off
};

struct SliderShape {
  float rail = 3.0F;
  float knob = 10.0F;
  float knob_width = 0.0F;  // 0: a disc
  float knob_gap = 0.0F;    // the rail stops this far from the knob, on both sides
  float inner = 0.0F;       // the accent disc in the middle of the knob
  bool filled = false;      // the rail takes the accent up to the knob
  bool accented = true;     // the knob takes the accent
  bool neutral = false;     // filled in the text's colour, not in the accent
  float edge = 0.0F;        // the knob's outline
  ImVec4 knob_color;        // when it does not take the accent
  ImVec4 knob_edge;

  float grab() const { return knob_width > 0.0F ? knob_width : knob; }
};

// Two or three choices side by side. gap 0 and a track: one control cut in parts.
struct SegmentShape {
  float gap = 8.0F;
  float pad = 0.0F;        // between the track's edge and the parts
  float round = 6.0F;      // of the track
  float part = 6.0F;       // of a part
  bool underline = false;  // an accent mark under the current one
  ImVec4 track;
  ImVec4 rest;
  ImVec4 lit;
  ImVec4 on_lit;
  ImVec4 off = {};  // the names of the other parts, the text's colour without
};

// What floats over the video: "Skip opening", and the corners of the short messages.
struct FloatShape {
  ImVec4 fill;
  ImVec4 edge;
  ImVec4 ink;
  ImVec4 lit;  // the background under the pointer
  ImVec4 ink_lit;
  float edge_width = 1.0F;
  float round = 6.0F;
  float text_size = 1.35F;  // × the font
  ImVec2 pad{24.0F, 13.0F};
  float message_round = 99.0F;
};

// A pane whose background is the picture behind it, blurred (glass_shape.h); spread 0: a flat colour.
// Lengths in points.
struct Pane {
  float spread = 0.0F;  // of the blur
  float lens = 0.0F;    // the width of the rim that bends the picture
  float shadow = 0.0F;
  ImVec4 tint;
  float saturation = 1.0F;
  float brightest = 1.0F;
  float rim = 0.0F;
  float grain = 0.0F;
  ImVec4 plain;  // where the picture cannot be read
  ImVec4 edge;   // a line around it, when the rim is not lit

  bool on() const { return spread > 0.0F; }
};

struct Look {
  Nav nav = Nav::Tabs;
  Rows rows = Rows::Columns;
  Place place = Place::Side;
  Mark mark = Mark::Fill;
  Toggle toggle = Toggle::Box;
  SwitchShape knob;
  SliderShape slider;
  SegmentShape segments;
  FloatShape skip;
  // Radii, in points.
  float window_round = 12.0F;
  float popup_round = 10.0F;
  float frame_round = 6.0F;
  float item_round = 0.0F;
  float group_round = 6.0F;
  float row_round = 0.0F;
  // Spacing, in points.
  ImVec2 window_pad{14.0F, 12.0F};
  ImVec2 frame_pad{10.0F, 6.0F};
  ImVec2 item_gap{10.0F, 8.0F};
  float frame_edge = 0.0F;  // the outline of fields and buttons
  float window_edge = 0.0F;
  // The menu, when it does not follow Classic's layout.
  float side_width = 224.0F;
  float side_item = 36.0F;  // the height of a page's line
  float header = 48.0F;     // the title's strip
  float title = 1.0F;       // the page's title, × the font
  float side_title = 1.0F;  // "Settings" over the column
  bool title_strong = true;
  bool title_centred = false;
  bool title_rule = false;   // a rule under the title
  bool page_titled = true;   // false: the column alone tells the page
  float title_bar = 0.0F;    // the height of the window's own title bar; 0: none
  float screen_edge = 0.0F;  // kept free at the edges of the screen (Place::Full)
  Close close = Close::Cross;
  UndoAt undo = UndoAt::Header;
  float page_pad = 24.0F;
  float row_least = 52.0F;      // the least height of a row
  float row_pad = 16.0F;        // on its sides
  float row_gap = 0.0F;         // 0: the rows touch, a rule between them
  float content_widest = 0.0F;  // 0: the settings take the page's width
  float panel_width = 1100.0F;
  float panel_height = 0.0F;  // 0: down to the bar
  bool describes = false;     // a line about the setting under its name
  bool tips_beside = false;   // the tooltip's text in a pane at the right (Full)
  bool blocks = false;        // the column and the page are two blocks, nothing between them
  bool strong_headings = true;
  bool chevron = true;         // of the lists: a chevron from the icon font, not ImGui's arrow
  bool updown = false;         // the chevron points both ways
  bool flat_lists = false;     // a list shows its frame under the pointer only
  float list_least = 0.0F;     // the least width of a list in a row
  float group_edge = 0.0F;     // the outline of a group of rows
  bool tiles = false;          // the pages' icons on coloured tiles
  bool chosen_strong = false;  // the current page's name in the weight of the titles
  bool page_trail = false;     // buttons back and forth through the pages seen, before the title
  bool capsules = false;       // the buttons of the strip gathered in capsules
  bool menu_check = false;     // a tick before the current line of a menu over the video, not a background
  bool toggle_words = false;   // "On" or "Off" beside a switch
  bool list_rules = false;     // rules between the blocks of pages
  bool block_names = false;    // or their names
  float block_gap = 0.0F;      // or a blank
  float scrim = 0.0F;          // how much the video darkens behind the menu
  // What the picture shows through: the playback bar's panels, the lists and menus, the settings window.
  Pane bar;
  Pane menus;
  Pane panel;
};

// A whole theme with one accent: its colours, its shapes.
struct Design {
  Palette palette;
  Accent accent;
  Look look;
};
Design design_of(UiTheme theme, AccentColor accent);  // theme_designs.cpp

// --- The theme in use ---

// Before apply_style: ImGui's style takes a copy of the colours.
void set_theme(UiTheme theme, AccentColor accent);
UiTheme current();
const Palette& colors();
const Look& look();
const ImVec4& accent();
const ImVec4& accent_active();
const ImVec4& accent_deep();
const ImVec4& accent_text();
const ImVec4& on_accent();

// ImGui's style for the theme in use, at scale 1.
void apply_style(ImGuiStyle& style);

// Black or white, whichever reads better on this background.
ImVec4 ink_on(ImVec4 background);
// The accent darkened just enough to carry white text (WCAG contrast of 4.6).
ImVec4 deepened(ImVec4 accent);

// The font of the titles (ui_fonts.h: LoadedFonts), given when the fonts load; the text's when there is none.
void set_strong_font(ImFont* font);
ImFont* strong_font();

// The background of a card over the video; transparent when a pane is behind it (glass_windows.h).
ImVec4 card_fill();

// The interface's scale: a point in pixels. ImGui's font size does not tell it, each theme having its own.
float unit();
// A share of ImGui's current font size, in whole pixels: ImGui rasterizes at whole sizes only, and would
// stretch the letters to reach any other, which blurs them.
float text_size(float share);

// --- Colour helpers ---

// The mix from a to b, t from 0 (a) to 1 (b), opacity included.
constexpr ImVec4 mix(ImVec4 a, ImVec4 b, float t) {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}

// The same colour, opacity changed.
constexpr ImVec4 with_alpha(ImVec4 c, float a) {
  return {c.x, c.y, c.z, a};
}

// 0xRRGGBB.
constexpr ImVec4 rgb(unsigned code, float a = 1.0F) {
  return {static_cast<float>((code >> 16U) & 0xFFU) / 255.0F,
          static_cast<float>((code >> 8U) & 0xFFU) / 255.0F, static_cast<float>(code & 0xFFU) / 255.0F, a};
}

}  // namespace kirari::app::play::theme
