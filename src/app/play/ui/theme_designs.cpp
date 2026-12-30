// The nine themes, one function each (theme.h): colours from each design system's published values, shapes
// in points. The interface is dark in all of them.
#include <array>
#include <cstddef>

#include "app/play/settings/settings.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::theme {
namespace {

// --- Accents ---

constexpr ImVec4 kWhite{1.0F, 1.0F, 1.0F, 1.0F};
constexpr ImVec4 kBlack{0.0F, 0.0F, 0.0F, 1.0F};
constexpr ImVec4 kNone{0.0F, 0.0F, 0.0F, 0.0F};

constexpr ImVec4 white(float a) {
  return with_alpha(kWhite, a);
}

// The hues every theme offers besides its own.
struct Hues {
  ImVec4 own;
  ImVec4 cyan = rgb(0x26B8FF);
  ImVec4 blue = rgb(0x5C8AFF);
  ImVec4 violet = rgb(0xA98BFF);
  ImVec4 sakura = rgb(0xFF70B0);

  ImVec4 of(AccentColor color) const {
    switch (color) {
      case AccentColor::Theme:
        return own;
      case AccentColor::Cyan:
        return cyan;
      case AccentColor::Blue:
        return blue;
      case AccentColor::Violet:
        return violet;
      case AccentColor::Sakura:
        return sakura;
    }
    return own;
  }
};

Accent accent_from(ImVec4 hue) {
  return {.accent = hue,
          .active = mix(hue, kWhite, 0.35F),
          .deep = deepened(hue),
          .text = mix(hue, kWhite, 0.25F),
          .on = ink_on(hue)};
}

// --- Classic ---

// The four hues are saturated and of similar lightness, so that white text on deep (contrast of at least 6:1)
// and the bar's readability do not change from one to another.
Accent classic_accent(AccentColor color) {
  constexpr ImVec4 kInk = rgb(0x0D121F);
  switch (color) {
    case AccentColor::Theme:
    case AccentColor::Cyan:
      break;
    case AccentColor::Blue:
      return {.accent = rgb(0x4D7DFF),
              .active = rgb(0x94B3FF),
              .deep = rgb(0x2440B8),
              .text = rgb(0x94B3FF),
              .on = kInk};
    case AccentColor::Violet:
      return {.accent = rgb(0xA070FF),
              .active = rgb(0xC7A8FF),
              .deep = rgb(0x592EBF),
              .text = rgb(0xC7A8FF),
              .on = kInk};
    case AccentColor::Sakura:
      return {.accent = rgb(0xFF70B0),
              .active = rgb(0xFFADD6),
              .deep = rgb(0xB0246B),
              .text = rgb(0xFFADD6),
              .on = kInk};
  }
  return {.accent = rgb(0x26B8FF),  // the logo's beam, saturated
          .active = rgb(0x80D6FF),
          .deep = rgb(0x0A5EA8),
          .text = rgb(0x80D6FF),
          .on = kInk};
}

// Kirari's own: translucent whites laid on the navy greyed it, so every step is opaque.
Design classic(AccentColor color) {
  const Accent accent = classic_accent(color);
  Design d{.palette = {.window = rgb(0x0A0F20),
                       .side = rgb(0x0A0F20),
                       .page = rgb(0x0A0F20),
                       .popup = rgb(0x0E142A),
                       .surface = rgb(0x121A33),
                       .raised = rgb(0x1C2747),
                       .raised_hover = rgb(0x273560),
                       .raised_active = rgb(0x31437A),
                       .rail = rgb(0x31437A),
                       .line = rgb(0x2C3A63),
                       .text = rgb(0xF7FAFF),
                       .text_secondary = rgb(0xB8C4E0),
                       .text_disabled = rgb(0x808CA8),
                       .heading = rgb(0xDBE6FF),
                       .chosen = accent.deep,
                       .chosen_hover = mix(accent.deep, accent.accent, 0.5F),
                       .on_chosen = rgb(0xF7FAFF),
                       .item_hover = rgb(0x273560),
                       .on_item_hover = rgb(0xF7FAFF),
                       .good = rgb(0x4DE07A),
                       .warn = rgb(0xFFC266)},
           .accent = accent,
           .look = {}};
  // The same field as a list, the current choice raised in it.
  d.look.segments = {.gap = 0.0F,
                     .pad = 3.0F,
                     .round = 5.0F,
                     .part = 4.0F,
                     .track = d.palette.raised,
                     .rest = {},
                     .lit = accent.deep,
                     .on_lit = d.palette.text,
                     .off = d.palette.text_secondary};
  d.look.item_round = 5.0F;
  d.look.chevron = false;
  d.look.panel_width = 1060.0F;
  d.look.skip = {.fill = with_alpha(d.palette.window, 0.92F),
                 .edge = with_alpha(d.palette.text, 0.9F),
                 .ink = d.palette.text,
                 .lit = d.palette.text,
                 .ink_lit = d.palette.window,
                 .edge_width = 2.0F};
  return d;
}

// --- Fluent ---

Design fluent(AccentColor color) {
  const Accent accent = accent_from(Hues{.own = rgb(0x26B8FF), .blue = rgb(0x7A9DFF)}.of(color));
  Design d{.palette = {.window = rgb(0x202020),
                       .side = rgb(0x202020),
                       .page = rgb(0x272727),
                       .popup = rgb(0x2C2C2C),
                       .surface = rgb(0x313131),
                       .raised = rgb(0x3D3D3D),
                       .raised_hover = rgb(0x454545),
                       .raised_active = rgb(0x383838),
                       .rail = rgb(0x9A9A9A),
                       .line = white(0.10F),
                       .text = kWhite,
                       .text_secondary = white(0.79F),
                       .text_disabled = white(0.54F),
                       .heading = kWhite,
                       .chosen = white(0.08F),
                       .chosen_hover = white(0.12F),
                       .on_chosen = kWhite,
                       .item_hover = white(0.06F),
                       .on_item_hover = kWhite,
                       .good = rgb(0x6CCB5F),
                       .warn = rgb(0xFCE100)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .mark = Mark::Bar,
                    .toggle = Toggle::Switch,
                    .window_round = 8.0F,
                    .popup_round = 8.0F,
                    .frame_round = 4.0F,
                    .item_round = 4.0F,
                    .group_round = 4.0F,
                    .row_round = 4.0F,
                    .frame_edge = 1.0F,
                    .window_edge = 1.0F,
                    .side_item = 32.0F,
                    .header = 62.0F,
                    .title = 1.9F,
                    .title_bar = 40.0F,
                    .close = Close::Caption,
                    .undo = UndoAt::Side,
                    .row_least = 64.0F,
                    .row_gap = 4.0F,
                    .panel_width = 900.0F,
                    .describes = true}};
  d.look.list_least = 120.0F;
  d.look.block_names = true;
  d.look.toggle_words = true;
  d.look.knob = {.width = 40.0F,
                 .height = 20.0F,
                 .border = 1.0F,
                 .knob_off = 12.0F,
                 .knob_on = 12.0F,
                 .track = with_alpha(kBlack, 0.10F),
                 .edge = white(0.60F),
                 .knob = white(0.79F),
                 .knob_lit = accent.on};
  d.look.slider = {.rail = 4.0F,
                   .knob = 20.0F,
                   .inner = 11.0F,
                   .filled = true,
                   .accented = false,
                   .knob_color = rgb(0x454545),
                   .knob_edge = kNone};
  d.look.segments = {.gap = 0.0F,
                     .round = 4.0F,
                     .part = 4.0F,
                     .underline = true,
                     .track = rgb(0x3D3D3D),
                     .rest = kNone,
                     .lit = rgb(0x4E4E4E),
                     .on_lit = kWhite};
  d.look.skip = {.fill = rgb(0x2C2C2C, 0.96F),
                 .edge = white(0.12F),
                 .ink = kWhite,
                 .lit = rgb(0x383838),
                 .ink_lit = kWhite,
                 .round = 4.0F,
                 .text_size = 1.05F,
                 .pad = {18.0F, 11.0F},
                 .message_round = 6.0F};
  // Acrylic: a wide blur, a tint and a fine noise.
  d.look.bar = {.spread = 30.0F,
                .tint = rgb(0x202020, 0.72F),
                .saturation = 1.3F,
                .brightest = 0.45F,
                .grain = 0.02F,
                .plain = rgb(0x202020, 0.92F),
                .edge = white(0.10F)};
  return d;
}

// --- Material ---

// The tonal palette of each seed colour, as Material's colour utilities compute it (scheme "tonal spot",
// dark).
struct Tones {
  unsigned primary, on_primary, chosen, on_chosen;
  unsigned surface, low, container, high, highest;
  unsigned text, variant, outline, outline_variant;
};
constexpr Tones kCyanTones{0x87CEFF, 0x00344D, 0x344863, 0xD4E3FF, 0x0C141B, 0x141D23, 0x182127,
                           0x222B32, 0x2D363D, 0xDBE4ED, 0xBCC8D3, 0x86929D, 0x3D4851};
constexpr Tones kBlueTones{0xB4C5FF, 0x002979, 0x454364, 0xE3DFFF, 0x10131C, 0x191B25, 0x1D1F29,
                           0x272A34, 0x32343F, 0xE1E1EF, 0xC3C6D6, 0x8D909F, 0x434654};
constexpr Tones kVioletTones{0xD2BBFF, 0x3F008E, 0x523F5F, 0xF3DAFF, 0x15121C, 0x1D1A24, 0x221E28,
                             0x2C2833, 0x37333E, 0xE8DFEE, 0xCCC3D5, 0x958E9E, 0x4A4453};
constexpr Tones kSakuraTones{0xFFB0CD, 0x640039, 0x653B42, 0xFFD9DE, 0x1C1014, 0x25181D, 0x291C21,
                             0x35262B, 0x403136, 0xF5DCE3, 0xDBBFC8, 0xA38A92, 0x554148};

const Tones& tones_of(AccentColor color) {
  switch (color) {
    case AccentColor::Theme:
    case AccentColor::Cyan:
      return kCyanTones;
    case AccentColor::Blue:
      return kBlueTones;
    case AccentColor::Violet:
      return kVioletTones;
    case AccentColor::Sakura:
      return kSakuraTones;
  }
  return kCyanTones;
}

Design material(AccentColor color) {
  const Tones& t = tones_of(color);
  const ImVec4 text = rgb(t.text);
  Design d{.palette = {.window = rgb(t.low),
                       .side = rgb(t.low),
                       .page = rgb(t.low),
                       .popup = rgb(t.container),
                       .surface = rgb(t.high),
                       .raised = rgb(t.highest),
                       .raised_hover = mix(rgb(t.highest), text, 0.08F),
                       .raised_active = mix(rgb(t.highest), text, 0.14F),
                       .rail = mix(rgb(t.high), text, 0.26F),
                       .line = rgb(t.outline_variant),
                       .text = text,
                       .text_secondary = rgb(t.variant),
                       .text_disabled = rgb(t.outline),
                       .heading = rgb(t.primary),
                       .chosen = rgb(t.chosen),
                       .chosen_hover = mix(rgb(t.chosen), rgb(t.on_chosen), 0.10F),
                       .on_chosen = rgb(t.on_chosen),
                       .item_hover = with_alpha(text, 0.08F),
                       .on_item_hover = text,
                       .good = rgb(0x8FD88B),
                       .warn = rgb(0xFFC266)},
           .accent = {.accent = rgb(t.primary),
                      .active = mix(rgb(t.primary), kWhite, 0.35F),
                      .deep = rgb(t.chosen),
                      .text = rgb(t.primary),
                      .on = rgb(t.on_primary)},
           .look = {.nav = Nav::Rail,
                    .rows = Rows::Cards,
                    .place = Place::Edge,
                    .toggle = Toggle::Switch,
                    .window_round = 28.0F,
                    .popup_round = 16.0F,
                    .frame_round = 16.0F,
                    .item_round = 12.0F,
                    .group_round = 20.0F,
                    .row_round = 4.0F,
                    .frame_pad = {14.0F, 7.0F},
                    .side_width = 100.0F,
                    .side_item = 56.0F,
                    .header = 68.0F,
                    .title = 2.0F,
                    .title_strong = false,
                    .close = Close::Disc,
                    .undo = UndoAt::Side,
                    .page_pad = 16.0F,
                    .row_least = 64.0F,
                    .row_gap = 2.0F,
                    .panel_width = 600.0F,
                    .describes = true,
                    .strong_headings = false}};
  d.look.knob = {.width = 52.0F,
                 .height = 32.0F,
                 .border = 2.0F,
                 .knob_off = 16.0F,
                 .knob_on = 24.0F,
                 .check = true,
                 .track = rgb(t.highest),
                 .edge = rgb(t.outline),
                 .knob = rgb(t.outline),
                 .knob_lit = rgb(t.on_primary)};
  d.look.menu_check = true;
  d.look.slider = {.rail = 14.0F, .knob = 34.0F, .knob_width = 4.0F, .knob_gap = 6.0F};
  d.look.segments = {.gap = 2.0F,
                     .round = 18.0F,
                     .part = 8.0F,
                     .track = kNone,
                     .rest = rgb(t.chosen),
                     .lit = rgb(t.primary),
                     .on_lit = rgb(t.on_primary)};
  d.look.skip = {.fill = rgb(0x121214, 0.80F),
                 .edge = kNone,
                 .ink = kWhite,
                 .lit = rgb(0x3A3A3E, 0.94F),
                 .ink_lit = kWhite,
                 .edge_width = 0.0F,
                 .round = 24.0F,
                 .text_size = 1.05F,
                 .pad = {22.0F, 14.0F},
                 .message_round = 8.0F};
  // The capsules of the bar, as on YouTube.
  d.look.bar = {.spread = 14.0F, .tint = rgb(0x121214, 0.58F), .plain = rgb(0x121214, 0.64F)};
  return d;
}

// --- Minimal ---

// Flat black blocks, one weight of line, the cursor in white: the accent only marks the time played.
Design minimal(AccentColor color) {
  const Accent accent = accent_from(Hues{.own = kWhite}.of(color));
  Design d{.palette = {.window = with_alpha(kBlack, 0.92F),
                       .side = with_alpha(kBlack, 0.92F),
                       .page = with_alpha(kBlack, 0.92F),
                       .popup = rgb(0x0C0C0C),
                       .surface = kNone,
                       .raised = rgb(0x242424),
                       .raised_hover = rgb(0x3A3A3A),
                       .raised_active = rgb(0x505050),
                       .rail = rgb(0x4A4A4A),
                       .line = white(0.16F),
                       .text = kWhite,
                       .text_secondary = rgb(0xC9C9C9),
                       .text_disabled = rgb(0x969696),
                       .heading = rgb(0xA8A8A8),
                       .chosen = white(0.16F),
                       .chosen_hover = kWhite,
                       .on_chosen = kWhite,
                       .item_hover = kWhite,
                       .on_item_hover = kBlack,
                       .good = rgb(0x7BE08F),
                       .warn = rgb(0xFFC266)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .place = Place::Centre,
                    .toggle = Toggle::Dot,
                    .window_round = 4.0F,
                    .popup_round = 4.0F,
                    .frame_round = 3.0F,
                    .item_round = 3.0F,
                    .group_round = 3.0F,
                    .row_round = 3.0F,
                    .item_gap = {10.0F, 6.0F},
                    .side_width = 210.0F,
                    .side_item = 34.0F,
                    .header = 42.0F,
                    .page_pad = 8.0F,
                    .row_least = 36.0F,
                    .row_pad = 12.0F,
                    .panel_width = 760.0F,
                    .panel_height = 600.0F,
                    .blocks = true,
                    .strong_headings = false}};
  d.look.flat_lists = true;
  d.look.slider = {.rail = 2.0F, .knob = 10.0F, .filled = true, .accented = false, .knob_color = kWhite};
  d.look.segments = {.gap = 0.0F,
                     .round = 3.0F,
                     .part = 3.0F,
                     .track = rgb(0x242424),
                     .rest = kNone,
                     .lit = kWhite,
                     .on_lit = kBlack};
  d.look.skip = {.fill = rgb(0x000000, 0.88F),
                 .edge = kNone,
                 .ink = kWhite,
                 .lit = kWhite,
                 .ink_lit = kBlack,
                 .edge_width = 0.0F,
                 .round = 4.0F,
                 .text_size = 1.05F,
                 .pad = {16.0F, 12.0F},
                 .message_round = 4.0F};
  return d;
}

// --- Adwaita ---

Design adwaita(AccentColor color) {
  // GNOME's own accents, which carry white text.
  const ImVec4 hue = Hues{.own = rgb(0x3584E4),
                          .cyan = rgb(0x2190A4),
                          .blue = rgb(0x3584E4),
                          .violet = rgb(0x9141AC),
                          .sakura = rgb(0xD56199)}
                         .of(color);
  Accent accent = accent_from(hue);
  accent.on = kWhite;
  accent.text = color == AccentColor::Theme ? rgb(0x81D0FF) : mix(hue, kWhite, 0.5F);
  Design d{.palette = {.window = rgb(0x222226),
                       .side = rgb(0x2E2E32),
                       .page = rgb(0x222226),
                       .popup = rgb(0x36363A),
                       .surface = rgb(0x353538),
                       .raised = rgb(0x47474B),
                       .raised_hover = rgb(0x515155),
                       .raised_active = rgb(0x636367),
                       .rail = rgb(0x58585C),
                       .line = with_alpha(rgb(0x000006), 0.36F),
                       .text = kWhite,
                       .text_secondary = white(0.72F),
                       .text_disabled = white(0.52F),
                       .heading = kWhite,
                       .chosen = white(0.12F),
                       .chosen_hover = white(0.16F),
                       .on_chosen = kWhite,
                       .item_hover = white(0.09F),
                       .on_item_hover = kWhite,
                       .good = rgb(0x8DE698),
                       .warn = rgb(0xFFC057)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .place = Place::Centre,
                    .toggle = Toggle::Switch,
                    .window_round = 15.0F,
                    .popup_round = 15.0F,
                    .frame_round = 9.0F,
                    .item_round = 9.0F,
                    .group_round = 12.0F,
                    .frame_pad = {12.0F, 7.0F},
                    .side_width = 248.0F,
                    .title_centred = true,
                    .close = Close::Disc,
                    .undo = UndoAt::Start,
                    .row_least = 54.0F,
                    .row_pad = 14.0F,
                    .content_widest = 640.0F,
                    .panel_width = 940.0F,
                    .panel_height = 660.0F,
                    .describes = true}};
  d.look.flat_lists = true;
  d.look.list_rules = true;
  d.look.scrim = 0.45F;
  d.look.knob = {.width = 46.0F,
                 .height = 26.0F,
                 .knob_off = 20.0F,
                 .knob_on = 20.0F,
                 .track = white(0.20F),
                 .edge = kNone,
                 .knob = rgb(0xD8D8DB),
                 .knob_lit = kWhite};
  d.look.menu_check = true;
  d.look.slider = {
      .rail = 8.0F, .knob = 20.0F, .filled = true, .accented = false, .knob_color = rgb(0xE8E8EA)};
  d.look.segments = {.gap = 2.0F,
                     .pad = 3.0F,
                     .round = 12.0F,
                     .part = 9.0F,
                     .track = rgb(0x434346),
                     .rest = kNone,
                     .lit = rgb(0x68686B),
                     .on_lit = kWhite};
  d.look.skip = {.fill = rgb(0x36363A, 0.96F),
                 .edge = kNone,
                 .ink = kWhite,
                 .lit = rgb(0x46464A),
                 .ink_lit = kWhite,
                 .edge_width = 0.0F,
                 .round = 24.0F,
                 .text_size = 1.05F,
                 .pad = {24.0F, 13.0F}};
  return d;
}

// --- Salon ---

Design salon(AccentColor color) {
  // The red is for what was watched and for the logo: what is pressed or read is white.
  Accent accent = accent_from(Hues{.own = rgb(0xE50914)}.of(color));
  accent.text = kWhite;
  Design d{.palette = {.window = rgb(0x000000),
                       .side = rgb(0x000000),
                       .page = rgb(0x000000),
                       .popup = rgb(0x0C0C0C),
                       .surface = kNone,
                       .raised = rgb(0x262626),
                       .raised_hover = rgb(0x3A3A3A),
                       .raised_active = rgb(0x4D4D4D),
                       .rail = rgb(0x4D4D4D),
                       .line = white(0.18F),
                       .text = kWhite,
                       .text_secondary = rgb(0xC4C4C4),
                       .text_disabled = rgb(0x919191),
                       .heading = rgb(0xC4C4C4),
                       .chosen = white(0.16F),
                       .chosen_hover = white(0.24F),
                       .on_chosen = kWhite,
                       .item_hover = kWhite,
                       .on_item_hover = kBlack,
                       .good = rgb(0x5FD98A),
                       .warn = rgb(0xFFCF6B)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .place = Place::Full,
                    .toggle = Toggle::Switch,
                    .window_round = 16.0F,
                    .popup_round = 10.0F,
                    .frame_round = 10.0F,
                    .item_round = 8.0F,
                    .group_round = 12.0F,
                    .row_round = 12.0F,
                    .frame_pad = {14.0F, 7.0F},
                    .side_width = 300.0F,
                    .side_item = 50.0F,
                    .header = 104.0F,
                    .title = 1.5F,
                    .side_title = 2.0F,
                    .page_titled = false,
                    .screen_edge = 36.0F,
                    .close = Close::Back,
                    .undo = UndoAt::Side,
                    .row_least = 58.0F,
                    .row_gap = 2.0F,
                    .tips_beside = true}};
  d.look.flat_lists = true;
  d.look.knob = {.width = 50.0F,
                 .height = 28.0F,
                 .knob_off = 20.0F,
                 .knob_on = 20.0F,
                 .neutral = true,
                 .track = white(0.28F),
                 .edge = kNone,
                 .knob = kWhite,
                 .knob_lit = rgb(0x000000)};
  d.look.menu_check = true;
  d.look.slider = {
      .rail = 6.0F, .knob = 20.0F, .filled = true, .accented = false, .neutral = true, .knob_color = kWhite};
  d.look.segments = {.gap = 2.0F,
                     .pad = 3.0F,
                     .round = 12.0F,
                     .part = 10.0F,
                     .track = white(0.10F),
                     .rest = kNone,
                     .lit = kWhite,
                     .on_lit = rgb(0x000000)};
  d.look.skip = {.fill = kWhite,
                 .edge = kNone,
                 .ink = rgb(0x000000),
                 .lit = rgb(0xD9D9D9),
                 .ink_lit = rgb(0x000000),
                 .edge_width = 0.0F,
                 .round = 30.0F,
                 .text_size = 1.25F,
                 .pad = {30.0F, 16.0F},
                 .message_round = 6.0F};
  return d;
}

// --- macOS ---

// Sequoia, the last one before Liquid Glass: flat greys, small switches, round knobs.
Design macos(AccentColor color) {
  Accent accent = accent_from(Hues{.own = rgb(0x0A84FF)}.of(color));
  accent.on = color == AccentColor::Theme ? kWhite : accent.on;
  Design d{.palette = {.window = rgb(0x1E1E20),
                       .side = rgb(0x2A2A2D),
                       .page = rgb(0x1E1E20),
                       .popup = with_alpha(rgb(0x2A2A2D), 0.98F),
                       .surface = rgb(0x272729),
                       .raised = rgb(0x414144),
                       .raised_hover = rgb(0x4E4E51),
                       .raised_active = rgb(0x5E5E61),
                       .rail = rgb(0x515154),
                       .line = white(0.11F),
                       .text = kWhite,
                       .text_secondary = white(0.66F),
                       .text_disabled = white(0.50F),
                       .heading = kWhite,
                       .chosen = accent.deep,
                       .chosen_hover = mix(accent.deep, kWhite, 0.12F),
                       .on_chosen = kWhite,
                       .item_hover = white(0.10F),
                       .on_item_hover = kWhite,
                       .good = rgb(0x30D158),
                       .warn = rgb(0xFFD257)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .place = Place::Centre,
                    .toggle = Toggle::Switch,
                    .window_round = 11.0F,
                    .popup_round = 7.0F,
                    .frame_round = 6.0F,
                    .item_round = 5.0F,
                    .group_round = 7.0F,
                    .frame_pad = {10.0F, 4.0F},
                    .window_edge = 1.0F,
                    .side_width = 222.0F,
                    .side_item = 32.0F,
                    .header = 52.0F,
                    .title = 1.12F,
                    .close = Close::Lights,
                    .page_pad = 20.0F,
                    .row_least = 44.0F,
                    .row_pad = 12.0F,
                    .panel_width = 860.0F,
                    .panel_height = 660.0F,
                    .describes = true}};
  d.look.updown = true;
  d.look.flat_lists = true;
  d.look.tiles = true;
  d.look.page_trail = true;
  d.look.block_gap = 12.0F;
  d.look.knob = {.width = 32.0F,
                 .height = 18.0F,
                 .knob_off = 16.0F,
                 .knob_on = 16.0F,
                 .track = white(0.22F),
                 .edge = kNone,
                 .knob = rgb(0xD6D6D8),
                 .knob_lit = kWhite};
  d.look.menu_check = true;
  d.look.slider = {
      .rail = 4.0F, .knob = 18.0F, .filled = true, .accented = false, .knob_color = rgb(0xE6E6E8)};
  d.look.segments = {.gap = 0.0F,
                     .pad = 1.0F,
                     .round = 6.0F,
                     .part = 5.0F,
                     .track = rgb(0x38383B),
                     .rest = kNone,
                     .lit = rgb(0x6A6A6E),
                     .on_lit = kWhite};
  d.look.skip = {.fill = rgb(0x1E1E20, 0.86F),
                 .edge = white(0.18F),
                 .ink = kWhite,
                 .lit = rgb(0x46464A, 0.94F),
                 .ink_lit = kWhite,
                 .round = 8.0F,
                 .text_size = 1.08F,
                 .pad = {20.0F, 12.0F},
                 .message_round = 10.0F};
  return d;
}

// --- Glass ---

// macOS 27: a window of one radius, its column over its whole height, capsules for what is pressed. What
// floats over the video bends and blurs it. The text stays white, so the glass never lets through more light
// than white text can stand on (WCAG contrast of 4.5).
Design glass(AccentColor color) {
  Design d = macos(color);
  d.look.window_round = 18.0F;
  d.look.popup_round = 14.0F;
  d.look.frame_round = 14.0F;
  d.look.item_round = 8.0F;
  d.look.group_round = 13.0F;
  d.look.frame_pad = {13.0F, 5.0F};
  d.look.side_width = 232.0F;
  d.look.side_item = 34.0F;
  d.look.panel_width = 900.0F;
  d.look.row_least = 48.0F;
  d.look.row_pad = 14.0F;
  d.look.capsules = true;
  d.look.chosen_strong = true;
  d.look.knob = {.width = 50.0F,
                 .height = 24.0F,
                 .knob_off = 20.0F,
                 .knob_on = 20.0F,
                 .knob_width = 30.0F,
                 .track = white(0.22F),
                 .edge = kNone,
                 .knob = kWhite,
                 .knob_lit = kWhite};
  d.look.slider = {.rail = 5.0F,
                   .knob = 16.0F,
                   .knob_width = 24.0F,
                   .filled = true,
                   .accented = false,
                   .knob_color = kWhite};
  d.look.segments = {.gap = 0.0F,
                     .pad = 2.0F,
                     .round = 16.0F,
                     .part = 14.0F,
                     .track = white(0.12F),
                     .rest = kNone,
                     .lit = white(0.28F),
                     .on_lit = kWhite};
  d.look.skip.fill = rgb(0x101014, 0.62F);
  d.look.skip.edge = white(0.36F);
  d.look.skip.lit = rgb(0x4A4A52, 0.78F);
  d.look.skip.round = 24.0F;
  d.look.skip.pad = {22.0F, 13.0F};
  d.look.skip.message_round = 99.0F;
  constexpr ImVec4 kInk = rgb(0x141418);
  d.look.bar = {.spread = 7.0F,
                .lens = 18.0F,
                .shadow = 18.0F,
                .tint = with_alpha(kInk, 0.16F),
                .saturation = 1.45F,
                .brightest = 0.21F,
                .rim = 1.0F,
                .plain = rgb(0x101014, 0.60F)};
  d.look.menus = d.look.bar;
  d.look.menus.spread = 14.0F;
  d.look.menus.lens = 18.0F;
  d.look.menus.tint = with_alpha(kInk, 0.22F);
  d.look.menus.plain = rgb(0x26262A, 0.98F);
  d.look.panel = d.look.menus;
  d.look.panel.spread = 34.0F;
  d.look.panel.lens = 12.0F;
  d.look.panel.shadow = 44.0F;
  d.look.panel.rim = 0.4F;  // its page covers most of it
  d.look.panel.tint = with_alpha(kInk, 0.55F);
  d.look.panel.plain = rgb(0x1D1D20);
  // Over a blurred picture, the steps are veils of white and not greys.
  d.palette.window = rgb(0x1D1D20, 0.0F);
  d.palette.side = white(0.07F);
  d.palette.popup = rgb(0x26262A, 0.0F);
  d.palette.surface = white(0.08F);
  d.palette.raised = white(0.14F);
  d.palette.raised_hover = white(0.22F);
  d.palette.raised_active = white(0.30F);
  d.palette.rail = white(0.24F);
  d.palette.line = white(0.14F);
  return d;
}

// --- Breeze ---

Design breeze(AccentColor color) {
  const Accent accent = accent_from(Hues{.own = rgb(0x3DAEE9)}.of(color));
  constexpr ImVec4 kText = rgb(0xFCFCFC);
  Design d{.palette = {.window = rgb(0x202326),
                       .side = rgb(0x141618),
                       .page = rgb(0x202326),
                       .popup = rgb(0x25282B),
                       .surface = rgb(0x1A1D1F),
                       .raised = rgb(0x31353A),
                       .raised_hover = rgb(0x363D44),
                       .raised_active = mix(rgb(0x31353A), accent.accent, 0.32F),
                       .rail = rgb(0x43474A),
                       .line = with_alpha(kText, 0.20F),
                       .text = kText,
                       .text_secondary = rgb(0xB3BAC2),
                       .text_disabled = rgb(0x8A9197),
                       .heading = kText,
                       .chosen = accent.deep,
                       .chosen_hover = mix(accent.deep, accent.accent, 0.25F),
                       .on_chosen = kText,
                       .item_hover = with_alpha(accent.accent, 0.16F),
                       .on_item_hover = kText,
                       .good = rgb(0x27C96F),
                       .warn = rgb(0xF6A04C)},
           .accent = accent,
           .look = {.nav = Nav::List,
                    .rows = Rows::Cards,
                    .place = Place::Centre,
                    .toggle = Toggle::Switch,
                    .window_round = 6.0F,
                    .popup_round = 6.0F,
                    .frame_round = 5.0F,
                    .item_round = 5.0F,
                    .group_round = 5.0F,
                    .frame_edge = 1.0F,
                    .window_edge = 1.0F,
                    .header = 50.0F,
                    .title = 1.42F,
                    .title_strong = false,
                    .title_rule = true,
                    .title_bar = 38.0F,
                    .close = Close::Window,
                    .undo = UndoAt::Foot,
                    .row_pad = 14.0F,
                    .panel_width = 980.0F,
                    .panel_height = 710.0F,
                    .describes = true}};
  d.look.list_least = 160.0F;
  d.look.scrim = 0.30F;
  d.look.group_edge = 1.0F;
  d.look.list_rules = true;
  d.look.knob = {.width = 42.0F,
                 .height = 22.0F,
                 .border = 1.0F,
                 .knob_off = 22.0F,
                 .knob_on = 22.0F,
                 .track = rgb(0x25282B),
                 .edge = with_alpha(kText, 0.34F),
                 .knob = rgb(0x31353A),
                 .knob_lit = rgb(0x31353A),
                 .ring = rgb(0xDFE3E6)};
  d.look.menu_check = true;
  d.look.slider = {.rail = 6.0F,
                   .knob = 18.0F,
                   .filled = true,
                   .accented = false,
                   .edge = 1.5F,
                   .knob_color = rgb(0x31353A),
                   .knob_edge = rgb(0xDFE3E6)};
  d.look.segments = {.gap = 0.0F,
                     .round = 5.0F,
                     .part = 5.0F,
                     .track = rgb(0x31353A),
                     .rest = kNone,
                     .lit = accent.deep,
                     .on_lit = kText};
  d.look.skip = {.fill = rgb(0x202326, 0.92F),
                 .edge = rgb(0xFCFCFC, 0.30F),
                 .ink = rgb(0xFCFCFC),
                 .lit = mix(rgb(0x202326), accent.accent, 0.4F),
                 .ink_lit = rgb(0xFCFCFC),
                 .round = 5.0F,
                 .text_size = 1.05F,
                 .pad = {18.0F, 12.0F},
                 .message_round = 5.0F};
  // KWin's blur behind a translucent panel.
  d.look.bar = {.spread = 24.0F,
                .shadow = 16.0F,
                .tint = rgb(0x202326, 0.80F),
                .saturation = 1.4F,
                .plain = rgb(0x202326, 0.92F),
                .edge = rgb(0xFCFCFC, 0.20F)};
  return d;
}

}  // namespace

Design design_of(UiTheme theme, AccentColor accent) {
  switch (theme) {
    case UiTheme::Classic:
      break;
    case UiTheme::Fluent:
      return fluent(accent);
    case UiTheme::Material:
      return material(accent);
    case UiTheme::Minimal:
      return minimal(accent);
    case UiTheme::Adwaita:
      return adwaita(accent);
    case UiTheme::Salon:
      return salon(accent);
    case UiTheme::Breeze:
      return breeze(accent);
    case UiTheme::MacOS:
      return macos(accent);
    case UiTheme::Glass:
      return glass(accent);
  }
  return classic(accent);
}

}  // namespace kirari::app::play::theme
