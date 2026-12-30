// The pieces every playback bar is made of: the zones that take the mouse, shades and panels, texts, the
// progress bar with its chapters, its bubble and its thumbnails, and the volume slider.
#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/session/chapters.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {

// --- Zones ---

// A part of the bar that takes the mouse, open until end_zone: the pen draws in it. Empty places of it do not
// pause the video, and keep the bar on screen; not a zone in the middle of the picture (holds false), where
// the pointer comes to rest.
void begin_zone(Overlay& o, const char* id, ImVec2 min, ImVec2 max);
void end_zone(Overlay& o, bool holds = true);

// --- Shades and panels ---

struct ShadeStop {
  float at = 0.0F;    // from the top (0) to the bottom (1) of the shade
  float dark = 0.0F;  // the opacity of the black there
};
// A vertical shade over the whole width: with a few stops along a curve, it has no visible edge where it
// starts, unlike a single slope.
void shade(const Overlay& o, float top, float bottom, std::initializer_list<ShadeStop> stops);
// A round shade, dark in its centre.
void round_shade(const Overlay& o, ImVec2 centre, ImVec2 radius, float dark);

// A panel laid on the video: a soft shadow, a background, a rim. Rounded by `round` points.
struct Panel {
  ImVec4 fill;
  ImVec4 edge;
  float round = 8.0F;
  float shadow = 0.0F;                // how far the shadow goes, in points
  bool lit = false;                   // the rim catches the light at the top and at the bottom
  const theme::Pane* pane = nullptr;  // the picture behind it, in place of the background and the rim
};
void draw_panel(const Overlay& o, ImDrawList* list, ImVec2 min, ImVec2 max, const Panel& panel);

// --- Texts ---

struct TextLook {
  float size = 1.0F;  // × the interface's font
  float alpha = 1.0F;
  bool strong = false;
  bool shadow = false;  // over the video, without a background
};
float text_width(std::string_view text, const TextLook& look = {});
float text_height(const TextLook& look = {});
// The text from its left edge, centred on y; its width.
float draw_text(const Overlay& o, ImVec2 left_middle, std::string_view text, const TextLook& look = {},
                std::optional<ImVec4> color = std::nullopt);

// Kirari's logo in a square of `side` points, its top left corner at `at`; nothing if it did not decode.
void draw_logo(const Overlay& o, ImVec2 at, float side, float round);

// The title of the video, cut to the room.
std::string title_in(const Overlay& o, float room, const TextLook& look);
// The current chapter's title; empty when it has none.
std::string chapter_title(const Overlay& o);

// "12:34", and "23:40" or "−11:06" with the remaining time.
struct ClockText {
  std::string position;
  std::string total;
};
ClockText clock_text(const ControlsView& view, bool remaining_time);
// The same at the widest it gets in this video, measured on the digits shown: a button at the limit would
// come and go as the time runs.
ClockText widest_clock(const ControlsView& view, bool remaining_time);
// A button over a text drawn as the time: the total duration or the remaining time, like YouTube. Nothing for
// a video of unknown duration.
void clock_button(Overlay& o, ImVec2 min, ImVec2 max);

// --- Tooltips and bubble ---

// The tooltip of the last item, above it.
void tooltip(std::string_view text);
// That of the settings button, with the step of the chain that is missing, and how to try it again.
void settings_tooltip(std::string_view chain_note, float scale);
// A text centred on x, above bottom, kept between min_x and max_x, a longer one (a chapter's title) cut with
// "…". In the foreground: it goes past the top of the bar's window.
void bubble(const Overlay& o, float x, float bottom, std::string_view whole, float min_x, float max_x);

// --- Progress bar ---

// What the pointer does on the progress bar, and where playback is.
struct Seek {
  ImVec2 span;           // its left and right ends
  float y = 0.0F;        // its middle
  float played = 0.0F;   // from 0 to 1
  float pointer = 0.0F;  // the same, under the mouse
  bool lit = false;      // hovered or held, on a video that can seek
  float hover = 0.0F;    // springs, around 0 to 1
  float press = 0.0F;

  float x_of(float fraction) const { return span.x + fraction * (span.y - span.x); }
};
// Takes the mouse over the bar, `tall` pixels around its middle, and seeks.
Seek take_seek(Overlay& o, ImVec2 span, float y, float tall);

struct RailLook {
  float thick = 4.0F;        // in points
  float thick_lit = 6.0F;    // hovered
  float gap = 3.0F;          // between two chapters; 0: a single rail
  bool round = true;         // the two ends of the rail
  bool round_parts = false;  // those of each chapter too
  bool kinds = false;        // the opening, the ending and the preview in their colour
  ImVec4 rest;               // still to come
  ImVec4 ghost;              // up to the pointer
  ImVec4 played;
  ImVec4 cut;  // over the chapters when gap is 0: a notch of this colour; transparent: none
  // The knob, by its diameters: at rest and hovered.
  float knob = 0.0F;
  float knob_lit = 15.0F;
  float knob_width = 0.0F;  // a knob wider than tall, at rest; 0: a disc
  ImVec4 knob_color;
  float knob_edge = 0.0F;  // an outline, inside
  ImVec4 edge_color;
  float inner = 0.0F;  // a disc of the played colour in the middle
};
void draw_rail(const Overlay& o, const Seek& seek, const RailLook& rail);
// The time under the pointer, its chapter, and the thumbnail above them. bottom: of the bubble.
void draw_seek_hint(const Overlay& o, const Seek& seek, float bottom);
// The colour of a chapter: opening sea green, ending purple, preview white; transparent for another.
ImVec4 chapter_color(ChapterKind kind);
// Calls back with the start and the end of each chapter as fractions of the video; once with the whole when
// it has none.
template <class Each>
void each_chapter(const ControlsView& view, Each&& each) {
  const auto at = [&](std::int64_t us) { return static_cast<float>(fraction_of(us, view.duration_us)); };
  float from = 0.0F;
  ChapterKind kind = ChapterKind::Other;
  if (view.duration_us > 0) {
    for (std::size_t k = 0; k < view.chapters.size(); ++k) {
      const float start = at(view.chapters[k].start_us);
      if (start > from && start < 1.0F) {
        each(from, start, kind);
        from = start;
      }
      if (start < 1.0F) kind = chapter_kind(view.chapters, k);
    }
  }
  each(from, 1.0F, kind);
}

// --- Volume ---

struct VolumeLook {
  float thick = 3.0F;
  float knob = 11.0F;
  ImVec4 rest;
  ImVec4 filled;
  ImVec4 knob_color;
  float knob_edge = 0.0F;
  ImVec4 edge_color;
  float inner = 0.0F;       // a disc of the filled colour in the middle of the knob
  bool unity = true;        // a mark at 100 %, the slider going to 150 %
  float knob_width = 0.0F;  // a knob wider than tall; 0: a disc
};
// The slider from left to right, `tall` pixels of it taking the mouse. shown, from 0 to 1: how far it is
// open.
void volume_slider(Overlay& o, ImVec2 left_middle, float width, float tall, const VolumeLook& look,
                   float shown = 1.0F);
// A volume slider that stays closed until the pointer comes to its button: how far it is open, from 0 to 1,
// as of the last frame.
float sound_open();
// Follows the pointer for the next one: over min to max, button and slider included, or dragging.
void follow_sound(Overlay& o, ImVec2 min, ImVec2 max);
// The volume from 0 to 1, muted included.
float volume_level(const Controls& controls);

}  // namespace kirari::app::play::overlay
