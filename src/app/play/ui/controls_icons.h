// Colours and icons of the playback bar (controls_draw.cpp), drawn as lines with Dear ImGui: no icon font or
// image to load.
#pragma once

#include <imgui.h>

namespace kirari::app::play::icons {

// sRGB colours: white for the text and the icons, a light blue for the progress.
ImU32 white(float a);
ImU32 black(float a);
ImU32 accent(float a);

// What the drawings share: the list, the scale, the bar's opacity.
struct Pen {
  ImDrawList* list = nullptr;
  float scale = 1.0F;
  float opacity = 1.0F;
};

// Each icon is centred on c, in a square of side size.
void icon_play(const Pen& pen, ImVec2 c, float size);
void icon_pause(const Pen& pen, ImVec2 c, float size);
// In between: shape 0 play, 1 pause. The triangle cut into two trapezoids becomes the two bars.
void icon_play_pause(const Pen& pen, ImVec2 c, float size, float shape);
// muted: from 0 (the waves) to 1 (the cross), sliding from one to the other; reach: the waves pushed
// outwards, in grid units (hover).
void icon_volume(const Pen& pen, ImVec2 c, float size, float volume, float muted, float reach = 0.0F);
// Four corners: turned outwards to enter full screen, towards the centre to leave it. spread: the corners
// pushed in the direction they point, in grid units (negative: pulled in), like YouTube's on hover.
void icon_fullscreen(const Pen& pen, ImVec2 c, float size, bool leave, float spread = 0.0F);
// Subtitles: a rounded frame and two lines of text, underlined when a track is chosen.
void icon_subtitles(const Pen& pen, ImVec2 c, float size, bool on);
// Audio track: a globe, for the track's language; turn rotates its meridian (radians).
void icon_audio_track(const Pen& pen, ImVec2 c, float size, float turn = 0.0F);
// The cogwheel, rotated by angle radians.
void icon_gear(const Pen& pen, ImVec2 c, float size, float angle = 0.0F);
// Previous (direction −1) or next (+1) episode: a triangle against a bar (⏮ ⏭), the sign every player gives
// to the neighbouring track.
void icon_episode(const Pen& pen, ImVec2 c, float size, int direction);
// Previous (−1) or next (+1) chapter: a chevron (‹ ›), more discreet than the episodes.
void icon_chevron(const Pen& pen, ImVec2 c, float size, int direction);

}  // namespace kirari::app::play::icons
