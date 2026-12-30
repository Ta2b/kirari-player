// The home screen as each design system lays it out: a whole page for the window, with the videos to resume
// by their image. This header holds the pieces the pages share, one file per theme places them.
//
// Places are in points from the top left corner of the page; text sizes in CSS pixels, where the text of the
// interface has 14, whatever the theme's font.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/ui/home/home_stills.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

struct ImTextureData;

namespace kirari::app::play::home {

struct Rect {
  float x = 0.0F;
  float y = 0.0F;
  float w = 0.0F;
  float h = 0.0F;
  float right() const { return x + w; }
  float bottom() const { return y + h; }
  float middle() const { return y + h * 0.5F; }
};

struct Page {
  HomeView& view;
  HomeStills& stills;
  ImTextureData* logo;
  bool covered = false;  // the settings are open over it: no pane, which would keep theirs from the picture
  bool settings_beside = false;  // they are open next to it: no button for them
  float unit = 1.0F;             // a point in pixels
  float width = 0.0F;            // the window, in points
  float height = 0.0F;
  Rect room;  // the part of it to lay out: what the menu leaves beside it in Classic
  ImDrawList* list = nullptr;
  ImVec2 origin;        // of the page, scrolled
  float bottom = 0.0F;  // the lowest thing placed: the page scrolls to it

  ImVec2 at(float x, float y) const { return {origin.x + x * unit, origin.y + y * unit}; }
  const std::vector<RecentRow>& videos() const { return view.recent; }
};

// --- Shapes ---

void fill(Page& p, const Rect& r, ImVec4 color, float round = 0.0F,
          ImDrawFlags corners = ImDrawFlags_RoundCornersAll);
void outline(Page& p, const Rect& r, ImVec4 color, float round, float thick = 1.0F);
// Black from one opacity to another, downwards.
void fade(Page& p, const Rect& r, float above, float below, float round = 0.0F,
          ImDrawFlags corners = ImDrawFlags_RoundCornersAll);
void draw_logo(Page& p, float x, float y, float side, float round = 0.0F);
void icon(Page& p, Icon which, float x, float y, float size, ImVec4 color);

// --- Texts ---

struct Type {
  float size = 14.0F;
  ImVec4 color = theme::colors().text;
  bool strong = false;
};
float wide(std::string_view text, const Type& type);
// From its left edge, centred on y; its width.
float write(Page& p, float x, float y, std::string_view text, const Type& type);
void write_centred(Page& p, float x, float y, std::string_view text, const Type& type);
// The title of a video cut to the room.
std::string cut(const std::string& title, float room, const Type& type);

// --- Buttons ---

struct Push {
  float height = 32.0F;
  float pad = 12.0F;
  float round = 4.0F;
  float gap = 8.0F;
  float icon = 16.0F;  // 0: the label alone
  float text = 14.0F;
  bool strong = false;
  ImVec4 rest;
  ImVec4 lit;  // under the pointer
  ImVec4 ink;
  ImVec4 edge;
};
float push_width(const Push& look, std::string_view label);
// A button with an icon and a label; true when pressed.
bool push(Page& p, const char* id, float x, float y, const Push& look, std::optional<Icon> sign,
          std::string_view label);
// The two of every page: the dialog, which one opening leaves greyed, and the settings.
float open_button(Page& p, float x, float y, const Push& look, std::string_view label);
float settings_button(Page& p, float x, float y, const Push& look, std::string_view label);

// --- Videos ---

struct Hit {
  bool over = false;    // the pointer is on it
  bool chosen = false;  // the arrows are
  bool lit() const { return over || chosen; }
};
// The place of a video: a click resumes it, a right click offers to forget it.
Hit video(Page& p, std::size_t index, const Rect& r);
// The × that forgets it, on top of it while the pointer is there. dark: over an image.
void cross(Page& p, std::size_t index, float x, float y, const Hit& hit, bool dark = true);
// Its image, cut to fill the place; a plain ground with a film icon until it is read.
void still(Page& p, std::size_t index, const Rect& r, float round = 0.0F,
           ImDrawFlags corners = ImDrawFlags_RoundCornersAll);
// The same, blurred, over a whole ground.
void blurred(Page& p, std::size_t index, const Rect& r, float round = 0.0F);
// How far it was watched; nothing when its duration is unknown.
void progress(Page& p, std::size_t index, const Rect& r, ImVec4 rest, ImVec4 watched, float round);

// --- The page of each theme ---

// Without a video to resume: the logo, what to do, the button to open one; in the middle of the room.
void welcome(Page& p, const Push& look, const Push& quiet);
void classic(Page& p);
void fluent(Page& p);
void material(Page& p);
void minimal(Page& p);
void adwaita(Page& p);
void salon(Page& p);
void glass(Page& p);
void breeze(Page& p);
// The one of the theme in use, over the whole window. settings: the menu open over it; Classic stands in the
// larger of the two places it leaves, if one is wide enough.
void draw_home_page(HomeView& view, HomeStills& stills, float scale, const std::optional<PanelSpan>& settings,
                    ImTextureData* logo);

}  // namespace kirari::app::play::home
