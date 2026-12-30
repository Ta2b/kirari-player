// Drawing of the playback bar with Dear ImGui, in the current frame (ui.cpp opens and closes it). The state
// lives in Controls; what is requested (seek, pause, volume…) comes back in Input.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/input.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/controls.h"

struct ImTextureData;

namespace kirari::app::play {

struct SettingsChoices;  // ui/menu/settings_panel.h

// A thumbnail ready to draw: its texture, the part of it it occupies (u1, v1) and its size in pixels.
struct PreviewTile {
  ImTextureData* texture = nullptr;
  float u1 = 1.0F;
  float v1 = 1.0F;
  float width = 0.0F;
  float height = 0.0F;
};

inline constexpr float kPreviewWidth = 192.0F;  // a thumbnail over the bar, in points: like YouTube, readable
                                                // without hiding the image
inline constexpr float kNextImageWidth = 276.0F;  // the image of the next episode card, in points

// The thumbnails when hovering over the bar (seek_previews.h). tile requests the one for at_us and returns
// the closest one already ready; nothing as long as none is.
class BarPreviews {
 public:
  virtual ~BarPreviews() = default;
  virtual std::optional<PreviewTile> tile(std::int64_t at_us) = 0;
};

struct UiLook {
  float scale = 1.0F;            // screen scale (pixel density × desktop scale)
  std::string title;             // file name, at the top
  std::string previous_episode;  // the title of the previous episode in the folder, empty if there is none
  std::string next_episode;      // the next one's, even without chained playback
  bool next_starts = false;      // the end of the video starts it (chained playback)
  bool remaining_time = false;   // the bar's time as remaining time (PlaySettings::remaining_time)
  // "Skip opening" (skip_offer.h): on screen; alone, bar hidden (1 at the start of the theme, then fades
  // out); filled from 0 to 1 during the automatic skip delay, negative without it.
  bool skip_visible = false;
  float skip_offer = 0.0F;
  float skip_countdown = -1.0F;
  std::optional<std::int64_t> skips_in_us;  // the same countdown, for the next episode card
  TrackMenu tracks;                         // audio and subtitle track menus
  bool keep_visible = false;                // the settings menu is open: the bar stays
  std::optional<float> bar_right;           // a sheet of settings ends the bar there, in pixels
  bool console = false;             // it covers the top of the image: a title in a box leaves it the place
  bool covered = false;             // the menu covers the bar, or takes the middle of the image: no bar
  BarPreviews* previews = nullptr;  // thumbnails on hover; null: setting off or video without thumbnails
  std::optional<PreviewTile> next_image;  // the image of the next episode card (next_preview.h)
  // What the menu of the picture enhancements shows and changes (overlay/picture_menu.h); null: no button.
  const PlaySettings* settings = nullptr;
  const SettingsChoices* choices = nullptr;
  ImTextureData* logo = nullptr;  // Kirari's, beside the title in some themes; null: not decoded
};

// Height of the bar at the bottom of the screen, in pixels: subtitles go above it when it is visible.
float controls_height(ImVec2 window, float scale);
// Width of what the bar holds along the right edge, in pixels.
float controls_side(float scale);
// Height of the title at the top of the screen, in pixels: the measurement lines go below it.
float title_height(float scale);

// What the overlay shows before playback, during engine preparation: a thin bar in place of the progress bar,
// a short label and the percentage; the details (step, time, engine) only with the statistics.
struct PrepareView {
  i18n::Translated label;            // "Preparing the SPAN engine"
  std::optional<float> fraction;     // nothing: unknown duration (loading), bar without a percentage
  std::string steps;                 // "Ready: SPAN 0:42", the preparations finished before this one
  std::vector<std::string> details;  // displayed with the statistics (Tab)
  bool show_details = false;
  // Not null: the "Cancel and watch" button, which sets it to true.
  bool* watch_now = nullptr;
  // Not null: the "Settings" button, which sets it to true; the menu opens over the preparation
  // (loading_settings.h).
  bool* open_settings = nullptr;
};
void draw_preparation(const PrepareView& view, const UiLook& look, std::int64_t now_us);

// The short message or the notice alone, on a screen without the bar. slot: the footer of the open menu.
void draw_message(Controls& controls, float scale, std::int64_t now_us, const std::optional<ToastSlot>& slot);

// Draws the bar, the title and the short message if they are visible; returns true if something is. Sizes are
// in output pixels, multiplied by look.scale.
bool draw_controls(Controls& controls, const ControlsView& view, const UiLook& look, std::int64_t now_us,
                   std::vector<Input>& actions);

}  // namespace kirari::app::play
