// The menus the playback bar opens: the audio and subtitle tracks, the chapters. They open above their button
// and take the theme's lists.
#pragma once

#include "app/play/ui/overlay/overlay.h"

namespace kirari::app::play::overlay {

inline constexpr const char* kAudioMenu = "##audio_menu";
inline constexpr const char* kSubtitleMenu = "##subtitles_menu";
inline constexpr const char* kChapterMenu = "##chapter_menu";

// Draws the menu when its popup is open (ImGui::OpenPopup), its right edge on `right`, its bottom on
// `bottom`.
void audio_menu(Overlay& o, float right, float bottom);
void subtitle_menu(Overlay& o, float right, float bottom);
// The chapters with the time each one starts at; the chosen one is played from there. Its left edge on
// `left`.
void chapter_menu(Overlay& o, float left, float bottom);

}  // namespace kirari::app::play::overlay
