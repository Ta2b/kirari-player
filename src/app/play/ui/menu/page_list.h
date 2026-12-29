// The tabs of the settings menu and their categories, for the panel (settings_panel.cpp) and for the
// navigation of the themes that do not follow Classic's (settings_layout.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

// The tabs, in screen order; the categories follow from the change of `category` (in the manner of Dolphin):
// General, Video, Audio, Subtitles, Languages, Export.
inline constexpr std::array<SettingsPage, 11> kPages{{
    {Page::Application, "General", "Application"},  // language, next episode, updates, default player
    {Page::Statistics, "General", "On screen"},     // FPS, statistics
    {Page::Online, "General", "Online"},            // anime lists, online themes, Discord
    {Page::VideoGeneral, "Video", "General"},       // preset, HDR output, engine and card
    {Page::Upscaling, "Video", "Upscaling"},
    {Page::Interpolation, "Video", "Interpolation"},
    {Page::Image, "Video", "Image"},  // brightness, grade and colours; LUTs in Advanced
    {Page::Audio, "Audio", "Audio"},
    {Page::Subtitles, "Subtitles", "Subtitles"},  // size, position, delay, style
    {Page::Languages, "Languages", "Languages"},  // preferred languages and tracks
    {Page::Export, "Export", "Export"},
}};
static_assert(kPages[3].id == Page::VideoGeneral);  // the tab opened first (settings_panel.h: page_)

inline constexpr int kPageCount = static_cast<int>(kPages.size());

// A tab's category, counted from 0 in the column's order.
constexpr int category_of(int page) {
  int category = 0;
  for (int i = 1; i <= page; ++i) {
    if (std::string_view(kPages[static_cast<std::size_t>(i)].category) !=
        kPages[static_cast<std::size_t>(i - 1)].category)
      ++category;
  }
  return category;
}

// The first tab of a category.
constexpr int first_page(int category) {
  for (int i = 0; i < kPageCount; ++i) {
    if (category_of(i) == category) return i;
  }
  return 0;
}

constexpr int category_count() {
  return category_of(kPageCount - 1) + 1;
}

// The number of tabs of a category.
constexpr int page_count(int category) {
  int count = 0;
  for (int i = 0; i < kPageCount; ++i) {
    if (category_of(i) == category) ++count;
  }
  return count;
}

}  // namespace kirari::app::play
