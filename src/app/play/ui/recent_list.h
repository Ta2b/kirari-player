// The home screen's "Resume" list: the last videos left in progress (resume.h), read once when the home
// screen opens, without touching the disk to show them. A missing file (unplugged disk) stays in the list: it
// only reports itself on click, where playback would say so anyway. Modelled on mpv, VLC, MPC-HC, Kodi,
// Jellyfin, Plex and KOReader.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "app/play/session/resume.h"

namespace kirari::app::play {

// A line of the list, ready to draw.
struct RecentRow {
  std::filesystem::path file;
  std::string title;      // the name without group or format tags (recent_title)
  std::string remaining;  // "12 min left", or the position when the duration is unknown
  std::int64_t position_us = 0;
  float progress = -1.0F;  // 0 to 1; negative: unknown duration, no bar
};

// A video's name for the list: the file name without extension, without the tags in brackets or parentheses
// that precede or follow it ([Group], [1080p], (BD)), underscores and dots changed into spaces. An episode
// keeps its number and its season, in brackets too ("[Group] Show [05][1080p]": "Show - 05"), as
// episode_place reads them. The whole name when nothing would remain. Pure.
std::string recent_title(const std::filesystem::path& file);

// The list's lines from the resume memory, the most recent first. Pure (without the disk).
std::vector<RecentRow> recent_rows(const std::vector<RecentVideo>& videos);

}  // namespace kirari::app::play
