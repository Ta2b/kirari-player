// Where a screenshot goes: the screenshots folder (Pictures/Kirari by default), then the series (the title
// read from the file name, episode_name.h, otherwise the video's folder), and a name that says the episode
// and the instant: "Pictures/Kirari/Sousou no Frieren/[SubsPlease] Sousou no Frieren - 01 (1080p)
// 12-03.250.png".
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace kirari::app::play {

// A name without the characters Windows refuses (< > : " / \ | ? * and control characters), and without a
// space or dot at the end; "Kirari" if nothing is left.
std::string file_name_safe(std::string_view name);

// "12-03.250", "1-02-03.250" beyond an hour: the instant, readable and sortable in a file name.
std::string screenshot_clock(std::int64_t position_us);

// The path of video's screenshot at position_us under folder; a file already there gives "… (2).png".
std::filesystem::path screenshot_path(const std::filesystem::path& folder, const std::filesystem::path& video,
                                      std::int64_t position_us);

}  // namespace kirari::app::play
