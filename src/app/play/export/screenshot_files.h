// Where a screenshot goes: the screenshots folder (Pictures/Kirari by default), then the series (the title
// read from the file name, episode_name.h, otherwise the video's folder), and a name that says the episode
// and the instant: "Pictures/Kirari/Sousou no Frieren/[SubsPlease] Sousou no Frieren - 01 (1080p)
// 12-03.250.png".
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

namespace kirari::app::play {

// The longest file name part kept from a video's name: the full name, with the instant, "(999)" and the
// extension, stays under NAME_MAX (255 bytes).
inline constexpr std::size_t kNameStemBytes = 160;

// The longest path of a file the player names (screenshot, export), in the system's own characters: a
// Windows without long paths opens 259 at most. Elsewhere only the length of each name counts.
inline constexpr std::size_t kFilePathMax =
#ifdef _WIN32
    259;
#else
    std::numeric_limits<std::size_t>::max();
#endif

// The first max_bytes bytes of a UTF-8 text at most, cut between two characters.
std::string utf8_prefix(std::string_view text, std::size_t max_bytes);

// A name without the characters Windows refuses (< > : " / \ | ? * and control characters), and without a
// space or dot at the end, bounded to max_bytes; a name Windows reserves (CON, PRN, AUX, NUL, COM1 to
// COM9, LPT1 to LPT9, with or without an extension) gets a leading "_"; "Kirari" if nothing is left.
std::string file_name_safe(std::string_view name, std::size_t max_bytes = kNameStemBytes);

// "12-03.250", "1-02-03.250" beyond an hour: the instant, readable and sortable in a file name.
std::string screenshot_clock(std::int64_t position_us);

// The path of video's screenshot at position_us under folder. The disk is not asked. Beyond max_path, the
// series is shortened first, the video's name next: its end says the episode.
std::filesystem::path screenshot_path(const std::filesystem::path& folder, const std::filesystem::path& video,
                                      std::int64_t position_us, std::size_t max_path = kFilePathMax);

// wanted, or "… (2).png" when a file is already there; an empty path if "(999)" is taken too. It asks the
// disk, once per name tried: a folder on a sleeping disk answers in seconds. taken: replaced by the tests.
std::filesystem::path free_screenshot_path(
    const std::filesystem::path& wanted,
    const std::function<bool(const std::filesystem::path&)>& taken = [](const std::filesystem::path& path) {
      std::error_code error;
      return std::filesystem::exists(path, error);
    });

}  // namespace kirari::app::play
