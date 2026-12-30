// Subtitles given by a web address: what the pasted text gives curl, the name the file takes, and the
// download into the cache. What the server sends says its format, not the address: a download page or an
// archive is refused with a sentence of its own.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

// The https address in a pasted text, its spaces and accents escaped as a browser sends them; nothing for
// anything else. Pure.
std::optional<std::string> subtitle_link(std::string_view text);

// The name of the file an address leads to, without its folder: decoded, and free of what a file name cannot
// hold. "subtitles" when the address says none. Pure.
std::string linked_file_name(std::string_view url);

// ".ass", ".vtt" or ".srt" by the start of a file, in UTF-8, UTF-16 or an older encoding; empty for anything
// else. Pure.
std::string_view script_format(std::string_view head);

// An episode's script weighs a few hundred KB, a few MB with its signs.
inline constexpr std::int64_t kLinkedSubtitleBytes = std::int64_t{32} << 20;

// Downloads the subtitles of url (subtitle_link) into a folder of their own under dir, and returns the file.
// Refused under kLinkUnreachableKey or kLinkNotSubtitlesKey (visible_error.h). Removes those of the past
// weeks.
using LinkFetch = std::function<std::expected<void, Refusal>(
    std::string_view url, const std::filesystem::path& file, const std::stop_token& stop)>;
std::expected<std::filesystem::path, Refusal> download_subtitles(std::string_view url,
                                                                 const std::filesystem::path& dir,
                                                                 const LinkFetch& fetch,
                                                                 const std::stop_token& stop);
// The same with the system's curl.
std::expected<std::filesystem::path, Refusal> download_subtitles(std::string_view url,
                                                                 const std::filesystem::path& dir,
                                                                 const std::stop_token& stop);

}  // namespace kirari::app::play
