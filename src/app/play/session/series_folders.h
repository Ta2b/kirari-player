// The series confirmed for a folder (AniList and MyAnimeList tracking): seasons are often badly noted in file
// names, so the series found is confirmed once, then kept. series.tsv, next to play.toml: one line per series
// of a folder (tracked or not, AniList number, MyAnimeList number or -1, number of episodes or 0, title,
// absolute path of the folder, then the title and the season read in the file name, the offset of its
// numbering, or -1, and the year of the name, or 0, which older lines lack). A folder that mixes series
// (Downloads) has several; a line without the title read in the names holds for the whole folder, and so does
// "Not this folder", kept too: the question does not come back. An earlier version reads the first line of a
// folder alone.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/session/episode_name.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::size_t kFolderEntries = 2000;

struct FolderSeries {
  bool track = true;  // false: "do not track this folder"
  int anilist_id = 0;
  std::optional<int> mal_id;
  int episodes = 0;
  std::string title;
  // The title and the season read in the file name when the series was confirmed (tracks_file, list_sync.h);
  // empty for a line kept before them.
  std::string name_title;
  int name_season = 0;
  int name_year = 0;  // the year it writes after the title; 0: none, or a line kept before it
  // The episodes before the series in the numbers of the file names (list_numbering.h); nothing: not known.
  std::optional<int> offset;
  bool operator==(const FolderSeries&) const = default;
};

// What was answered for the files of this name in this folder, or nothing if it was never asked.
std::optional<FolderSeries> folder_series(const std::filesystem::path& store,
                                          const std::filesystem::path& folder, const EpisodeName& name);

// Keeps the answer for this folder: it replaces the one for the same title, season and year, or all of them
// when it holds for the whole folder.
std::expected<void, Refusal> remember_folder_series(const std::filesystem::path& store,
                                                    const std::filesystem::path& folder,
                                                    const FolderSeries& series);

// The offset kept for this answer in its folder, named as the store writes it: its disk may be gone.
std::optional<int> folder_offset(const std::filesystem::path& store, std::string_view folder,
                                 const FolderSeries& series);
// Keeps the offset deduced for it; another answer kept meanwhile is left alone.
std::expected<void, Refusal> remember_folder_offset(const std::filesystem::path& store,
                                                    std::string_view folder, const FolderSeries& series,
                                                    int offset);

}  // namespace kirari::app::play
