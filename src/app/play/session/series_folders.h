// The series confirmed for a folder (AniList and MyAnimeList tracking): seasons are often badly noted in file
// names, so the series found is confirmed once per folder, then kept. series.tsv, next to play.toml: one line
// per folder (tracked or not, AniList number, MyAnimeList number or -1, number of episodes or 0, title,
// absolute path of the folder, then the title and the season read in the file name and the offset of its
// numbering, or -1, which older lines lack).
// "Not this folder" is kept too: the question does not come back.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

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
  // The episodes before the series in the numbers of the file names (list_numbering.h); nothing: not known.
  std::optional<int> offset;
  bool operator==(const FolderSeries&) const = default;
};

// What was answered for this folder, or nothing if it was never asked.
std::optional<FolderSeries> folder_series(const std::filesystem::path& store,
                                          const std::filesystem::path& folder);

// Keeps the answer for this folder (it replaces the previous one).
std::expected<void, Refusal> remember_folder_series(const std::filesystem::path& store,
                                                    const std::filesystem::path& folder,
                                                    const FolderSeries& series);

}  // namespace kirari::app::play
