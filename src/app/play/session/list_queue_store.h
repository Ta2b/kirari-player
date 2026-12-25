// The episodes waiting for the lists (list_queue.h), kept from one launch to the next: lists-waiting.tsv,
// next to play.toml, one line per episode, gone once nothing waits. A line holds the lists that want it
// (AniList, MyAnimeList), the episode read in the file name (number, film, special, title, season, year), its
// folder as series.tsv writes it, then its series, as series_folders.h keeps it: AniList and MyAnimeList
// numbers, number of episodes, title, the title, season and year of its names, and the offset, or -1; last,
// the smallest and largest numbers of its files in the folder. The file itself is not kept: nothing here
// needs its disk.
#pragma once

#include <expected>
#include <filesystem>
#include <vector>

#include "app/play/session/list_queue.h"
#include "core/types.h"

namespace kirari::app::play {

// What waited at the last closing; empty if the file is missing or unreadable.
std::vector<QueuedSend> read_waiting(const std::filesystem::path& store);

// This player's queue went from `before` to `now`. The file is read again under the lock of its writers: what
// another open player keeps there stays.
std::expected<void, Refusal> keep_waiting(const std::filesystem::path& store,
                                          const std::vector<QueuedSend>& before,
                                          const std::vector<QueuedSend>& now);

}  // namespace kirari::app::play
