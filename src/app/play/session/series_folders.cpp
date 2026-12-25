// The series confirmed for a folder (series_folders.h): a text file rewritten in one go.
#include "app/play/session/series_folders.h"

#include <algorithm>
#include <expected>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/list_sync.h"
#include "app/play/session/tsv_store.h"
#include "core/text.h"
#include "core/text_file.h"

namespace kirari::app::play {
namespace {

struct Entry {
  FolderSeries series;
  std::string path;
  std::string later;  // the fields of a later version (tsv_store.h)
};

// tracking, AniList, MyAnimeList, episodes, title, path, then the name's title and season, then the offset,
// then the name's year; separated by tabs.
std::optional<Entry> parse_line(std::string_view line) {
  const std::vector<std::string_view> fields = tsv::fields(line);
  if (fields.size() < 6 || fields[5].empty() || (fields[0] != "0" && fields[0] != "1")) return std::nullopt;
  Entry e;
  int mal = -1;
  if (!tsv::number(fields[1], e.series.anilist_id) || !tsv::number(fields[2], mal) ||
      !tsv::number(fields[3], e.series.episodes))
    return std::nullopt;
  e.series.track = fields[0] == "1";
  if (mal > 0) e.series.mal_id = mal;
  e.series.title = std::string(fields[4]);
  e.path = std::string(fields[5]);
  if (fields.size() >= 8 && tsv::number(fields[7], e.series.name_season))
    e.series.name_title = std::string(fields[6]);
  int offset = -1;
  if (fields.size() >= 9 && tsv::number(fields[8], offset) && offset >= 0) e.series.offset = offset;
  if (fields.size() >= 10 && !tsv::number(fields[9], e.series.name_year)) e.series.name_year = 0;
  e.later = tsv::later_fields(line, 10);
  return e;
}

// The answer holds for every file of its folder: "Not this folder", or a line without the title of a name.
bool whole_folder(const FolderSeries& series) {
  return !series.track || series.name_title.empty();
}

// This answer takes the place of the kept one, for the same folder.
bool replaces(const FolderSeries& answer, const FolderSeries& kept) {
  if (whole_folder(answer) || whole_folder(kept)) return true;
  return answer.name_season == kept.name_season && answer.name_year == kept.name_year &&
         core::iequal(answer.name_title, kept.name_title);
}

std::expected<void, Refusal> write_entries(const std::filesystem::path& store,
                                           const std::vector<Entry>& entries) {
  std::string text;
  for (const Entry& e : entries)
    text += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}{}\n", e.series.track ? 1 : 0,
                        e.series.anilist_id, e.series.mal_id.value_or(-1), e.series.episodes,
                        tsv::one_line(e.series.title), e.path, tsv::one_line(e.series.name_title),
                        e.series.name_season, e.series.offset.value_or(-1), e.series.name_year, e.later);
  return core::write_text_atomically(store, text);
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace

std::optional<FolderSeries> folder_series(const std::filesystem::path& store,
                                          const std::filesystem::path& folder, const EpisodeName& name) {
  const auto key = tsv::path_field(folder);
  if (!key) return std::nullopt;
  const std::scoped_lock lock(writers());
  const auto entries = tsv::read_entries(store, tsv::ReadFor::Lookup, parse_line);
  if (!entries) return std::nullopt;
  std::optional<FolderSeries> found;
  for (const Entry& e : *entries) {
    if (!tsv::same_path(e.path, *key) || (e.series.track && !tracks_file(e.series, name))) continue;
    if (!e.series.track || e.series.name_year == name.year) return e.series;
    if (!found)
      found = e.series;  // the year is missing on one side: the version of this very year comes first
  }
  return found;
}

std::expected<void, Refusal> remember_folder_series(const std::filesystem::path& store,
                                                    const std::filesystem::path& folder,
                                                    const FolderSeries& series) {
  const auto key = tsv::path_field(folder);
  if (!key) return refuse(RefusalCode::FileUnreadable, "folder not found: series not kept");
  const auto turn = tsv::write_turn(store, writers());
  if (!turn) return std::unexpected(turn.error());
  // Unreadable: refused, otherwise the rewrite would lose all the other entries.
  auto loaded = tsv::read_entries(store, tsv::ReadFor::Rewrite, parse_line);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  std::erase_if(entries,
                [&](const Entry& e) { return tsv::same_path(e.path, *key) && replaces(series, e.series); });
  entries.push_back({.series = series, .path = *key});
  tsv::keep_last(entries, kFolderEntries);
  return write_entries(store, entries);
}

std::optional<int> folder_offset(const std::filesystem::path& store, std::string_view folder,
                                 const FolderSeries& series) {
  const std::scoped_lock lock(writers());
  const auto entries = tsv::read_entries(store, tsv::ReadFor::Lookup, parse_line);
  if (!entries) return std::nullopt;
  for (const Entry& e : *entries) {
    FolderSeries same = series;
    same.offset = e.series.offset;
    if (tsv::same_path(e.path, folder) && e.series == same) return e.series.offset;
  }
  return std::nullopt;
}

std::expected<void, Refusal> remember_folder_offset(const std::filesystem::path& store,
                                                    std::string_view folder, const FolderSeries& series,
                                                    int offset) {
  const auto turn = tsv::write_turn(store, writers());
  if (!turn) return std::unexpected(turn.error());
  auto entries = tsv::read_entries(store, tsv::ReadFor::Rewrite, parse_line);
  if (!entries) return std::unexpected(std::move(entries.error()));
  const auto kept = std::ranges::find_if(
      *entries, [&](const Entry& e) { return tsv::same_path(e.path, folder) && e.series == series; });
  if (kept == entries->end()) return {};
  kept->series.offset = offset;
  return write_entries(store, *entries);
}

}  // namespace kirari::app::play
