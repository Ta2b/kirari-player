// Memory of the found themes (theme_cache.h): a text file rewritten in one go (write_text_atomically).
#include "app/play/session/theme_cache.h"

#include <algorithm>
#include <array>
#include <expected>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/play/session/tsv_store.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

struct Entry {
  std::uintmax_t size = 0;
  EpisodeThemes themes;
  bool finished = true;  // false: a search still in progress, its gaps noted -2 (kPending)
  std::string path;
  std::string later;  // the fields of a later version (tsv_store.h)
};

// A theme not searched yet (interrupted search), to tell apart from -1, searched without finding anything. An
// earlier version reads -2 as -1.
constexpr std::int64_t kPending = -2;

std::optional<Entry> identify(const std::filesystem::path& file) {
  std::optional<std::string> path = tsv::path_field(file);
  if (!path) return std::nullopt;
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(core::path_from_utf8(*path), error);
  if (error) return std::nullopt;
  return Entry{.size = size, .path = std::move(*path)};
}

// An earlier version could write a start up to a second before the video: the theme starts with it. The
// absent themes (-1, kPending) have their end below 0 too.
std::optional<ThemeRange> range_of(std::int64_t start, std::int64_t end) {
  start = std::max<std::int64_t>(start, 0);
  if (end <= start) return std::nullopt;
  return ThemeRange{.start_us = start, .end_us = end};
}

// One line: size, start and end of the opening, of the ending, path; separated by tabs.
std::optional<Entry> parse_line(std::string_view line) {
  const std::vector<std::string_view> fields = tsv::fields(line);
  if (fields.size() < 6 || fields[5].empty()) return std::nullopt;  // later fields appended (tsv_store.h)
  Entry e;
  std::array<std::int64_t, 4> at{};
  if (!tsv::number(fields[0], e.size)) return std::nullopt;
  for (std::size_t i = 0; i < at.size(); ++i)
    if (!tsv::number(fields[i + 1], at[i])) return std::nullopt;
  e.themes = EpisodeThemes{.opening = range_of(at[0], at[1]), .ending = range_of(at[2], at[3])};
  e.finished = at[0] != kPending && at[2] != kPending;
  e.path = std::string(fields[5]);
  e.later = tsv::later_fields(line, 6);
  return e;
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace

std::optional<CachedThemes> cached_search(const std::filesystem::path& store,
                                          const std::filesystem::path& file) {
  const auto wanted = identify(file);
  if (!wanted) return std::nullopt;
  const std::scoped_lock lock(writers());
  const auto entries = tsv::read_entries(store, tsv::ReadFor::Lookup, parse_line);
  if (!entries) return std::nullopt;
  for (const Entry& e : *entries)
    if (tsv::same_path(e.path, wanted->path) && e.size == wanted->size)
      return CachedThemes{.themes = e.themes, .finished = e.finished};
  return std::nullopt;
}

std::optional<EpisodeThemes> cached_themes(const std::filesystem::path& store,
                                           const std::filesystem::path& file) {
  const auto found = cached_search(store, file);
  return found ? std::optional<EpisodeThemes>(found->themes) : std::nullopt;
}

std::expected<void, Refusal> remember_themes(const std::filesystem::path& store,
                                             const std::filesystem::path& file, const EpisodeThemes& themes,
                                             bool finished) {
  auto entry = identify(file);
  if (!entry) return refuse(RefusalCode::FileUnreadable, "video not found: themes not kept");
  entry->themes = themes;
  entry->finished = finished;
  const std::scoped_lock lock(writers());
  // Unreadable: refused, otherwise the rewrite would lose all the other entries.
  auto loaded = tsv::read_entries(store, tsv::ReadFor::Rewrite, parse_line);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  std::erase_if(entries, [&](const Entry& e) { return tsv::same_path(e.path, entry->path); });
  entries.push_back(std::move(*entry));
  tsv::keep_last(entries, kThemeEntries);
  std::string text;
  for (const Entry& e : entries) {
    const std::int64_t none = e.finished ? -1 : kPending;
    const auto field = [none](const std::optional<ThemeRange>& range, bool end) {
      return range ? (end ? range->end_us : range->start_us) : none;
    };
    text += std::format("{}\t{}\t{}\t{}\t{}\t{}{}\n", e.size, field(e.themes.opening, false),
                        field(e.themes.opening, true), field(e.themes.ending, false),
                        field(e.themes.ending, true), e.path, e.later);
  }
  return core::write_text_atomically(store, text);
}

std::expected<void, Refusal> remember_neighbour_themes(const std::filesystem::path& store,
                                                       const std::filesystem::path& neighbour,
                                                       const EpisodeThemes& themes) {
  if (!themes.opening || !themes.ending) return {};
  return remember_themes(store, neighbour, themes);
}

}  // namespace kirari::app::play
