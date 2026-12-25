// The session's small files, one entry per line and fields separated by tabs: resume (resume.tsv), the found
// themes, the folders' series, the list accounts, the episodes waiting for the lists. Their reading, their
// fields and the bound on their entries are written once: a fix to one holds for all (a purge fix had only
// reached one path). Each keeps its format and its writing. Compatibility, as for play.toml: a later version
// only appends fields at the end of a line, and an earlier one reads the line with the fields it knows, so
// going back does not drop it (an account disconnected, a resume point lost). Rewriting the file, it gives
// the lines it does not change these fields back (later_fields): coming back to the later version finds them
// again.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/charconv.h"
#include "core/types.h"
#include "onnx/key_lock.h"

namespace kirari::app::play::tsv {

// The lines of a text, without their end ("\n" or "\r\n", a file that went through a Windows editor).
std::vector<std::string_view> lines(std::string_view text);

// The fields of a line; a line without a tab has one.
std::vector<std::string_view> fields(std::string_view line);

// What a line holds after its first `known` fields, with the tab before it: the fields of a later version, to
// write back as they are. Empty when there are none.
std::string later_fields(std::string_view line, std::size_t known);

// Do two kept paths designate the same file? Under Windows and macOS, regardless of case. Under Windows, the
// case of all of Unicode, like NTFS ("Épisode" and "épisode").
bool same_path(std::string_view a, std::string_view b);

// A free text (title, user name) kept on one field: tabs and line ends become spaces.
std::string one_line(std::string_view text);

// An integer that fills the whole field.
template <class T>
bool number(std::string_view text, T& value) {
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// The absolute path of a file or a folder as a field keeps it: without . or .., in UTF-8 (never
// path::string(), a Japanese name under Windows). Nothing if it does not resolve or if it contains a tab or a
// line end, which a line cannot carry.
std::optional<std::string> path_field(const std::filesystem::path& path);

// Why we read: to look for an entry, or to read again before rewriting the whole file.
enum class ReadFor : bool { Lookup, Rewrite };

// The file's text; empty if it does not exist. Present but unreadable: refused. A few attempts first (more
// before a rewrite): a file held for a moment by another program under Windows must not pass for empty,
// otherwise the rewrite loses all the other entries, and a lookup that misses the resume point lets the next
// write forget it.
std::expected<std::string, Refusal> read_text(const std::filesystem::path& store, ReadFor why);

// The readable entries of the file, from the oldest to the most recent; parse returns a std::optional of an
// entry, and a line it refuses is ignored.
template <class Parse>
auto read_entries(const std::filesystem::path& store, ReadFor why, Parse parse)
    -> std::expected<std::vector<typename decltype(parse(std::string_view()))::value_type>, Refusal> {
  using Entry = typename decltype(parse(std::string_view()))::value_type;
  auto text = read_text(store, why);
  if (!text) return std::unexpected(std::move(text.error()));
  std::vector<Entry> entries;
  for (const std::string_view line : lines(*text))
    if (auto entry = parse(line)) entries.push_back(std::move(*entry));
  return entries;
}

// The turn to read a store again then rewrite it. Two open players rewrite the same file: under the lock of
// its neighbour <store>.lock, each one reads what the other has just written and keeps it. The players of one
// process go one after the other on writers, without delay: the file lock, taken by attempts every 20 ms,
// would let one that rewrites constantly starve the other up to the maximum delay (seen under Windows, where
// each write waits for the disk). A lock that does not open (read-only folder) does not prevent writing: the
// write stays atomic. Refused when another player holds it beyond two seconds: writing without it would lose
// what the other writes.
struct WriteTurn {
  std::unique_lock<std::mutex> in_process;
  std::optional<onnx::KeyLock> between_players;
};
std::expected<WriteTurn, Refusal> write_turn(const std::filesystem::path& store, std::mutex& writers);

// Only keeps the cap most recent entries (the last ones).
template <class Entry>
void keep_last(std::vector<Entry>& entries, std::size_t cap) {
  if (entries.size() > cap) entries.erase(entries.begin(), entries.end() - static_cast<std::ptrdiff_t>(cap));
}

}  // namespace kirari::app::play::tsv
