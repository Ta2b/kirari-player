// The playback memory (resume.tsv); the contract is in resume.h. This file adds path comparison according to
// the system and the lock between players.
#include "app/play/session/resume.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "app/play/session/tsv_store.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "onnx/key_lock.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace kirari::app::play {
namespace {

struct Entry {
  std::int64_t position_us = 0;
  std::uintmax_t size = 0;
  std::int64_t duration_us = 0;  // 0: unknown (line from before the "Resume" list)
  std::string path;
};

// The file as it is kept: absolute path without . or .., and its size.
std::optional<Entry> identify(const std::filesystem::path& file) {
  std::optional<std::string> path = tsv::path_field(file);
  if (!path) return std::nullopt;
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(core::path_from_utf8(*path), error);
  if (error) return std::nullopt;
  return Entry{.size = size, .path = std::move(*path)};
}

// Do two kept paths designate the same file? Under Windows and macOS, regardless of case. Under Windows, the
// case of all of Unicode, like NTFS ("Épisode" and "épisode").
bool same_path(std::string_view a, std::string_view b) {
#if defined(_WIN32)
  if (core::iequal(a, b)) return true;
  const std::wstring wa = core::path_from_utf8(a).wstring();
  const std::wstring wb = core::path_from_utf8(b).wstring();
  return CompareStringOrdinal(wa.data(), static_cast<int>(wa.size()), wb.data(), static_cast<int>(wb.size()),
                              TRUE) == CSTR_EQUAL;
#elif defined(__APPLE__)
  return core::iequal(a, b);
#else
  return a == b;
#endif
}

// The file's name in a kept path (after the last separator).
std::string_view file_name(std::string_view path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

// One line: position, size, duration and path, separated by tabs. The path never contains any (identify):
// three tabs mean a line with its duration, two a line from before it.
std::optional<Entry> parse_line(std::string_view line) {
  const std::vector<std::string_view> fields = tsv::fields(line);
  if (fields.size() < 3 || fields.size() > 4 || fields.back().empty()) return std::nullopt;
  Entry e;
  if (!tsv::number(fields[0], e.position_us) || !tsv::number(fields[1], e.size)) return std::nullopt;
  if (fields.size() == 4 && (!tsv::number(fields[2], e.duration_us) || e.duration_us < 0))
    return std::nullopt;
  e.path = std::string(fields.back());
  return e;
}

// The readable lines, from the oldest to the most recent; an unreadable file has none.
std::vector<Entry> load(const std::filesystem::path& store) {
  return tsv::read_entries(store, tsv::ReadFor::Lookup, parse_line).value_or(std::vector<Entry>{});
}

// The players of one process go one after the other without delay: the file lock, taken by attempts every 20
// ms, would let a player that rewrites constantly starve the other up to the maximum delay (seen under
// Windows, where each write waits for the disk).
std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

std::expected<void, Refusal> save(const std::filesystem::path& store, const std::vector<Entry>& entries) {
  // Written alongside, on the disk, then renamed: an interruption never leaves a half-written or empty file.
  std::string text;
  for (const Entry& e : entries)
    text += std::format("{}\t{}\t{}\t{}\n", e.position_us, e.size, e.duration_us, e.path);
  return core::write_text_atomically(store, text);
}

// Reads, changes then rewrites the memory under a lock. Two open players read then rewrite the same file;
// under the lock, each one reads what the other has just written and keeps it. A lock that does not open
// (read-only folder) does not prevent writing: the write stays atomic. A lock held by another player beyond
// the delay makes it refuse: writing without it would lose the position the other writes. change returns true
// if it changed something to write.
template <class Change>
std::expected<void, Refusal> update(const std::filesystem::path& store, Change change) {
  const std::scoped_lock in_process(writers());
  std::filesystem::path lock_file = store;
  lock_file += ".lock";
  const auto lock = onnx::KeyLock::acquire(lock_file, {}, onnx::LockWait::Block, std::chrono::seconds(2));
  if (!lock && lock.error().code == RefusalCode::CacheBusy) return std::unexpected(lock.error());
  auto loaded = tsv::read_entries(store, tsv::ReadFor::Rewrite, parse_line);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  if (!change(entries)) return {};
  return save(store, entries);
}

}  // namespace

bool same_video_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code error;
  const std::filesystem::path first = std::filesystem::weakly_canonical(a, error);
  if (error) return false;
  const std::filesystem::path second = std::filesystem::weakly_canonical(b, error);
  if (error) return false;
  return same_path(core::to_utf8(first), core::to_utf8(second));
}

std::optional<std::int64_t> resume_position(const std::filesystem::path& store,
                                            const std::filesystem::path& file) {
  const std::optional<Entry> wanted = identify(file);
  if (!wanted) return std::nullopt;
  const std::vector<Entry> entries = load(store);
  auto found = std::ranges::find_if(entries, [&](const Entry& e) { return same_path(e.path, wanted->path); });
  // Moved or renamed folder: the same name and the same size (the most recent).
  if (found == entries.end()) {
    const auto moved = std::ranges::find_if(entries.rbegin(), entries.rend(), [&](const Entry& e) {
      return e.size == wanted->size && same_path(file_name(e.path), file_name(wanted->path));
    });
    if (moved != entries.rend()) found = std::prev(moved.base());
  }
  if (found == entries.end() || found->size != wanted->size || found->position_us < kResumeMinUs)
    return std::nullopt;
  return found->position_us;
}

std::expected<void, Refusal> remember_position(const std::filesystem::path& store,
                                               const std::filesystem::path& file, std::int64_t position_us,
                                               std::int64_t duration_us) {
  std::optional<Entry> entry = identify(file);
  if (!entry) return {};  // file gone, or a path a line cannot carry
  return update(store, [&](std::vector<Entry>& entries) {
    const std::size_t before = entries.size();
    std::erase_if(entries, [&](const Entry& e) {
      return same_path(e.path, entry->path) ||
             (e.size == entry->size && same_path(file_name(e.path), file_name(entry->path)));  // moved
    });
    const std::int64_t tail = std::clamp(duration_us / 10, kResumeTailMinUs, kResumeTailUs);
    const bool near_end = duration_us > 0 && position_us >= duration_us - tail;
    if (near_end || position_us < kResumeMinUs)
      return entries.size() != before;  // nothing to forget: nothing
    entry->position_us = position_us;
    entry->duration_us = std::max<std::int64_t>(duration_us, 0);
    entries.push_back(std::move(*entry));
    tsv::keep_last(entries, kResumeEntries);
    return true;
  });
}

std::vector<RecentVideo> recent_videos(const std::filesystem::path& store, std::size_t count) {
  const std::vector<Entry> entries = load(store);
  std::vector<RecentVideo> recent;
  for (auto e = entries.rbegin(); e != entries.rend() && recent.size() < count; ++e) {
    if (e->position_us < kResumeMinUs) continue;
    recent.push_back({.file = core::path_from_utf8(e->path),
                      .position_us = e->position_us,
                      .duration_us = e->duration_us});
  }
  return recent;
}

std::expected<void, Refusal> forget_video(const std::filesystem::path& store,
                                          const std::filesystem::path& file) {
  const std::string wanted = core::to_utf8(file);
  return update(store, [&](std::vector<Entry>& entries) {
    return std::erase_if(entries, [&](const Entry& e) { return same_path(e.path, wanted); }) > 0;
  });
}

std::expected<void, Refusal> forget_all_videos(const std::filesystem::path& store) {
  return update(store, [](std::vector<Entry>& entries) {
    const bool had = !entries.empty();
    entries.clear();
    return had;
  });
}

}  // namespace kirari::app::play
