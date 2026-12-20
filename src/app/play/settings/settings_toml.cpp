// The play.toml settings file: reading (parse_settings, load_settings) and writing (save_settings); the
// formatting (format_settings) is in settings_schema.cpp. The values read go through validate()
// (settings.cpp).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_refuse.h"
#include "app/play/settings/settings_schema_toml.h"
#include "app/play/settings/settings_toml_lenient.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/interp_retired.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

namespace kirari::app::play {

// --- Reading play.toml ---

std::expected<PlaySettings, Refusal> parse_settings(std::string_view toml_text) {
  toml::parse_result parsed = toml::parse(toml_text);
  if (!parsed) {
    return refuse(RefusalCode::ProfileUnreadable,
                  std::format("play.toml line {}: {}", parsed.error().source().begin.line,
                              parsed.error().description()));
  }
  return settings_from_table(parsed.table());
}

// --- Lenient reading ---

std::expected<PlaySettings, Refusal> parse_settings_lenient(std::string_view toml_text,
                                                            std::vector<std::string>* dropped) {
  toml::parse_result parsed = toml::parse(toml_text);
  if (!parsed) {
    return refuse(RefusalCode::ProfileUnreadable,
                  std::format("play.toml line {}: {}", parsed.error().source().begin.line,
                              parsed.error().description()));
  }
  toml::table root = std::move(parsed).table();
  return read_settings_lenient(root, dropped);
}

std::expected<PlaySettings, Refusal> read_settings_lenient(toml::table& root,
                                                           std::vector<std::string>* dropped) {
  // A faulty value is set aside alone (the default replaces it): the rest of the file stays in force.
  constexpr int kMaxDropped = 64;
  for (int attempt = 0; attempt <= kMaxDropped; ++attempt) {
    auto settings = settings_from_table(root);
    if (settings) return settings;
    const Refusal& refusal = settings.error();
    const std::size_t dot = refusal.key.find('.');
    toml::table* table = nullptr;
    std::string key_name;
    if (dot != std::string::npos && dot > 0 && dot + 1 < refusal.key.size()) {
      toml::node* node = root.get(refusal.key.substr(0, dot));
      table = node != nullptr ? node->as_table() : nullptr;
      key_name = refusal.key.substr(dot + 1);
    }
    if (table != nullptr && table->erase(key_name)) {
      if (dropped != nullptr) dropped->push_back(refusal.detail);
      continue;
    }
    // The refusal does not name a key of the file (a rule between two values, a list): the first key whose
    // removal lifts it is set aside, then, failing that, the first section. A new version of the player never
    // resets the whole file to the defaults for a value it no longer accepts.
    if (!drop_offending(root, refusal, dropped, settings_from_table)) return settings;
  }
  return settings_from_table(root);
}

// --- Files read and written by this process ---

namespace {

// The version written in the file; 0 without a version (before 2). An invalid TOML counts as the current
// version: its copy is kept at rewrite (keep_invalid_copy).
std::int64_t file_version(std::string_view text) {
  const toml::parse_result parsed = toml::parse(text);
  if (!parsed) return kSettingsVersion;
  return parsed.table()["version"].value_or(std::int64_t{0});
}

// What this process last read or wrote for each file, formatted: the merge base at rewrite, when another
// launch rewrote the file in the meantime.
struct SeenSettings {
  std::mutex mutex;
  std::map<std::filesystem::path, toml::table> tables;
  std::set<std::filesystem::path> unreadable;  // read without success: never rewritten
};

SeenSettings& seen() {
  static SeenSettings instance;
  return instance;
}

void remember(const std::filesystem::path& path, toml::table table) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  s.tables.insert_or_assign(path, std::move(table));
}

std::optional<toml::table> remembered(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto found = s.tables.find(path);
  if (found == s.tables.end()) return std::nullopt;
  return found->second;
}

void set_unreadable(const std::filesystem::path& path, bool unreadable) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  if (unreadable)
    s.unreadable.insert(path);
  else
    s.unreadable.erase(path);
}

bool is_unreadable(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  return s.unreadable.contains(path);
}

// The file's text, missing (nullopt) or refused. A transient lock (antivirus, indexer under Windows: the file
// is open without read sharing) is retried a few times; a file that stays unreadable is refused, never read
// as "missing".
std::expected<std::optional<std::string>, Refusal> read_file(const std::filesystem::path& path) {
  // A normal play.toml fits in a few KB: beyond a MB, it is not ours, and the lenient reading (one copy of
  // the table per key) would cost minutes. Refused, named, never overwritten.
  constexpr std::uintmax_t kMaxBytes = std::uintmax_t{1} << 20;
  std::error_code size_error;
  if (const auto size = std::filesystem::file_size(path, size_error); !size_error && size > kMaxBytes)
    return refuse(RefusalCode::FileUnreadable, std::format("{}: {} bytes, beyond {} (not a settings file)",
                                                           core::to_utf8(path), size, kMaxBytes));
  constexpr int kAttempts = 4;
  constexpr auto kPause = std::chrono::milliseconds(120);
  auto text = core::read_text_file_if_present(path);
  for (int attempt = 1; !text && attempt < kAttempts; ++attempt) {
    std::this_thread::sleep_for(kPause);
    text = core::read_text_file_if_present(path);
  }
  return text;
}

// A play.toml with invalid TOML is about to be replaced: a copy keeps it first
// ("play.toml.invalide-YYYYMMDD-HHMMSS"), so that a hand edit made during the session is not lost. Refused
// without a copy.
std::expected<void, Refusal> keep_invalid_copy(const std::filesystem::path& path) {
  // At most kKept copies, the most recent ones; an identical copy already kept is enough: a disk that refuses
  // writing does not fill the folder with a copy every ten seconds.
  constexpr std::size_t kKept = 5;
  const std::string prefix = core::to_utf8(path.filename()) + ".invalide-";
  std::vector<std::filesystem::path> copies;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(path.parent_path(), error)) {
    if (core::to_utf8(entry.path().filename()).starts_with(prefix)) copies.push_back(entry.path());
  }
  std::ranges::sort(copies);  // the timestamp sorts the names
  const auto current = core::read_text_file_if_present(path);
  for (const std::filesystem::path& copy : copies) {
    const auto kept = core::read_text_file_if_present(copy);
    if (current && kept && *current == *kept) return {};
  }
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  std::filesystem::path aside = path;
  aside += std::format(".invalide-{:%Y%m%d-%H%M%S}", now);
  std::filesystem::copy_file(path, aside, std::filesystem::copy_options::overwrite_existing, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: cannot copy the old file ({})", core::to_utf8(path), error.message()));
  log_channel("app")->warn("{} invalid: copy kept in {}", core::to_utf8(path.filename()),
                           core::to_utf8(aside.filename()));
  prune_invalid_copies(path, kKept);  // the common cap, here that of this file
  return {};
}

}  // namespace

// --- Loading ---

std::expected<PlaySettings, Refusal> load_settings(const std::filesystem::path& path,
                                                   std::vector<std::string>* ignored) {
  auto read_text = read_file(path);
  if (!read_text) {
    // Default settings for the session, but the file is not theirs: save_settings does not overwrite it.
    set_unreadable(path, true);
    return std::unexpected(read_text.error());
  }
  // Read, or missing: the transient lock has gone, writes resume.
  set_unreadable(path, false);
  if (!*read_text) return PlaySettings{};  // absent
  const std::string& text = **read_text;
  // A file from before version 2 (the sections and keys of that time) is not read: the defaults replace it.
  // It is set aside as play.toml.v<N> rather than deleted, so that its settings can still be read there.
  if (const auto version = file_version(text); version < kSettingsVersion) {
    std::filesystem::path kept = path;
    kept += std::format(".v{}", version);
    std::error_code moved;
    std::filesystem::rename(path, kept, moved);
    // The rename refused (file held, permissions): a copy of the text already read, otherwise the first save
    // would overwrite it; nothing is erased.
    if (moved) {
      if (const auto copied = core::write_text_atomically(kept, text); !copied) {
        log_channel("app")->warn("{}: old version {}, neither renamed nor copied ({}); default settings",
                                 core::to_utf8(path.filename()), version, copied.error().detail);
        return PlaySettings{};
      }
    }
    log_channel("app")->info("{}: old version {}, set aside as {}; default settings",
                             core::to_utf8(path.filename()), version, core::to_utf8(kept.filename()));
    return PlaySettings{};
  }
  std::vector<std::string> dropped;
  auto settings = parse_settings_lenient(text, &dropped);
  if (const toml::parse_result parsed = toml::parse(text); parsed) {
    // The version read: a more recent one keeps its keys at rewrite, and is reported in the log.
    if (const auto version = parsed.table()["version"].value<std::int64_t>();
        version && *version > kSettingsVersion)
      log_channel("app")->warn("{}: version {} newer than {}, unknown keys kept",
                               core::to_utf8(path.filename()), *version, kSettingsVersion);
  }
  for (const std::string& why : dropped)
    log_channel("app")->warn("{}: value set aside, default kept ({})", core::to_utf8(path.filename()), why);
  if (ignored != nullptr) *ignored = std::move(dropped);
  if (!settings)
    return std::unexpected(
        Refusal{.code = settings.error().code,
                .detail = std::format("{}: {}", core::to_utf8(path), settings.error().detail),
                .key = settings.error().key});
  if (toml::parse_result seen_now = toml::parse(format_settings(*settings)); seen_now)
    remember(path, std::move(seen_now).table());
  return settings;
}

std::expected<core::Settings, Refusal> load_engine_settings(const std::filesystem::path& path,
                                                            std::vector<std::string>* skipped) {
  if (auto text = read_file(path); !text) return std::unexpected(text.error());
  return core::load_settings(path, skipped);
}

std::expected<PlaySettings, Refusal> peek_settings(const std::filesystem::path& path) {
  auto text = core::read_text_file_if_present(path);
  if (!text) return std::unexpected(text.error());
  if (!*text || file_version(**text) < kSettingsVersion) return PlaySettings{};
  return parse_settings_lenient(**text);
}

bool names_key(const std::filesystem::path& path, std::string_view section, std::string_view key) {
  const auto text = core::read_text_file_if_present(path);
  if (!text || !*text) return false;
  const toml::parse_result parsed = toml::parse(**text);
  if (!parsed) return false;
  const toml::table* table = parsed.table()[section].as_table();
  return table != nullptr && table->contains(key);
}

// --- Writing ---

namespace {

// The order of play.toml writes: the "writing" thread and the main thread write the same file. A write only
// takes place under this lock, and never over a more recent snapshot.
struct SaveOrder {
  std::mutex mutex;
  std::atomic<std::uint64_t> next{1};
  std::map<std::filesystem::path, std::uint64_t> written;
};

SaveOrder& save_order() {
  static SaveOrder order;
  return order;
}

std::expected<void, Refusal> save_settings_locked(const std::filesystem::path& path,
                                                  const PlaySettings& settings);

}  // namespace

std::uint64_t settings_ticket() {
  return save_order().next.fetch_add(1, std::memory_order_relaxed);
}

std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings) {
  return save_settings(path, settings, settings_ticket());
}

std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings,
                                           std::uint64_t ticket) {
  SaveOrder& order = save_order();
  const std::scoped_lock lock(order.mutex);
  if (const auto at = order.written.find(path); at != order.written.end() && at->second > ticket) {
    log_channel("app")->debug("{}: write older than the last one, skipped", core::to_utf8(path.filename()));
    return {};
  }
  auto written = save_settings_locked(path, settings);
  if (written) order.written[path] = ticket;
  return written;
}

namespace {

std::expected<void, Refusal> save_settings_locked(const std::filesystem::path& path,
                                                  const PlaySettings& settings) {
  if (auto valid = validate(settings); !valid) return std::unexpected(valid.error());
  // A file that could not be read at launch: the session runs on the defaults, writing them would replace it.
  // Read again at each attempt; a transient refusal (antivirus, indexer) does not block the whole session.
  if (is_unreadable(path)) {
    if (auto again = read_file(path); !again)
      return refuse(RefusalCode::FileUnwritable,
                    std::format("{}: unreadable at startup, not rewritten", core::to_utf8(path)));
    set_unreadable(path, false);
    log_channel("app")->info("{} reads again: the session's changes are written to it",
                             core::to_utf8(path.filename()));
    // The session started on the defaults: they are the merge base, and only the values changed since replace
    // the file's.
    if (!remembered(path))
      if (toml::parse_result base = toml::parse(format_settings(PlaySettings{})); base)
        remember(path, std::move(base).table());
  }
  std::string text = format_settings(settings);
  // Formatted and read only once: the merge and the base of the next one start from the same table.
  toml::parse_result fresh = toml::parse(text);
  // The keys of a more recent version stay: going back to this one does not erase them. A file that exists
  // without being readable is not overwritten: the write is refused, and retried at the next round.
  auto existing = read_file(path);
  if (!existing) return std::unexpected(existing.error());
  set_unreadable(path, false);
  // An old file (before version 2) is not merged: it is replaced.
  if (*existing && file_version(**existing) >= kSettingsVersion) {
    toml::parse_result old = toml::parse(**existing);
    if (!old) {
      if (auto copy = keep_invalid_copy(path); !copy) return copy;
    }
    if (old && fresh) {
      toml::table merged = fresh.table();
      // The file read as at loading: a value it does not know (more recent version) is set aside, without
      // making the keep_unknown_keys base fail.
      toml::table pruned = old.table();
      const auto on_disk = read_settings_lenient(pruned, nullptr);
      toml::parse_result disk = on_disk ? toml::parse(format_settings(*on_disk)) : toml::parse_result{};
      // Rewritten in the meantime by another launch: its keys stay, only ours change.
      if (const auto before = remembered(path); before && disk) {
        merged = disk.table();
        apply_own_changes(merged, *before, fresh.table());
      }
      if (on_disk) {
        keep_unknown_keys(merged, pruned, settings_from_table);
        // The value set aside comes back as it is as long as this process has not changed it.
        if (disk) keep_rejected_values(merged, old.table(), pruned, disk.table());
      }
      // Never lowered: the recent version, launched again, knows that an older player went by.
      if (const auto version = old.table()["version"].value<std::int64_t>();
          version && *version > kSettingsVersion)
        merged.insert_or_assign("version", *version);
      text = ordered_text(merged);
    }
  }
  auto written = core::write_text_atomically(path, text);
  // The base of the next merge only changes once the write is done: refused, the next one still carries this
  // change.
  if (!written) return written;
  if (fresh) remember(path, std::move(fresh).table());
  return written;
}

}  // namespace

}  // namespace kirari::app::play
