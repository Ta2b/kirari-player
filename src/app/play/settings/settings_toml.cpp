// The play.toml settings file: reading (parse_settings, load_settings) and writing (save_settings); the
// formatting (format_settings) is in settings_schema.cpp. The values read go through validate()
// (settings.cpp).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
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
#include <toml++/toml.hpp>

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
      if (dropped != nullptr) dropped->push_back(set_aside_text(refusal));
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

// The merge base of a file: a write puts in the file what the session changed since, and nothing else.
struct Base {
  enum class From : std::uint8_t {
    File,      // what this process last read or wrote of it
    Defaults,  // none read (held, missing): the session started from the defaults
    Session,   // the same, with what the first video's preset put in them (note_session_start)
  };
  toml::table table;  // formatted
  From from = From::File;
};

struct SeenSettings {
  std::mutex mutex;
  std::map<std::filesystem::path, Base> bases;
  std::set<std::filesystem::path> unreadable;  // read without success: never rewritten
  // The last settings a write could not put in the file, until one goes through: every reading gives them
  // back (with_unwritten).
  struct Unwritten {
    PlaySettings settings;
    std::uint64_t ticket = 0;  // settings_ticket
  };
  std::map<std::filesystem::path, Unwritten> unwritten;
  // settings.toml not read at launch: what the session last wrote of it, the defaults at first.
  std::map<std::filesystem::path, core::Settings> unread_engines;
};

SeenSettings& seen() {
  static SeenSettings instance;
  return instance;
}

void remember(const std::filesystem::path& path, toml::table table) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  s.bases.insert_or_assign(path, Base{.table = std::move(table)});
}

std::optional<Base> merge_base(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto found = s.bases.find(path);
  if (found == s.bases.end()) return std::nullopt;
  return found->second;
}

std::optional<toml::table> remembered(const std::filesystem::path& path) {
  std::optional<Base> base = merge_base(path);
  if (!base) return std::nullopt;
  return std::move(base->table);
}

// Nothing read of the file, now or before: the session runs on the defaults, which are nobody's choice and
// do not go over the settings of a file that reads later.
void base_on_defaults(const std::filesystem::path& path) {
  toml::parse_result table = toml::parse(format_settings(PlaySettings{}));
  if (!table) return;
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  s.bases.insert_or_assign(path, Base{.table = std::move(table).table(), .from = Base::From::Defaults});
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

// A refused write keeps its settings as the file would hold them, unless a more recent one was refused too; a
// write that goes through forgets those of its snapshot and before.
void keep_unwritten(const std::filesystem::path& path, const PlaySettings& settings, std::uint64_t ticket) {
  PlaySettings written = parse_settings(format_settings(settings)).value_or(settings);
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto [at, added] = s.unwritten.try_emplace(path);
  if (added || at->second.ticket <= ticket) at->second = {.settings = std::move(written), .ticket = ticket};
}

void forget_unwritten(const std::filesystem::path& path, std::uint64_t ticket) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  if (const auto at = s.unwritten.find(path); at != s.unwritten.end() && at->second.ticket <= ticket)
    s.unwritten.erase(at);
}

std::optional<PlaySettings> unwritten(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto found = s.unwritten.find(path);
  if (found == s.unwritten.end()) return std::nullopt;
  return found->second.settings;
}

// The file's settings with what the refused writes changed in them, as the write that goes through will
// merge them (merged_text): a disk full or a file held does not take the session back to its old settings.
PlaySettings with_unwritten(const std::filesystem::path& path, const PlaySettings& on_disk) {
  const auto kept = unwritten(path);
  if (!kept) return on_disk;
  const auto before = remembered(path);
  const toml::parse_result ours = toml::parse(format_settings(*kept));
  toml::parse_result merged = toml::parse(format_settings(on_disk));
  if (!before || !ours || !merged) return *kept;
  apply_own_changes(merged.table(), *before, ours.table());
  return settings_from_table(merged.table()).value_or(*kept);
}

// Without settings in the file (missing, blank, older version), a write replaces it whole.
PlaySettings unwritten_or_default(const std::filesystem::path& path) {
  return unwritten(path).value_or(PlaySettings{});
}

// The same for a loading, which the session starts from.
PlaySettings without_file(const std::filesystem::path& path) {
  if (!unwritten(path) || !merge_base(path)) base_on_defaults(path);
  return unwritten_or_default(path);
}

// The file read again, on_disk is the base of the next merge, and session what a write refused since holds.
void remember_read(const std::filesystem::path& path, const PlaySettings& on_disk,
                   const PlaySettings& session) {
  if (toml::parse_result table = toml::parse(format_settings(on_disk)); table)
    remember(path, std::move(table).table());
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  if (const auto at = s.unwritten.find(path); at != s.unwritten.end()) at->second.settings = session;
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

// A play.toml about to be replaced while it holds something the rewrite drops (invalid TOML, a mistaken
// value, a file the lenient reading gave up on): a copy keeps it first
// ("play.toml.invalid-YYYYMMDD-HHMMSS"), so that a hand edit made during the session is not lost. Refused
// without a copy.
std::expected<void, Refusal> keep_invalid_copy(const std::filesystem::path& path) {
  // An identical copy already kept is enough: a disk that refuses writing does not fill the folder with a
  // copy every ten seconds.
  const auto current = core::read_text_file_if_present(path);
  for (const std::filesystem::path& copy : invalid_copies(path)) {
    const auto kept = core::read_text_file_if_present(copy);
    if (current && kept && *current == *kept) return {};
  }
  const std::filesystem::path aside = invalid_copy_name(path);
  std::error_code error;
  std::filesystem::copy_file(path, aside, std::filesystem::copy_options::overwrite_existing, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: cannot copy the old file ({})", core::to_utf8(path), error.message()));
  log_channel("app")->warn("{} invalid: copy kept in {}", core::to_utf8(path.filename()),
                           core::to_utf8(aside.filename()));
  prune_invalid_copies(path, aside);
  return {};
}

// A file from before version 2, set aside as play.toml.v<N> rather than deleted, so that its settings can
// still be read there; a copy already there (a backup restored by hand twice) is not replaced.
std::filesystem::path old_version_name(const std::filesystem::path& path, std::int64_t version) {
  std::filesystem::path kept = path;
  kept += std::format(".v{}", version);
  return unused_name(kept);
}

// A reading refused during the session (a file another program holds, a hand edit that is not TOML): what
// this process last read or wrote of the file, refused writes included. The defaults a caller would start
// from instead would be written over the user's settings, taken for choices.
std::expected<PlaySettings, Refusal> last_known(const std::filesystem::path& path, Refusal refusal) {
  if (!merge_base(path)) base_on_defaults(path);
  const auto last = merge_base(path);
  std::optional<PlaySettings> settings = unwritten(path);
  if (!settings && last && last->from != Base::From::Defaults)
    if (auto read = settings_from_table(last->table)) settings = std::move(*read);
  if (settings) {
    log_channel("app")->warn("{}: not read again, its last settings stay ({})",
                             core::to_utf8(path.filename()), refusal.detail);
    return *settings;
  }
  return std::unexpected(std::move(refusal));
}

}  // namespace

// --- Loading ---

std::expected<PlaySettings, Refusal> load_settings(const std::filesystem::path& path,
                                                   std::vector<std::string>* ignored) {
  auto read_text = read_file(path);
  if (!read_text) {
    // At launch, default settings for the session, but the file is not theirs: save_settings does not
    // overwrite it.
    set_unreadable(path, true);
    return last_known(path, std::move(read_text.error()));
  }
  // Read, or missing: the transient lock has gone, writes resume.
  set_unreadable(path, false);
  if (!*read_text) return without_file(path);  // absent
  const std::string& text = **read_text;
  // Empty or blank (cut to 0 bytes by a power cut, emptied by hand): nothing to keep, read as absent rather
  // than set aside as play.toml.v0 at every such launch.
  if (text.find_first_not_of(" \t\r\n") == std::string::npos) return without_file(path);
  // A file from before version 2 (the sections and keys of that time) is not read: the defaults replace it.
  // It is set aside as play.toml.v<N> rather than deleted, so that its settings can still be read there.
  if (const auto version = file_version(text); version < kSettingsVersion) {
    const std::filesystem::path kept = old_version_name(path, version);
    std::error_code moved;
    std::filesystem::rename(path, kept, moved);
    // The rename refused (file held, permissions): a copy of the text already read, otherwise the first save
    // would overwrite it; nothing is erased.
    if (moved) {
      if (const auto copied = core::write_text_atomically(kept, text); !copied) {
        log_channel("app")->warn("{}: old version {}, neither renamed nor copied ({}); default settings",
                                 core::to_utf8(path.filename()), version, copied.error().detail);
        return without_file(path);
      }
    }
    log_channel("app")->info("{}: old version {}, set aside as {}; default settings",
                             core::to_utf8(path.filename()), version, core::to_utf8(kept.filename()));
    if (ignored != nullptr) *ignored = {std::string(kSetAsidePrefix) + core::to_utf8(kept.filename())};
    return without_file(path);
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
    log_channel("app")->warn("{}: value set aside, default kept: {}", core::to_utf8(path.filename()), why);
  if (ignored != nullptr) *ignored = std::move(dropped);
  if (!settings)
    return last_known(path,
                      Refusal{.code = settings.error().code,
                              .detail = std::format("{}: {}", core::to_utf8(path), settings.error().detail),
                              .key = settings.error().key});
  PlaySettings session = with_unwritten(path, *settings);
  remember_read(path, *settings, session);
  return session;
}

bool settings_unwritten(const std::filesystem::path& path) {
  return unwritten(path).has_value();
}

std::expected<core::Settings, Refusal> load_engine_settings(const std::filesystem::path& path,
                                                            std::vector<std::string>* skipped) {
  if (auto text = read_file(path); !text) return std::unexpected(text.error());
  return core::load_settings(path, skipped);
}

void note_engines_unread(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  s.unread_engines.insert_or_assign(path, core::Settings{});
}

namespace {

// The file's settings with what the session changed since `before`.
core::Settings with_changes(core::Settings file, const core::Settings& before, const core::Settings& now) {
  const auto take = [&](auto member) {
    if (now.*member != before.*member) file.*member = now.*member;
  };
  take(&core::Settings::first_run_done);
  take(&core::Settings::first_run_step);
  take(&core::Settings::open_with_registered);
  take(&core::Settings::chosen_engines);
  take(&core::Settings::installed_engines);
  take(&core::Settings::preferred);
  take(&core::Settings::resume_position);
  return file;
}

}  // namespace

std::expected<void, Refusal> save_engine_settings(const std::filesystem::path& path,
                                                  const core::Settings& settings) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto unread = s.unread_engines.find(path);
  if (unread == s.unread_engines.end()) return core::save_settings(path, settings);
  auto file = core::load_settings(path);
  // Read but invalid: core::save_settings keeps its copy, then writes the session's.
  if (!file && file.error().code == RefusalCode::FileUnreadable)
    return std::unexpected(std::move(file.error()));
  auto written =
      core::save_settings(path, file ? with_changes(std::move(*file), unread->second, settings) : settings);
  if (written) unread->second = settings;
  return written;
}

// Through read_file, like a load: its size cap holds here too (the lenient reading of a giant file cost
// minutes on the update thread).
std::expected<PlaySettings, Refusal> peek_settings(const std::filesystem::path& path) {
  auto text = read_file(path);
  if (!text) return std::unexpected(text.error());
  if (!*text || file_version(**text) < kSettingsVersion) return unwritten_or_default(path);
  auto settings = parse_settings_lenient(**text);
  if (!settings) return settings;
  return with_unwritten(path, *settings);
}

bool current_settings_file(const std::filesystem::path& path) {
  const auto text = read_file(path);
  return text && *text && file_version(**text) >= kSettingsVersion;
}

bool names_key(const std::filesystem::path& path, std::string_view section, std::string_view key) {
  const auto text = read_file(path);
  if (!text || !*text) return false;
  const toml::parse_result parsed = toml::parse(**text);
  if (!parsed) return false;
  const toml::table* table = parsed.table()[section].as_table();
  return table != nullptr && table->contains(key);
}

// --- Writing ---

void note_session_start(const std::filesystem::path& path, const PlaySettings& started) {
  const toml::parse_result now = toml::parse(format_settings(started));
  if (!now) return;
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto base = s.bases.find(path);
  if (base == s.bases.end() || base->second.from == Base::From::File) return;
  base->second.from = Base::From::Session;
  // What a refused write holds stays a change of the user, but not what the preset has put since beside it.
  const auto kept = s.unwritten.find(path);
  if (kept == s.unwritten.end()) {
    base->second.table = now.table();
  } else if (const toml::parse_result before = toml::parse(format_settings(kept->second.settings)); before) {
    apply_own_changes(base->second.table, before.table(), now.table());
    kept->second.settings = settings_from_table(now.table()).value_or(started);
  }
}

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

// A file from before version 2 found at rewrite (restored by hand during the session): kept aside as
// play.toml.v<N> before the rewrite replaces it, unless the loading already copied it.
std::expected<void, Refusal> keep_old_version(const std::filesystem::path& path, const std::string& text) {
  if (text.find_first_not_of(" \t\r\n") == std::string::npos) return {};
  const std::int64_t version = file_version(text);
  std::filesystem::path first = path;
  first += std::format(".v{}", version);
  if (core::read_text_file_if_present(first).value_or(std::nullopt) == text) return {};
  return core::write_text_atomically(old_version_name(path, version), text);
}

// The text to write over a file of this version or a newer one (old): this process's settings (fresh) merged
// with what the file holds that this process did not change.
std::expected<std::string, Refusal> merged_text(const std::filesystem::path& path, const toml::table& old,
                                                const toml::table& fresh) {
  toml::table merged = fresh;
  // The file read as at loading: a value it does not know (more recent version) is set aside, without making
  // the keep_unknown_keys base fail.
  toml::table pruned = old;
  const auto on_disk = read_settings_lenient(pruned, nullptr);
  // Given up on (too many refused values): neither its unknown keys nor its values can be kept, the file is
  // kept aside before the rewrite replaces it.
  if (!on_disk)
    if (auto copy = keep_invalid_copy(path); !copy) return std::unexpected(copy.error());
  toml::parse_result disk = on_disk ? toml::parse(format_settings(*on_disk)) : toml::parse_result{};
  // Rewritten in the meantime by another launch: its keys stay, only ours change.
  if (const auto before = remembered(path); before && disk) {
    merged = disk.table();
    apply_own_changes(merged, *before, fresh);
  }
  const auto version = old["version"].value<std::int64_t>();
  const bool newer_file = version && *version > kSettingsVersion;
  if (on_disk) {
    keep_unknown_keys(merged, pruned, settings_from_table);
    // The value set aside comes back as it is as long as this process has not changed it; a mistake in a file
    // of this version is dropped, the file kept aside first.
    if (disk && keep_rejected_values(merged, old, pruned, disk.table(), newer_file) > 0)
      if (auto copy = keep_invalid_copy(path); !copy) return std::unexpected(copy.error());
  }
  // Never lowered: the recent version, launched again, knows that an older player went by.
  if (newer_file) merged.insert_or_assign("version", *version);
  return ordered_text(merged);
}

// These settings, where a value validate() refuses is replaced by the file's (what this process last read or
// wrote of it), otherwise by the default: it does not hold back the others. refused: why, for the first one.
std::expected<PlaySettings, Refusal> without_refused_values(const std::filesystem::path& path,
                                                            const PlaySettings& settings,
                                                            std::optional<Refusal>& refused) {
  auto valid = validate(settings);
  if (valid) return valid;
  refused = valid.error();
  const toml::table asked = settings_table(settings);
  toml::table kept = asked;
  auto read = read_settings_lenient(kept, nullptr);
  const std::optional<toml::table> before = remembered(path);
  if (!read || !before) return read;
  for (const auto& [section, node] : asked) {
    const toml::table* keys = node.as_table();
    toml::table* target = kept.get_as<toml::table>(section.str());
    const toml::table* old = before->get_as<toml::table>(section.str());
    if (keys == nullptr || target == nullptr || old == nullptr) continue;
    for (const auto& [key, value] : *keys)
      if (const toml::node* was = old->get(key.str()); was != nullptr && !target->contains(key.str()))
        target->insert(key.str(), *was);
  }
  return settings_from_table(kept);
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
  std::optional<Refusal> refused;
  const auto accepted = without_refused_values(path, settings, refused);
  if (!accepted) return std::unexpected(accepted.error());
  auto written = save_settings_locked(path, *accepted);
  if (!written) {
    keep_unwritten(path, *accepted, ticket);
    return written;
  }
  forget_unwritten(path, ticket);
  order.written[path] = ticket;
  if (refused) return std::unexpected(std::move(*refused));
  return written;
}

namespace {

std::expected<void, Refusal> save_settings_locked(const std::filesystem::path& path,
                                                  const PlaySettings& settings) {
  // A file that could not be read at launch: the session runs on the defaults, writing them would replace it.
  // Read again at each attempt; a transient refusal (antivirus, indexer) does not block the whole session.
  // Then only the values changed since the merge base replace the file's.
  if (is_unreadable(path)) {
    if (auto again = read_file(path); !again)
      return refuse(RefusalCode::FileUnwritable,
                    std::format("{}: unreadable at startup, not rewritten", core::to_utf8(path)));
    set_unreadable(path, false);
    log_channel("app")->info("{} reads again: the session's changes are written to it",
                             core::to_utf8(path.filename()));
  }
  std::string text = format_settings(settings);
  // Formatted and read only once: the merge and the base of the next one start from the same table.
  toml::parse_result fresh = toml::parse(text);
  // The keys of a more recent version stay: going back to this one does not erase them. A file that exists
  // without being readable is not overwritten: the write is refused, and retried at the next round.
  auto existing = read_file(path);
  if (!existing) return std::unexpected(existing.error());
  set_unreadable(path, false);
  // An old file (before version 2) is not merged: it is replaced, kept aside first when it appeared since the
  // loading (a backup restored by hand during the session).
  if (*existing && file_version(**existing) < kSettingsVersion)
    if (auto kept = keep_old_version(path, **existing); !kept) return kept;
  if (*existing && file_version(**existing) >= kSettingsVersion) {
    toml::parse_result old = toml::parse(**existing);
    if (!old) {
      if (auto copy = keep_invalid_copy(path); !copy) return copy;
    } else if (fresh) {
      auto merged = merged_text(path, old.table(), fresh.table());
      if (!merged) return std::unexpected(merged.error());
      text = std::move(*merged);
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
