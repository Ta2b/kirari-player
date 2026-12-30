// The update state (<data>/update.toml): reading, rewriting without losing the keys of a more recent version,
// and the checks of the background thread and the "Check now" button, which only hold the lock to read then
// rewrite the file.
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

#include "app/play/system/updater.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/update_manifest.h"
#include "core/wall_clock.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

}  // namespace

// --- Format and reading ---

std::string format_update_state(const UpdateState& state) {
  toml::table root;
  root.insert("last_check_unix", state.last_check_unix);
  root.insert("last_attempt_unix", state.last_attempt_unix);
  root.insert("latest_version", state.latest_version);
  root.insert("notes_url", state.notes_url);
  root.insert("last_error", state.last_error);
  toml::array revoked;
  for (const std::string& key : state.revoked_keys) revoked.push_back(key);
  root.insert("revoked_keys", std::move(revoked));
  root.insert("fetched_version", state.fetched_version);
  root.insert("fetched_path", state.fetched_path);
  root.insert("fetched_section", state.fetched_section);
  root.insert("fetched_sha256", state.fetched_sha256);
  root.insert("ready_version", state.ready_version);
  root.insert("ready_path", state.ready_path);
  root.insert("ready_sha256", state.ready_sha256);
  root.insert("refused_version", state.refused_version);
  root.insert("skipped_version", state.skipped_version);
  root.insert("remind_version", state.remind_version);
  root.insert("remind_after_unix", std::int64_t{state.remind_after_unix});
  root.insert("notice", state.notice);
  root.insert("attempt_version", state.attempt_version);
  root.insert("install_asked", state.install_asked);
  root.insert("attempt_failures", std::int64_t{state.attempt_failures});
  root.insert("retry_after_unix", std::int64_t{state.retry_after_unix});
  std::ostringstream out;
  out << root << '\n';
  return out.str();
}

std::expected<UpdateState, Refusal> parse_update_state(std::string_view text) {
  toml::parse_result parsed = toml::parse(text);
  if (!parsed)
    return refuse(RefusalCode::FileUnreadable, std::format("update.toml: {}", parsed.error().description()));
  const toml::table& root = parsed.table();
  UpdateState state;
  state.last_check_unix = root["last_check_unix"].value_or(std::int64_t{0});
  state.last_attempt_unix = root["last_attempt_unix"].value_or(std::int64_t{0});
  state.latest_version = root["latest_version"].value_or(std::string());
  state.notes_url = root["notes_url"].value_or(std::string());
  state.last_error = root["last_error"].value_or(std::string());
  if (const toml::array* revoked = root["revoked_keys"].as_array())
    for (const toml::node& key : *revoked)
      if (auto hex = key.value<std::string>()) state.revoked_keys.push_back(std::move(*hex));
  state.fetched_version = root["fetched_version"].value_or(std::string());
  state.fetched_path = root["fetched_path"].value_or(std::string());
  state.fetched_section = root["fetched_section"].value_or(std::string());
  state.fetched_sha256 = root["fetched_sha256"].value_or(std::string());
  state.ready_version = root["ready_version"].value_or(std::string());
  state.ready_path = root["ready_path"].value_or(std::string());
  state.ready_sha256 = root["ready_sha256"].value_or(std::string());
  state.refused_version = root["refused_version"].value_or(std::string());
  state.skipped_version = root["skipped_version"].value_or(std::string());
  state.remind_version = root["remind_version"].value_or(std::string());
  state.remind_after_unix = root["remind_after_unix"].value_or(std::int64_t{0});
  state.notice = root["notice"].value_or(std::string());
  state.attempt_version = root["attempt_version"].value_or(std::string());
  state.install_asked = root["install_asked"].value_or(false);
  state.attempt_failures = static_cast<int>(
      std::clamp(root["attempt_failures"].value_or(std::int64_t{0}), std::int64_t{0}, std::int64_t{100}));
  state.retry_after_unix = root["retry_after_unix"].value_or(std::int64_t{0});
  return state;
}

namespace {

// The revoked keys a damaged update.toml (truncated, edited by hand) still lets us read: any sequence of 64
// hexadecimal digits in quotes, in the list after "revoked_keys". A revoked key does not become trusted again
// because the file is unreadable.
std::vector<std::string> salvage_revoked_keys(std::string_view text) {
  std::vector<std::string> keys;
  const std::size_t name = text.find("revoked_keys");
  if (name == std::string_view::npos) return keys;
  text.remove_prefix(name);
  const std::size_t open = text.find('[');
  if (open == std::string_view::npos) return keys;
  text.remove_prefix(open + 1);
  if (const std::size_t close = text.find(']'); close != std::string_view::npos) text = text.substr(0, close);
  constexpr std::size_t kQuoted = 66;  // 64 digits and two quotes
  for (std::size_t i = 0; i + kQuoted <= text.size();) {
    if (text[i] != '"' || text[i + kQuoted - 1] != '"') {
      ++i;
      continue;
    }
    std::string key = core::ascii_lower(text.substr(i + 1, kQuoted - 2));
    const bool hex =
        std::ranges::all_of(key, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    if (hex && std::ranges::find(keys, key) == keys.end()) keys.push_back(std::move(key));
    i += hex ? kQuoted : 1;
  }
  return keys;
}

}  // namespace

void forget_fetched(UpdateState& state) {
  state.fetched_version.clear();
  state.fetched_path.clear();
  state.fetched_section.clear();
  state.fetched_sha256.clear();
}

void forget_ready(UpdateState& state) {
  state.ready_version.clear();
  state.ready_path.clear();
  state.ready_sha256.clear();
}

void skip_version(UpdateState& state, const std::string& version) {
  state.skipped_version = version;
  if (state.fetched_version == version) forget_fetched(state);
  if (state.ready_version == version) forget_ready(state);
}

void forget_withdrawn(UpdateState& state, std::string_view latest) {
  const auto withdrawn = [&](const std::string& version) {
    const auto order = core::compare_versions(version, latest);
    return !version.empty() && (!order || *order > 0);
  };
  if (withdrawn(state.fetched_version)) forget_fetched(state);
  if (withdrawn(state.ready_version)) forget_ready(state);
}

void forget_other_channel(UpdateState& state, UpdateChannel channel) {
  if (channel == UpdateChannel::Test) return;
  const auto prerelease = [](const std::string& version) { return version.contains('-'); };
  if (prerelease(state.fetched_version)) forget_fetched(state);
  if (prerelease(state.ready_version)) forget_ready(state);
  if (!prerelease(state.latest_version)) return;
  state.latest_version.clear();
  state.notes_url.clear();
}

void forget_installed_announce(UpdateState& state, std::string_view installed) {
  const auto newer = [&](const std::string& version) {
    const auto order = core::compare_versions(version, installed);
    return order && *order > 0;
  };
  if (!state.fetched_version.empty() && !newer(state.fetched_version)) forget_fetched(state);
  if (!state.ready_version.empty() && !newer(state.ready_version)) forget_ready(state);
  if (!state.refused_version.empty() && !newer(state.refused_version)) state.refused_version.clear();
  if (!state.skipped_version.empty() && !newer(state.skipped_version)) state.skipped_version.clear();
  if (!state.attempt_version.empty() && !newer(state.attempt_version)) {
    state.attempt_version.clear();
    state.attempt_failures = 0;
    state.retry_after_unix = 0;
  }
  if (state.latest_version.empty() || newer(state.latest_version)) return;
  state.latest_version.clear();
  state.notes_url.clear();
}

std::expected<UpdateState, Refusal> read_update_state(const fs::path& file) {
  // Missing is not unreadable: a file held by an antivirus does not pass for a new state, whose save would
  // erase the revoked keys.
  auto read = core::read_text_file_if_present(file);
  if (!read) return std::unexpected(std::move(read.error()));
  if (!*read) return UpdateState{};
  const std::string& text = **read;
  auto state = parse_update_state(text);
  if (state) {
    forget_installed_announce(*state, installed_version());
    return *state;
  }
  UpdateState salvaged;
  salvaged.revoked_keys = salvage_revoked_keys(text);
  return salvaged;
}

UpdateState load_update_state(const fs::path& file) {
  auto state = read_update_state(file);
  if (state) return std::move(*state);
  log_channel("app")->warn("update.toml cannot be read: {}", state.error().detail);  // i18n-ok: log
  return {};
}

// --- Rewriting under the lock ---

namespace {

// The keys this version writes, and those of the versions that applied themselves: removed.
bool own_or_obsolete_key(std::string_view key) {
  static constexpr std::array<std::string_view, 22> kOwn{
      "last_check_unix",   "latest_version",   "notes_url",    "last_error",      "revoked_keys",
      "last_attempt_unix", "fetched_version",  "fetched_path", "fetched_sha256",  "fetched_section",
      "ready_version",     "ready_path",       "ready_sha256", "refused_version", "attempt_version",
      "attempt_failures",  "retry_after_unix", "notice",       "install_asked",   "skipped_version",
      "remind_version",    "remind_after_unix"};
  // trial_* and swapping_*: each copy keeps them itself (update_record.h).
  return std::ranges::contains(kOwn, key) || key.starts_with("staged_") || key.starts_with("unconfirmed_") ||
         key.starts_with("trial_") || key.starts_with("swapping_") || key == "previous_version";
}

// One at a time in the process: the updates thread and the "Check now" button.
std::mutex& update_state_mutex() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace

std::string merge_update_state(std::string_view previous, const UpdateState& state) {
  std::string own = format_update_state(state);
  toml::parse_result before = toml::parse(previous);
  if (!before) return own;
  toml::table merged = toml::parse(own).table();
  // The keys of a more recent version stay: going back to it finds them again.
  for (auto&& [key, node] : before.table())
    if (!own_or_obsolete_key(key.str())) merged.insert(key, node);
  std::ostringstream out;
  out << merged << '\n';
  return out.str();
}

std::expected<void, Refusal> save_update_state(const fs::path& file, const UpdateState& state) {
  auto read = core::read_text_file_if_present(file);
  if (!read) return std::unexpected(std::move(read.error()));  // never written over the unknown
  const std::string previous = read->value_or(std::string());
  if (!previous.empty() && !toml::parse(previous)) {
    // An unreadable file is about to be replaced: its copy stays alongside, for whoever wants to look at it.
    fs::path backup = file;
    backup += ".bak";
    if (const auto kept = core::write_text_atomically(backup, previous); !kept)
      log_channel("app")->warn("update.toml.bak: {}", kept.error().detail);
  }
  return core::write_text_atomically(file, merge_update_state(previous, state));
}

std::expected<void, Refusal> change_update_state(const fs::path& file,
                                                 const std::function<void(UpdateState&)>& change) {
  const std::scoped_lock lock(update_state_mutex());
  auto read = read_update_state(file);
  if (!read) return std::unexpected(std::move(read.error()));  // nothing is rewritten
  UpdateState state = std::move(*read);
  const UpdateState before = state;
  change(state);
  if (state == before) return {};
  return save_update_state(file, state);
}

// --- Checks ---

namespace {

// The file's state, read under the lock; the network never holds it: "Check now" during a background check,
// or closing the player, do not wait forty seconds for curl. An unreadable file is a refusal, not an empty
// state: a check without the revoked keys would believe a manifest signed by one of them.
std::expected<UpdateState, Refusal> read_locked(const fs::path& file) {
  const std::scoped_lock lock(update_state_mutex());
  return read_update_state(file);
}

// What a check changed (after compared with before) is carried over to the file's state as it is now: another
// check, or a key revoked in the meantime, is not overwritten.
void adopt_check(UpdateState& current, const UpdateState& before, const UpdateState& after) {
  if (after.last_check_unix != before.last_check_unix) current.last_check_unix = after.last_check_unix;
  if (after.last_attempt_unix != before.last_attempt_unix)
    current.last_attempt_unix = after.last_attempt_unix;
  if (after.latest_version != before.latest_version) current.latest_version = after.latest_version;
  if (after.notes_url != before.notes_url) current.notes_url = after.notes_url;
  if (after.last_error != before.last_error) current.last_error = after.last_error;
  if (after.ready_version != before.ready_version) {
    current.ready_version = after.ready_version;
    current.ready_path = after.ready_path;
    current.ready_sha256 = after.ready_sha256;
  }
  if (after.fetched_version != before.fetched_version) {
    current.fetched_version = after.fetched_version;
    current.fetched_path = after.fetched_path;
    current.fetched_section = after.fetched_section;
    current.fetched_sha256 = after.fetched_sha256;
  }
  // The keys the check purged (unknown to this binary) leave the file too, not only the keys it added.
  for (const std::string& key : before.revoked_keys)
    if (std::ranges::find(after.revoked_keys, key) == after.revoked_keys.end())
      std::erase(current.revoked_keys, key);
  for (const std::string& key : after.revoked_keys)
    if (std::ranges::find(current.revoked_keys, key) == current.revoked_keys.end())
      current.revoked_keys.push_back(key);
}

std::expected<void, Refusal> keep_check(const fs::path& file, const UpdateState& before,
                                        const UpdateState& after) {
  return change_update_state(file, [&](UpdateState& current) { adopt_check(current, before, after); });
}

}  // namespace

void check_updates_if_due(const fs::path& file, UpdateMode mode, UpdateFrequency frequency,
                          UpdateChannel channel, bool may_check, std::int64_t now_unix,
                          const std::stop_token& stop) {
  check_updates_if_due(file, mode, frequency, may_check, now_unix, stop, UpdateFetch(fetch_https),
                       UpdateFetchPair(fetch_https_pair), channel);
}

void check_updates_if_due(const fs::path& file, UpdateMode mode, UpdateFrequency frequency, bool may_check,
                          std::int64_t now_unix, const std::stop_token& stop, const UpdateFetch& get,
                          const UpdateFetchPair& both, UpdateChannel channel) {
  if (!may_check) return;
  // An update.toml that cannot be read this time (antivirus) makes the check skip, rather than run without
  // the revoked keys.
  const std::expected<UpdateState, Refusal> read = read_locked(file);
  if (!read) {
    log_channel("app")->warn("update.toml cannot be read, check postponed: {}",  // i18n-ok: log
                             read.error().detail);
    return;
  }
  const UpdateState& before = *read;
  if (!update_due(before, mode, frequency, now_unix)) return;
  UpdateState after = before;
  const auto message = run_update_check(after, stop, get, now_unix, both, channel);
  if (const auto kept = keep_check(file, before, after); !kept)
    log_channel("app")->warn("update.toml: {}", kept.error().detail);
  log_channel("app")->info("update: {}",  // i18n-ok: log
                           message ? *message : message.error().detail);
}

std::expected<std::string, Refusal> check_updates_now(const fs::path& file, UpdateChannel channel,
                                                      const std::stop_token& stop) {
  return check_updates_now(file, stop, UpdateFetch(fetch_https), UpdateFetchPair(fetch_https_pair), channel);
}

std::expected<std::string, Refusal> check_updates_now(const fs::path& file, const std::stop_token& stop,
                                                      const UpdateFetch& get, const UpdateFetchPair& both,
                                                      UpdateChannel channel) {
  auto read = read_locked(file);
  if (!read) return std::unexpected(std::move(read.error()));
  const UpdateState before = std::move(*read);
  UpdateState after = before;
  auto message = run_update_check(after, stop, get, core::unix_now_s(), both, channel);
  const auto kept = keep_check(file, before, after);
  if (!kept && message) return std::unexpected(kept.error());
  return message;
}

bool check_unanswered(const UpdateState& state) {
  return state.last_attempt_unix > state.last_check_unix;
}

bool update_due(const UpdateState& state, UpdateMode mode, UpdateFrequency frequency, std::int64_t now_unix) {
  if (mode == UpdateMode::Never) return false;
  // A clock that went backwards: check, rather than waiting for it to catch up with the kept date.
  if (now_unix < state.last_check_unix || now_unix < state.last_attempt_unix) return true;
  // A recent attempt that got no answer (no network): a new attempt after an hour, not after the whole
  // period, nor at each launch.
  if (check_unanswered(state)) return now_unix - state.last_attempt_unix >= kUpdateRetrySeconds;
  if (frequency == UpdateFrequency::Launch) return true;
  const std::int64_t interval =
      frequency == UpdateFrequency::Weekly ? std::int64_t{7} * 86400 : std::int64_t{86400};
  return state.last_check_unix == 0 || now_unix - state.last_check_unix >= interval;
}

}  // namespace kirari::app::play
