// The check for new player versions; update_install.h downloads and installs them.
//
//   Check: manifest.toml and manifest.toml.sig of the latest release (https, the system's curl), the
//   Ed25519 signature checked with the public keys compiled into the player. The only data sent: the
//   HTTPS request. A more recent version is announced (notice and General > Application page); in "Install
//   automatically", update_install.h then fetches the file the signed manifest vouches for.
// Without a compiled signing key, nothing is trusted: the check says why and does nothing else.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/system/update_choice.h"
#include "core/types.h"
#include "core/update_manifest.h"

namespace kirari::app::play {

// The releases repository and the public key (hexadecimal, 64 digits), set at compile time
// (KIRARI_RELEASE_REPO, KIRARI_UPDATE_PUBKEY); the key is empty as long as the signing key does not exist.
std::string_view release_repo();
std::string_view installed_version();

// Where to look for the manifest: that of the latest release ("latest"), the only published channel.
std::string manifest_url(std::string_view repo);
// The releases page, where the user takes the new version.
std::string releases_page(std::string_view repo);

// What the player keeps between two launches (<data>/update.toml). The fields of older versions that applied
// themselves (staged_*, previous_version, unconfirmed_*…) are ignored when reading.
struct UpdateState {
  std::int64_t last_check_unix = 0;    // the last check that got an answer from the server
  std::int64_t last_attempt_unix = 0;  // the last attempt, answered or not (new attempt after an outage)
  std::string latest_version;          // the most recent seen and more recent than the installed one; empty:
                                       // up to date
  std::string notes_url;
  std::string last_error;
  std::vector<std::string> revoked_keys;  // public keys a verified manifest has revoked
  // The update downloaded and checked against the manifest (update_install.h), not prepared yet.
  std::string fetched_version;
  std::string fetched_path;     // UTF-8
  std::string fetched_section;  // the manifest section it came from: another copy does not take it
  std::string fetched_sha256;
  // The update prepared, installed when the player closes.
  std::string ready_version;
  std::string ready_path;    // UTF-8: what the closing installs (.AppImage, unpacked folder)
  std::string ready_sha256;  // the AppImage's, checked again just before the swap
  // An installation under way, and the copy it goes into (UTF-8): still set at a launch of that copy, it was
  // cut and is undone (update_trial.h).
  std::string swapping_version;
  std::string swapping_place;
  // The version installed and in trial, the copy it went into (UTF-8), the one it replaced, its launches so
  // far and those that failed. trial_pending: the last launch has not played a video yet.
  std::string trial_version;
  std::string trial_place;
  std::string trial_previous;
  int trial_launches = 0;
  int trial_failures = 0;
  bool trial_pending = false;
  // A version that did not start here: not downloaded again, a newer one is.
  std::string refused_version;
  // The version whose download or preparation failed, how many times, and when it is tried again.
  std::string attempt_version;
  int attempt_failures = 0;
  std::int64_t retry_after_unix = 0;
  // Said once at the next video: an update installed, or undone.
  std::string notice;
  // "Install automatically" has been announced once: the old "notify" reads as it.
  bool mode_announced = false;
  friend bool operator==(const UpdateState&, const UpdateState&) = default;
};

// A download: the address into the file, in max_seconds at most. The player's is curl; a test gives its own.
using UpdateFetch = std::function<std::expected<void, Refusal>(
    std::string_view url, const std::filesystem::path& file, int max_seconds, const std::stop_token& stop)>;

std::string format_update_state(const UpdateState& state);
std::expected<UpdateState, Refusal> parse_update_state(std::string_view toml_text);
// Forgets the announcement, and the prepared update, of a version already installed (or older, or
// unreadable): after installation, the notice does not come back until the next check, which may take a week.
void forget_installed_announce(UpdateState& state, std::string_view installed);
// Missing: the empty state. Unreadable: the empty state, but with the revoked keys that can still be read in
// it; save_update_state then keeps a copy of the file in <file>.bak. The announcement of a version that is no
// longer new is forgotten.
UpdateState load_update_state(const std::filesystem::path& file);
// Like load_update_state, but a file present that cannot be read (held, permissions) is a refusal, not the
// empty state.
std::expected<UpdateState, Refusal> read_update_state(const std::filesystem::path& file);
// Rewrites the file: state's fields, plus the unknown keys of a more recent version.
std::expected<void, Refusal> save_update_state(const std::filesystem::path& file, const UpdateState& state);
// The text to write: state, then the keys of previous this version does not know (except the fields of the
// versions that applied themselves).
std::string merge_update_state(std::string_view previous, const UpdateState& state);
// Read, change, rewrite if something changed, without another thread of the process slipping in between the
// read and the write. change is short: never any network under this lock.
std::expected<void, Refusal> change_update_state(const std::filesystem::path& file,
                                                 const std::function<void(UpdateState&)>& change);
// The updates thread: a check if may_check (first round, or nothing is playing) and if it is due, kept in
// file and logged.
void check_updates_if_due(const std::filesystem::path& file, UpdateMode mode, UpdateFrequency frequency,
                          bool may_check, std::int64_t now_unix, const std::stop_token& stop);
// "Check now": a check at once, kept in file; the write refusal counts after a successful check.
std::expected<std::string, Refusal> check_updates_now(const std::filesystem::path& file,
                                                      const std::stop_token& stop);
// The same, with this download (trials). The state lock is only held to read then rewrite the file, never
// during the download: what another task changes there in the meantime stays, the check only carries over its
// own fields.
void check_updates_if_due(const std::filesystem::path& file, UpdateMode mode, UpdateFrequency frequency,
                          bool may_check, std::int64_t now_unix, const std::stop_token& stop,
                          const UpdateFetch& fetch);
std::expected<std::string, Refusal> check_updates_now(const std::filesystem::path& file,
                                                      const std::stop_token& stop, const UpdateFetch& fetch);

// After an attempt without an answer from the server (no network), the next one waits at least this delay,
// not the whole chosen period.
inline constexpr std::int64_t kUpdateRetrySeconds = 3600;

// Should we check now? frequency: "launch" (at each launch), "daily", "weekly"; mode "never": never.
bool update_due(const UpdateState& state, UpdateMode mode, UpdateFrequency frequency, std::int64_t now_unix);

struct CheckResult {
  std::optional<core::UpdateManifest> newer;  // more recent than the player
  std::string message;                        // "up to date", "0.7.0 available"…
  std::vector<std::string> revoked_keys;      // revoked by the verified manifest, to keep
};

// The HTTP status curl writes through --write-out kCurlStatusFormat ("kirari-http 404"), never read in its
// error messages; missing for another line.
inline constexpr std::string_view kCurlStatusFormat = "kirari-http %{http_code}\n";
std::optional<int> curl_status_line(std::string_view line);

// The readable refusal of a curl failure (exit code, HTTP status, 0 without an answer): "no Internet
// connection"…; a file missing from the server (HTTP 404) is refused as TrackUnavailable.
Refusal curl_failure(int code, int http_status);

// The curl arguments common to fetch_https and query_https (web_query.h): -q first (no .curlrc changes what
// curl does), https only, redirects included, size and duration bounded, then the system's proxy and
// revocation (curl_system_args).
std::vector<std::string> curl_https_args(std::string_view url, std::int64_t max_bytes, int max_seconds);

// Where "Download page" leads: the release's notes page if it is under https://github.com/<repo>/, otherwise
// the repository's releases page (a manifest, or update.toml, does not lead the user elsewhere).
std::string download_page_url(std::string_view notes_url, std::string_view repo);

// A release file of max_bytes at most: a .part already there is resumed (curl -C -), so a download cut by the
// closing goes on at the next launch. background (a video plays): bounded to 2 MB/s, like the small files' 1
// MB/s.
std::expected<void, Refusal> fetch_https_package(std::string_view url, const std::filesystem::path& file,
                                                 std::int64_t max_bytes, int max_seconds, bool background,
                                                 const std::stop_token& stop);
// The player's download: the system's curl, https only (a 404 is refused as TrackUnavailable).
std::expected<void, Refusal> fetch_https(std::string_view url, const std::filesystem::path& file,
                                         int max_seconds, const std::stop_token& stop);
// The same, for a file larger than the manifests (a theme's audio, aniskip.h).
std::expected<void, Refusal> fetch_https_up_to(std::string_view url, const std::filesystem::path& file,
                                               std::int64_t max_bytes, int max_seconds,
                                               const std::stop_token& stop);
// The public keys the player trusts: the active one, then the backup one if it is compiled, minus the revoked
// ones.
std::vector<std::string> update_public_keys(const std::vector<std::string>& revoked);
// The same check, with this download, these public keys (hexadecimal) and this installed version: the
// manifest must be signed by one of them, and no longer holds if its own key is revoked in it.
std::expected<CheckResult, Refusal> check_for_update(const std::stop_token& stop, const UpdateFetch& fetch,
                                                     const std::vector<std::string>& keys,
                                                     std::string_view installed);

// The keys a verified manifest revokes, added to kept without duplicates and up to 16 in all: an oversized
// manifest does not make update.toml grow without end.
void keep_revoked_keys(std::vector<std::string>& kept, std::vector<std::string> fresh);

// The check in the background: updates state (attempt, last answer, version seen, revoked keys). Returns the
// message. To be run outside playback.
std::expected<std::string, Refusal> run_update_check(UpdateState& state, const std::stop_token& stop,
                                                     const UpdateFetch& fetch, std::int64_t now_unix);

}  // namespace kirari::app::play
