// The check for new player versions; update_install.h downloads and installs them.
//
//   Check: manifest.toml and manifest.toml.sig of the chosen channel (https, the system's curl), the
//   Ed25519 signature checked with the public keys compiled into the player. The only data sent: the
//   HTTPS request. A more recent version is offered at launch (update_screen.h) and announced on the General
//   > Application page; update_install.h fetches the file the signed manifest vouches for when the user
//   installs it, or at launch in "Install automatically".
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

// Where to look for the manifest: that of the latest final release ("latest"), or the one the release
// kTestChannelTag holds, replaced at each publication, pre-release or final (tools/release/test-channel.sh).
inline constexpr std::string_view kTestChannelTag = "test-channel";
std::string manifest_url(std::string_view repo, UpdateChannel channel = UpdateChannel::Stable);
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
  // A version that did not start here: not downloaded again, a newer one is.
  std::string refused_version;
  // "Skip this version" on the launch screen: that version is no longer offered nor announced; a newer one
  // is.
  std::string skipped_version;
  // "Remind me later": the launch screen does not offer this version again, nor playback announce it, before
  // this time (a day later). A newer version is offered at once.
  std::string remind_version;
  std::int64_t remind_after_unix = 0;
  // The version whose download or preparation failed, how many times, and when it is tried again.
  std::string attempt_version;
  int attempt_failures = 0;
  std::int64_t retry_after_unix = 0;
  // Said once at the next video: an update installed, or undone (update_outcome.h).
  std::string notice;
  // The user asked for the prepared update ("Install now", "Restart to install", or "Install automatically"
  // at launch): the closing that restarts the player installs it, no other (update_thread.h).
  bool install_asked = false;
  friend bool operator==(const UpdateState&, const UpdateState&) = default;
};

// A download: the address into the file, in max_seconds at most. The player's is curl; a test gives its own.
using UpdateFetch = std::function<std::expected<void, Refusal>(
    std::string_view url, const std::filesystem::path& file, int max_seconds, const std::stop_token& stop)>;
// The manifest and its signature (the address + ".sig") at once, in max_seconds at most. False when they did
// not both arrive, for whatever reason: the check then fetches them one by one, which tells the errors apart.
// The player's is one curl --parallel (fetch_https_pair); empty: one by one always.
using UpdateFetchPair =
    std::function<bool(std::string_view manifest_url, const std::filesystem::path& manifest,
                       const std::filesystem::path& signature, int max_seconds, const std::stop_token& stop)>;

std::string format_update_state(const UpdateState& state);
std::expected<UpdateState, Refusal> parse_update_state(std::string_view toml_text);
// Forgets the announcement, and the prepared update, of a version already installed (or older, or
// unreadable): after installation, the notice does not come back until the next check, which may take a week.
void forget_installed_announce(UpdateState& state, std::string_view installed);
// The fields of the downloaded file (fetched_*), or of the prepared update (ready_*), emptied.
void forget_fetched(UpdateState& state);
void forget_ready(UpdateState& state);
// "Skip this version": neither offered nor announced any more, and what was downloaded of it is forgotten,
// for the next launch to clean (clean_install_leftovers).
void skip_version(UpdateState& state, const std::string& version);
// Forgets the download and the prepared update of a version newer than latest, the newest the signed
// manifest still announces (or the installed version when it announces nothing newer): a release the
// maintainer withdrew is not installed at the next closing.
void forget_withdrawn(UpdateState& state, std::string_view latest);
// Back to Stable: a pre-release found, downloaded or prepared under Test is no longer offered nor installed.
// The installed version stays, until a newer final one.
void forget_other_channel(UpdateState& state, UpdateChannel channel);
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
                          UpdateChannel channel, bool may_check, std::int64_t now_unix,
                          const std::stop_token& stop);
// "Check now": a check at once, kept in file; the write refusal counts after a successful check.
std::expected<std::string, Refusal> check_updates_now(const std::filesystem::path& file,
                                                      UpdateChannel channel, const std::stop_token& stop);
// The same, with this download (trials). The state lock is only held to read then rewrite the file, never
// during the download: what another task changes there in the meantime stays, the check only carries over its
// own fields.
void check_updates_if_due(const std::filesystem::path& file, UpdateMode mode, UpdateFrequency frequency,
                          bool may_check, std::int64_t now_unix, const std::stop_token& stop,
                          const UpdateFetch& fetch, const UpdateFetchPair& both = {},
                          UpdateChannel channel = UpdateChannel::Stable);
std::expected<std::string, Refusal> check_updates_now(const std::filesystem::path& file,
                                                      const std::stop_token& stop, const UpdateFetch& fetch,
                                                      const UpdateFetchPair& both = {},
                                                      UpdateChannel channel = UpdateChannel::Stable);

// After an attempt without an answer from the server (no network), the next one waits at least this delay,
// not the whole chosen period.
inline constexpr std::int64_t kUpdateRetrySeconds = 3600;

// The last check got no answer from the server (no network): an outage, as far as the player knows.
bool check_unanswered(const UpdateState& state);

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
// A failure worth trying again a moment later, as curl's --retry reads it: a name that does not resolve, a
// timeout, or a server that answers it is busy or broken.
bool curl_transient(int code, int http_status);

// The curl arguments common to fetch_https and query_https (web_query.h): -q first (no .curlrc changes what
// curl does), https only, redirects included, size and duration bounded, then the system's proxy and
// revocation (curl_system_args).
std::vector<std::string> curl_https_args(std::string_view url, std::int64_t max_bytes, int max_seconds);
// The ones a release file adds: resumed where it stopped, given up without a connection in 15 s or under 1
// KB/s for 30 s (a frozen server or network would hold it for the whole of max_seconds, an hour), and bounded
// to 2 MB/s in the background.
std::vector<std::string> curl_package_args(bool background);

// Text curl may receive on its command line. Under Windows, the system's curl.exe reads its command line back
// in the system's ANSI code page, whose best-fit mapping turns U+FF02 into '"' or U+00A5 into '\\': only
// printable ASCII crosses it unchanged, so anything else from outside (a title, an address from an answer) is
// refused or escaped first (json_quoted). An address also refuses the space, the quote and the backslash.
bool curl_command_text(std::string_view text);
bool curl_command_url(std::string_view url);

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
// The manifest and its signature in one curl --parallel: one connection setup instead of two in a row, about
// half the time of the launch check. An older curl without --parallel (before 7.66: Windows 10 never updated)
// answers false, like any failure.
bool fetch_https_pair(std::string_view manifest_url, const std::filesystem::path& manifest,
                      const std::filesystem::path& signature, int max_seconds, const std::stop_token& stop);
// The public keys the player trusts: the active one, then the backup one if it is compiled, minus the revoked
// ones.
std::vector<std::string> update_public_keys(const std::vector<std::string>& revoked);
// The same check, with this download, these public keys (hexadecimal) and this installed version: the
// manifest must be signed by one of them, and no longer holds if its own key is revoked in it.
std::expected<CheckResult, Refusal> check_for_update(const std::stop_token& stop, const UpdateFetch& fetch,
                                                     const std::vector<std::string>& keys,
                                                     std::string_view installed,
                                                     const UpdateFetchPair& both = {},
                                                     UpdateChannel channel = UpdateChannel::Stable);

// The keys a verified manifest revokes, added to kept without duplicates and up to 16 in all: an oversized
// manifest does not make update.toml grow without end.
void keep_revoked_keys(std::vector<std::string>& kept, std::vector<std::string> fresh);

// The check in the background: updates state (attempt, last answer, version seen, revoked keys). Returns the
// message. To be run outside playback.
std::expected<std::string, Refusal> run_update_check(UpdateState& state, const std::stop_token& stop,
                                                     const UpdateFetch& fetch, std::int64_t now_unix,
                                                     const UpdateFetchPair& both = {},
                                                     UpdateChannel channel = UpdateChannel::Stable);

}  // namespace kirari::app::play
