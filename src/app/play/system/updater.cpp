// The update check (interface in updater.h): manifest and signature fetched by curl, Ed25519 signature, key
// revocations. The kept state (update.toml) is in updater_state.cpp.
#include "app/play/system/updater.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stop_token>
#include <system_error>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>  // mkdtemp (macOS: not in <cstdlib>)
#endif

#include "app/play/engines/engine_tools.h"
#include "app/play/i18n/i18n.h"
#include "app/play/system/ed25519.h"
#include "core/ansi_path.h"
#include "core/log.h"
#include "core/process.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

#ifndef KIRARI_RELEASE_REPO
#define KIRARI_RELEASE_REPO "Ta2b/kirari-player"
#endif
#ifndef KIRARI_UPDATE_PUBKEY
#define KIRARI_UPDATE_PUBKEY ""
#endif
#ifndef KIRARI_UPDATE_PUBKEY_BACKUP
#define KIRARI_UPDATE_PUBKEY_BACKUP ""
#endif
#ifndef KIRARI_VERSION
#define KIRARI_VERSION "0.0.0"
#endif

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// --- Download through curl ---

// A new folder, ours alone, for the manifest: mkdtemp (0700, unpredictable name) outside Windows; under
// Windows, the temporary folder is the user's, and a randomly drawn name must not exist. A folder prepared in
// advance (symbolic link that curl -o would follow) is never reused.
std::expected<fs::path, Refusal> private_temp_dir() {
  std::error_code error;
  const fs::path base = fs::temp_directory_path(error);
  if (error)
    return refuse(RefusalCode::FileUnwritable, i18n::tr_format("temporary folder: {}", error.message()));
#if defined(_WIN32)
  std::random_device random;
  for (int attempt = 0; attempt < 8; ++attempt) {
    const fs::path dir = base / std::format("kirari-update-{:08x}{:08x}", random(), random());
    if (fs::create_directory(dir, error)) return dir;
  }
  return refuse(RefusalCode::FileUnwritable, i18n::tr("no free name for a temporary folder"));
#else
  std::string pattern = core::to_utf8(base / "kirari-update-XXXXXX");
  if (mkdtemp(pattern.data()) == nullptr)
    return refuse(RefusalCode::FileUnwritable, i18n::tr_format("temporary folder: {}", std::strerror(errno)));
  return fs::path(pattern);
#endif
}

// The revoked keys kept in update.toml: a compiled key has at most a few.
constexpr std::size_t kMaxRevokedKeys = 16;

// Beyond this, the file read is neither a manifest nor an engine index: curl gives it up.
constexpr std::int64_t kMaxFetchBytes = std::int64_t{1} << 20;

// The system's curl: https only, delay and size bounded. A file missing from the server (HTTP 404) is refused
// as TrackUnavailable, which check_for_update tells apart from an outage.
// A release file (package): no rate bound, its size is checked against the signed manifest's, and a partial
// file is resumed.
// During playback (PackageBackground), the release file is bounded in rate too, so that the disk and the
// network stay the video's.
enum class FetchKind : std::uint8_t { Small, Package, PackageBackground };

// Between the attempts at a release file, as curl's --retry waits: a server or a network that has just failed
// needs a moment.
constexpr std::array kPackageRetryWaits{std::chrono::seconds(1), std::chrono::seconds(2)};

// False when stopped before the end.
bool waited(std::chrono::seconds wait, const std::stop_token& stop) {
  std::mutex mutex;
  std::condition_variable_any wake;
  std::unique_lock lock(mutex);
  wake.wait_for(lock, stop, wait, [] { return false; });
  return !stop.stop_requested();
}

std::expected<void, Refusal> fetch(std::string_view url, const fs::path& file, int max_seconds,
                                   const std::stop_token& stop, std::int64_t max_bytes = kMaxFetchBytes,
                                   FetchKind kind = FetchKind::Small) {
  const auto curl = system_tool("curl");
  if (!curl)
    return refuse(RefusalCode::LibraryUnavailable, i18n::tr("curl not found: cannot check for updates"));
  if (!curl_command_url(url))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("{}: {}", i18n::tr("download"), i18n::tr("address refused")));
  // A manifest or an index fits in a few KB. Under Windows, the proxy and revocation checked on a best-effort
  // basis, like the engines.
  std::vector<std::string> args = curl_https_args(url, max_bytes, max_seconds);
  // --max-filesize does not cut a chunked body: for the small files, the bounded rate limits what an endless
  // stream writes before the size check. --max-time bounds each attempt and restarts at each retry:
  // --retry-max-time stops the retries once max_seconds have passed, an attempt already started can still
  // last max_seconds. At most 2 × max_seconds in all, under the process's timeout: curl is no longer killed
  // in the middle of its own retries.
  if (kind == FetchKind::Small) {
    args.insert(args.end(),
                {"--retry", "2", "--retry-max-time", std::to_string(max_seconds), "--limit-rate", "1M"});
  } else {
    // A release file of 200 MB would take minutes at 1 MB/s. GitHub sends its length, which --max-filesize
    // refuses before the transfer when it is larger than the manifest's.
    for (std::string& arg : curl_package_args(kind == FetchKind::PackageBackground))
      args.push_back(std::move(arg));
  }
  // The file is written by its name alone, in curl's working folder: under Windows, a user folder outside the
  // ANSI code page is not read back by curl, an ASCII name always is. A name that is not ASCII keeps the full
  // path.
  const std::string name = core::to_utf8(file.filename());
  const bool relative = !file.parent_path().empty() && std::ranges::all_of(name, [](char c) {
    return static_cast<unsigned char>(c) < 0x80;
  });
  for (std::string arg : {std::string("--write-out"), std::string(kCurlStatusFormat), std::string("-o"),
                          relative ? name : core::ansi_safe_path(file), std::string(url)})
    args.push_back(std::move(arg));
  core::ProcessSpec spec{.program = *curl,
                         .args = std::move(args),
                         .timeout = std::chrono::seconds((2 * max_seconds) + 10),
                         .working_dir = relative ? file.parent_path() : fs::path()};
  int status = 0;
  const auto run = [&] {
    status = 0;
    return core::run_process(
        spec,
        [&](std::string_view line) {
          if (const auto read = curl_status_line(line)) status = *read;
        },
        stop);
  };
  auto exit = run();
  // A release file is tried again here: curl's own --retry removes what the failed attempt wrote, 200 MB at
  // worst, where a new curl resumes it.
  if (kind != FetchKind::Small)
    for (const std::chrono::seconds wait : kPackageRetryWaits) {
      if (!exit || exit->kind != core::ExitKind::Exited ||
          !curl_transient(static_cast<int>(exit->code), status))
        break;
      if (!waited(wait, stop)) return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
      exit = run();
    }
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == core::ExitKind::Cancelled)
    return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
  if (exit->kind != core::ExitKind::Exited)
    return refuse(RefusalCode::DecodeFailed,
                  std::format("{}: {}", i18n::tr("download"), core::describe(*exit)));
  if (exit->code != 0) return std::unexpected(curl_failure(static_cast<int>(exit->code), status));
  // --max-filesize does not cut a body without Content-Length (chunked transfer): the size is checked here,
  // before reading it loads the file into memory.
  std::error_code size_error;
  const auto written = fs::file_size(file, size_error);
  if (!size_error && written > static_cast<std::uintmax_t>(max_bytes)) {
    std::error_code ignored;
    fs::remove(file, ignored);
    return refuse(RefusalCode::DecodeFailed,
                  std::format("{}: {}", i18n::tr("download"), i18n::tr("the file is larger than expected")));
  }
  return {};
}

}  // namespace

// --- Addresses, keys and curl errors ---

bool curl_transient(int code, int http_status) {
  constexpr std::array kNetwork{5, 6, 28};  // proxy or host not resolved, timeout
  if (std::ranges::contains(kNetwork, code)) return true;
  return code == 22 && (http_status == 408 || http_status == 429 || http_status >= 500);
}

std::string_view release_repo() {
  return KIRARI_RELEASE_REPO;
}

std::string download_page_url(std::string_view notes_url, std::string_view repo) {
  const std::string prefix = std::format("https://github.com/{}/", repo);
  // Without "..", nor any "%" escape (a browser reads "%2e%2e" as ".."): a path going up would leave the
  // releases repository.
  if (!repo.empty() && notes_url.starts_with(prefix) && notes_url.size() > prefix.size() &&
      !notes_url.contains("..") && !notes_url.contains('%') && curl_command_url(notes_url))
    return std::string(notes_url);
  return releases_page(repo);
}

std::vector<std::string> update_public_keys(const std::vector<std::string>& revoked) {
  // In lowercase, like the keys a manifest revokes: a key compiled in uppercase would otherwise not be found
  // in the revoked list, and its revocation would have no effect.
  const auto is_revoked = [&](const std::string& key) {
    return std::ranges::any_of(revoked,
                               [&](const std::string& other) { return core::ascii_lower(other) == key; });
  };
  std::vector<std::string> keys;
  for (const std::string_view compiled :
       {std::string_view(KIRARI_UPDATE_PUBKEY), std::string_view(KIRARI_UPDATE_PUBKEY_BACKUP)}) {
    if (compiled.empty()) continue;
    std::string key = core::ascii_lower(compiled);
    if (!is_revoked(key)) keys.push_back(std::move(key));
  }
  return keys;
}

bool curl_command_text(std::string_view text) {
  return std::ranges::all_of(text, [](char c) { return c >= 0x20 && c <= 0x7E; });
}

bool curl_command_url(std::string_view url) {
  return !url.empty() && curl_command_text(url) && url.find_first_of(" \"\\") == std::string_view::npos;
}

std::vector<std::string> curl_package_args(bool background) {
  std::vector<std::string> args{"--continue-at", "-",    "--connect-timeout", "15",
                                "--speed-limit", "1024", "--speed-time",      "30"};
  if (background) args.insert(args.end(), {"--limit-rate", "2M"});
  return args;
}

std::vector<std::string> curl_https_args(std::string_view url, std::int64_t max_bytes, int max_seconds) {
  // --globoff: without it, curl reads the [ ] of an address as a pattern and refuses it (code 3), like
  // AnimeThemes' (filter[has]=…).
  std::vector<std::string> args{"-q",
                                "--globoff",
                                "-fsSL",
                                "--proto",
                                "=https",
                                "--proto-redir",
                                "=https",
                                "--max-filesize",
                                std::to_string(max_bytes),
                                "--max-time",
                                std::to_string(max_seconds)};
  for (std::string& arg : curl_system_args(url)) args.push_back(std::move(arg));
  return args;
}

std::expected<void, Refusal> fetch_https(std::string_view url, const fs::path& file, int max_seconds,
                                         const std::stop_token& stop) {
  return fetch(url, file, max_seconds, stop);
}

std::expected<void, Refusal> fetch_https_package(std::string_view url, const fs::path& file,
                                                 std::int64_t max_bytes, int max_seconds, bool background,
                                                 const std::stop_token& stop) {
  return fetch(url, file, max_seconds, stop, max_bytes,
               background ? FetchKind::PackageBackground : FetchKind::Package);
}

std::expected<void, Refusal> fetch_https_up_to(std::string_view url, const fs::path& file,
                                               std::int64_t max_bytes, int max_seconds,
                                               const std::stop_token& stop) {
  return fetch(url, file, max_seconds, stop, max_bytes);
}

bool fetch_https_pair(std::string_view manifest_url, const fs::path& manifest, const fs::path& signature,
                      int max_seconds, const std::stop_token& stop) {
  const auto curl = system_tool("curl");
  // Both written by their names alone in their folder, as fetch does: an ASCII name always reads back.
  const auto ascii = [](const fs::path& file) {
    return std::ranges::all_of(core::to_utf8(file.filename()),
                               [](char c) { return static_cast<unsigned char>(c) < 0x80; });
  };
  if (!curl || !curl_command_url(manifest_url) || manifest.parent_path() != signature.parent_path() ||
      manifest.parent_path().empty() || !ascii(manifest) || !ascii(signature))
    return false;
  const std::string signature_url = std::format("{}.sig", manifest_url);
  std::vector<std::string> args = curl_https_args(manifest_url, kMaxFetchBytes, max_seconds);
  for (std::string arg : {std::string("--limit-rate"), std::string("1M"), std::string("--parallel"),
                          std::string("-o"), core::to_utf8(manifest.filename()), std::string(manifest_url),
                          std::string("-o"), core::to_utf8(signature.filename()), signature_url})
    args.push_back(std::move(arg));
  const core::ProcessSpec spec{.program = *curl,
                               .args = std::move(args),
                               .timeout = std::chrono::seconds(max_seconds + 10),
                               .working_dir = manifest.parent_path()};
  const auto exit = core::run_process(spec, [](std::string_view) {}, stop);
  if (!exit || exit->kind != core::ExitKind::Exited || exit->code != 0) return false;
  // --max-filesize does not cut a chunked body: the sizes are checked here, as fetch does.
  return std::ranges::all_of(std::array{manifest, signature}, [](const fs::path& file) {
    std::error_code error;
    const auto written = fs::file_size(file, error);
    return !error && written <= static_cast<std::uintmax_t>(kMaxFetchBytes);
  });
}

std::string_view installed_version() {
  return KIRARI_VERSION;
}

std::string manifest_url(std::string_view repo, UpdateChannel channel) {
  if (channel == UpdateChannel::Test)
    return std::format("https://github.com/{}/releases/download/{}/manifest.toml", repo, kTestChannelTag);
  return std::format("https://github.com/{}/releases/latest/download/manifest.toml", repo);
}

std::string releases_page(std::string_view repo) {
  return std::format("https://github.com/{}/releases/latest", repo);
}

std::optional<int> curl_status_line(std::string_view line) {
  constexpr std::string_view kTag = "kirari-http ";
  if (!line.starts_with(kTag)) return std::nullopt;
  line.remove_prefix(kTag.size());
  int status = 0;
  const auto [end, error] = std::from_chars(line.data(), line.data() + line.size(), status);
  if (error != std::errc{} || end != line.data() + line.size() || status < 0 || status >= 600)
    return std::nullopt;
  return status;
}

Refusal curl_failure(int code, int http_status) {
  const std::string what = i18n::tr("download");
  const auto failed = [&](RefusalCode refusal, std::string text) {
    return Refusal{refusal, std::format("{}: {}", what, text)};
  };
  switch (code) {
    case 22: {
      const int status = http_status;
      if (status == 404)
        return failed(RefusalCode::TrackUnavailable, i18n::tr("file not found on the server"));
      if (status != 0)
        return failed(RefusalCode::DecodeFailed,
                      i18n::tr_format("the server refused the download (HTTP {})", status));
      return failed(RefusalCode::DecodeFailed, i18n::tr("the server refused the download"));
    }
    case 5:
    case 6:
      return failed(RefusalCode::DecodeFailed, i18n::tr("no Internet connection (server name not found)"));
    case 7:
      return failed(RefusalCode::DecodeFailed, i18n::tr("the update server cannot be reached"));
    case 28:
      return failed(RefusalCode::DecodeFailed, i18n::tr("the update server took too long to answer"));
    case 35:
    case 51:
    case 58:
    case 60:
    case 77:
      return failed(RefusalCode::DecodeFailed, i18n::tr("secure connection failed (certificate or proxy)"));
    case 23:
      return failed(RefusalCode::FileUnwritable, i18n::tr("cannot write the downloaded file"));
    case 33:  // the server, or a proxy, does not resume a partial file (fetch_package starts it again)
      return failed(RefusalCode::SeekFailed, i18n::tr_format("download failed (curl code {})", code));
    default:
      return failed(RefusalCode::DecodeFailed, i18n::tr_format("download failed (curl code {})", code));
  }
}

// --- Manifest verification ---

namespace {

// The revocations a manifest signed by keys[signer] can carry: a key only revokes those that precede it in
// the list (the active one, then the backup key). A key that holds the active one cannot therefore revoke the
// backup key, the only remedy for its theft; the backup key can revoke the active one. A key the player does
// not know is ignored: it signs nothing here, and keeping it would disable updates for a future version that
// compiles it.
std::vector<std::string> allowed_revocations(const std::vector<std::string>& keys, std::size_t signer,
                                             const std::vector<std::string>& wanted) {
  std::vector<std::string> allowed;
  for (const std::string& key : wanted) {
    const auto known = std::ranges::find(keys, key);
    if (known == keys.end() || static_cast<std::size_t>(known - keys.begin()) >= signer) continue;
    allowed.push_back(key);
  }
  return allowed;
}

// The key of keys that signed dir's manifest.toml with manifest.toml.sig, keys.end() for none; text: the
// manifest read. Unreadable, a file reads as empty: the signature then refuses it like any wrong manifest.
std::vector<std::string>::const_iterator verified_signer(const fs::path& dir,
                                                         const std::vector<std::string>& keys,
                                                         std::string& text) {
  text = core::read_text_file(dir / "manifest.toml").value_or(std::string{});
  const std::string signature(
      core::trim(core::read_text_file(dir / "manifest.toml.sig").value_or(std::string{})));
  return std::ranges::find_if(
      keys, [&](const std::string& key) { return ed25519_verify_hex(key, text, signature); });
}

}  // namespace

std::expected<CheckResult, Refusal> check_for_update(const std::stop_token& stop, const UpdateFetch& fetch,
                                                     const std::vector<std::string>& keys,
                                                     std::string_view installed, const UpdateFetchPair& both,
                                                     UpdateChannel channel) {
  if (keys.empty())
    return refuse(RefusalCode::LibraryUnavailable,
                  i18n::tr("this package has no signing key: updates cannot be verified"));
  const auto made = private_temp_dir();
  if (!made) return std::unexpected(made.error());
  const fs::path& dir = *made;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ignored;
      fs::remove_all(dir, ignored);
    }
  } cleanup{dir};
  const std::string url = manifest_url(release_repo(), channel);
  // The manifest and its signature are fetched in two requests: if the release changes between the two
  // (manifest from the old one, signature from the new one), the signature is wrong. A second attempt redoes
  // both. A missing signature (404) reads as a wrong signature.
  std::string manifest_text;
  auto signer = keys.end();
  for (int attempt = 0; attempt < 2 && signer == keys.end(); ++attempt) {
    if (attempt == 0 && both && both(url, dir / "manifest.toml", dir / "manifest.toml.sig", 30, stop)) {
      signer = verified_signer(dir, keys, manifest_text);
      continue;
    }
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
    if (auto got = fetch(url, dir / "manifest.toml", 30, stop); !got) {
      // The latest release without a manifest: the release CI always attaches one, its absence is never "up
      // to date", it is reported.
      if (got.error().code == RefusalCode::TrackUnavailable)
        return refuse(RefusalCode::TrackUnavailable,
                      i18n::tr("the latest release has no update manifest: check the releases page"));
      return std::unexpected(got.error());
    }
    const auto sig = fetch(url + ".sig", dir / "manifest.toml.sig", 30, stop);
    if (!sig && sig.error().code != RefusalCode::TrackUnavailable) return std::unexpected(sig.error());
    if (!sig) continue;
    signer = verified_signer(dir, keys, manifest_text);
  }
  if (signer == keys.end())
    return refuse(RefusalCode::HashMismatch, i18n::tr("the manifest signature is wrong: update ignored"));
  auto manifest = core::parse_update_manifest(manifest_text);
  if (!manifest) {
    // core's detail is technical, for the log; the screen says it in the chosen language.
    log_channel("app")->info("update manifest: {}",  // i18n-ok: log
                             manifest.error().detail);
    return refuse(manifest.error().code, i18n::tr("the update manifest is unreadable or incomplete"));
  }
  if (std::ranges::find(manifest->revoked_keys, *signer) != manifest->revoked_keys.end())
    return refuse(RefusalCode::HashMismatch, i18n::tr("the manifest signature is wrong: update ignored"));
  if (core::manifest_expired(*manifest,
                             std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now())))
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update manifest has expired: update ignored"));
  CheckResult result;
  result.revoked_keys =
      allowed_revocations(keys, static_cast<std::size_t>(signer - keys.begin()), manifest->revoked_keys);
  const auto order = core::compare_versions(manifest->version, installed);
  if (order && *order > 0) {
    result.message = i18n::tr_format("{} is available", manifest->version);
    // A page outside the releases repository is not kept: the button falls back to the releases page.
    if (download_page_url(manifest->notes_url, release_repo()) != manifest->notes_url)
      manifest->notes_url.clear();
    result.newer = std::move(*manifest);
  } else {
    result.message = i18n::tr("The player is up to date");
  }
  return result;
}

void keep_revoked_keys(std::vector<std::string>& kept, std::vector<std::string> fresh) {
  for (std::string& key : fresh)
    if (kept.size() < kMaxRevokedKeys && std::ranges::find(kept, key) == kept.end())
      kept.push_back(std::move(key));
}

std::expected<std::string, Refusal> run_update_check(UpdateState& state, const std::stop_token& stop,
                                                     const UpdateFetch& fetch, std::int64_t now_unix,
                                                     const UpdateFetchPair& both, UpdateChannel channel) {
  state.last_attempt_unix = now_unix;
  auto checked = check_for_update(stop, fetch, update_public_keys(state.revoked_keys), installed_version(),
                                  both, channel);
  // The check counts when the server has answered and we have read it: a verified manifest (even refused
  // afterwards: expired, unreadable), or a release without a manifest (404). Without an answer, or cut off
  // before the signature (no network, cancellation at closing, wrong signature), only the attempt is noted
  // and a new attempt comes after an hour.
  const bool answered = checked || checked.error().code == RefusalCode::TrackUnavailable ||
                        checked.error().code == RefusalCode::FieldOutOfRange ||
                        checked.error().code == RefusalCode::FieldMissing ||
                        checked.error().code == RefusalCode::FileUnreadable;
  if (answered) state.last_check_unix = now_unix;
  if (answered) {
    // A key this binary does not compile keeps nothing: an update.toml that keeps one gets rid of it.
    const std::vector<std::string> compiled = update_public_keys({});
    std::erase_if(state.revoked_keys, [&](const std::string& key) {
      return std::ranges::find(compiled, core::ascii_lower(key)) == compiled.end();
    });
  }
  if (checked) keep_revoked_keys(state.revoked_keys, std::move(checked->revoked_keys));
  if (!checked) {
    state.last_error = checked.error().detail;
    return std::unexpected(checked.error());
  }
  state.last_error.clear();
  if (!checked->newer) {
    // A release withdrawn by the maintainer: what was downloaded or prepared for it is not installed at the
    // next closing either (the folders go with the leftovers, clean_install_leftovers).
    state.latest_version.clear();
    state.notes_url.clear();
    forget_withdrawn(state, installed_version());
    return checked->message;
  }
  state.latest_version = checked->newer->version;
  state.notes_url = checked->newer->notes_url;
  forget_withdrawn(state, state.latest_version);
  return checked->message;
}

}  // namespace kirari::app::play
