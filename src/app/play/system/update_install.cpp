// Downloading, preparing and installing a player update (interface in update_install.h).
#include "app/play/system/update_install.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include "app/play/engines/engine_tools.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/relaunch_args.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/system/update_outcome.h"
#include "app/play/system/update_record.h"
#include "app/play/system/update_selftest.h"
#include "app/play/system/update_swap.h"
#include "core/ansi_path.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/process.h"
#include "core/sha256.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "onnx/key_lock.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// A release file of the player weighs about 200 MB: beyond 2 GB, the manifest is not believed.
constexpr std::int64_t kMaxPackageBytes = std::int64_t{2} << 30;
// One hour for each attempt: 200 MB at 1 Mbit/s still pass. A cut download is resumed.
constexpr int kPackageSeconds = 3600;
// An unpacked archive takes about three times its download (the models are already compressed).
constexpr std::int64_t kUnpackedRatio = 3;

bool simple_name(std::string_view name) {
  return !name.empty() && name.size() <= 128 && name.front() != '.' && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '-' || c == '_' || c == '+';
  });
}

// Can the user write here? A file created then removed: access rights alone do not tell a read-only mount.
bool writable(const fs::path& folder) {
  if (folder.empty()) return false;
  const fs::path probe = folder / ".kirari-write-test";
  std::error_code error;
  {
    std::ofstream out(probe, std::ios::binary | std::ios::trunc);
    if (!out) return false;
  }
  fs::remove(probe, error);
  return true;
}

// Is path inside folder (and not folder itself)?
bool inside(const fs::path& path, const fs::path& folder) {
  const fs::path relative = path.lexically_normal().lexically_relative(folder.lexically_normal());
  return !relative.empty() && relative != "." && *relative.begin() != "..";
}

// The new image beside the old one, named after its version: a newer version prepared while another waits
// does not overwrite the one update.toml names.
fs::path copied_appimage(const fs::path& appimage, std::string_view version) {
  return appimage.parent_path() /
         std::format(".{}.{}.kirari-new", core::to_utf8(appimage.filename()), version);
}

bool is_copied_appimage(const fs::path& path, const fs::path& appimage) {
  const std::string name = core::to_utf8(path.filename());
  return path.parent_path() == appimage.parent_path() &&
         name.starts_with(std::format(".{}.", core::to_utf8(appimage.filename()))) &&
         (name.ends_with(".kirari-new") || name.ends_with(".kirari-part"));
}

fs::path unpack_folder(const fs::path& folder) {
  return folder / std::string(kUnpackFolder);
}

// The system's tar: GNU tar reads the .tar.gz, Windows' bsdtar (Windows 10 1803 and later) the .zip.
std::expected<void, Refusal> system_unpack(const fs::path& archive, const fs::path& into,
                                           const std::stop_token& stop) {
  const auto tar = system_tool("tar");
  if (!tar)
    return refuse(RefusalCode::LibraryUnavailable, i18n::tr("tar not found: cannot unpack the update"));
  std::string last_line;
#ifdef _WIN32
  // tar.exe reads its arguments in the system's ANSI code page, and a volume without short names leaves a
  // path outside it as it is (a Japanese folder name, a Polish profile on a Western code page): tar runs in
  // into, given as the working folder (a wide path), and reads the archive through an ASCII name beside it, a
  // hard link, when the volume allows one.
  const fs::path link = into.parent_path() / std::format("{}.archive", core::to_utf8(into.filename()));
  std::error_code linked;
  fs::remove(link, linked);
  fs::create_hard_link(archive, link, linked);
  const std::string source =
      linked ? core::ansi_safe_path(archive) : std::format("../{}", core::to_utf8(link.filename()));
  core::ProcessSpec spec{
      .program = *tar, .args = {"-xf", source}, .timeout = std::chrono::minutes(10), .working_dir = into};
#else
  core::ProcessSpec spec{.program = *tar,
                         .args = {"-xf", core::ansi_safe_path(archive), "-C", core::ansi_safe_path(into)},
                         .timeout = std::chrono::minutes(10)};
#endif
  auto exit = core::run_process(spec, [&](std::string_view line) { last_line = line; }, stop);
#ifdef _WIN32
  if (!linked) fs::remove(link, linked);
#endif
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == core::ExitKind::Cancelled)
    return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
  if (exit->kind != core::ExitKind::Exited || exit->code != 0)
    return refuse(RefusalCode::IoFailed, std::format("{}: {} {}", i18n::tr("cannot unpack the update"),
                                                     core::describe(*exit), last_line));
  return {};
}

// tar does not flush what it writes: a power cut after the swap could leave empty files (ext4, btrfs, NTFS,
// which only journals metadata) although the renames and the trial are on disk, and the trial is driven by
// the new kirari.exe itself. Linux: only the player's file system is flushed, not a slow USB disk or a
// network share elsewhere. Windows has no syncfs: each extracted file, FlushFileBuffers through sync_file
// (retried while Defender scans it).
void sync_unpacked(const fs::path& into) {
#ifdef __linux__
  const int folder = ::open(into.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (folder < 0) return;
  ::syncfs(folder);
  ::close(folder);
#elif defined(_WIN32)
  std::error_code error;
  for (fs::recursive_directory_iterator it(into, error), end; !error && it != end; it.increment(error)) {
    std::error_code kind;
    if (!it->is_regular_file(kind)) continue;
    if (const std::error_code synced = core::sync_file_retrying(it->path(), core::kLargeFilePatience))
      log_channel("app")->warn("update: {} not flushed to disk ({})", core::to_utf8(it->path().filename()),
                               synced.message());
  }
#else
  static_cast<void>(into);
#endif
}

// The archives hold one folder (kirari-linux-x64/, kirari/): the player's files are in it.
fs::path archive_root(const fs::path& unpacked) {
  std::error_code error;
  fs::path only;
  int count = 0;
  for (fs::directory_iterator it(unpacked, error), end; !error && it != end; it.increment(error)) {
    ++count;
    only = it->path();
  }
  if (count == 1 && fs::is_directory(fs::symlink_status(only, error))) return only;
  return unpacked;
}

// Every file the prepared package lists (kirari-files.txt), and the list itself, which every archive holds: a
// tree cut short is never swapped in.
bool prepared_complete(const fs::path& root) {
  std::error_code error;
  if (!fs::is_regular_file(root / std::string(kExecutableName), error)) return false;
  const auto list = core::read_text_file(root / "kirari-files.txt");
  if (!list) return false;
  for (std::string_view line : core::split(*list, '\n')) {
    const std::string_view name = core::trim(line);
    if (!name.empty() && !fs::exists(fs::symlink_status(root / core::path_from_utf8(name), error)))
      return false;
  }
  return true;
}

// One download, preparation or cleaning at a time in the process: the updates thread and "Check now".
std::mutex& install_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::mutex& progress_mutex() {
  static std::mutex mutex;
  return mutex;
}

struct Progress {
  std::string version;
  fs::path part;
  std::int64_t total = 0;
};

std::optional<Progress>& progress_slot() {
  static std::optional<Progress> slot;
  return slot;
}

void set_progress(std::optional<Progress> progress) {
  const std::scoped_lock lock(progress_mutex());
  progress_slot() = std::move(progress);
}

// Downloaded, prepared or not: "Restart to install" prepares what is left and installs it.
std::string ready_message(std::string_view version) {
  return i18n::tr_format("Kirari {} is downloaded. Click Restart to install.", version);
}

}  // namespace

// --- Shared by the update's files ---

bool folder_kind(InstallKind kind) {
  return kind == InstallKind::LinuxArchive || kind == InstallKind::WindowsZip ||
         kind == InstallKind::WindowsSetup;
}

void remove_quietly(const fs::path& path) {
  std::error_code ignored;
  fs::remove_all(path, ignored);
}

std::unexpected<Refusal> io_refusal(std::string_view what, const fs::path& path,
                                    const std::error_code& error) {
  return refuse(RefusalCode::IoFailed, std::format("{} {}: {}", what, core::to_utf8(path), error.message()));
}

// --- Where this copy lives ---

InstallPlace install_place(const InstallFacts& facts) {
  if (!facts.windows && !facts.appimage.empty()) {
    if (!facts.appimage_folder_writable) return {};
    return {.kind = InstallKind::AppImage, .target = core::path_from_utf8(facts.appimage)};
  }
  // Without the marker: a distribution package, Flatpak, a build tree. Nothing the player may replace.
  if (!facts.folder_writable) return {};
  if (facts.windows && facts.marker == "windows-x64")
    return {.kind = facts.uninstaller ? InstallKind::WindowsSetup : InstallKind::WindowsZip,
            .target = facts.folder};
  if (!facts.windows && facts.marker == "linux-x64")
    return {.kind = InstallKind::LinuxArchive, .target = facts.folder};
  return {};
}

InstallPlace find_install_place(const fs::path& executable) {
  InstallFacts facts{.folder = executable.parent_path(), .appimage = appimage_launcher()};
#ifdef _WIN32
  facts.windows = true;
#endif
  std::error_code error;
  if (!facts.appimage.empty()) {
    facts.appimage_folder_writable = writable(core::path_from_utf8(facts.appimage).parent_path());
    return install_place(facts);
  }
  if (const auto marker = core::read_text_file(facts.folder / std::string(kPackageMarker))) {
    facts.marker = std::string(core::trim(marker->substr(0, marker->find('\n'))));
  } else {
    return {};
  }
  facts.uninstaller = fs::is_regular_file(facts.folder / "unins000.exe", error);
  facts.folder_writable = writable(facts.folder);
  return install_place(facts);
}

InstallPlace launch_install_place(const fs::path& executable) {
  static std::mutex mutex;
  static std::optional<std::pair<fs::path, InstallPlace>> found;
  const std::scoped_lock lock(mutex);
  if (!found || found->first != executable) found.emplace(executable, find_install_place(executable));
  return found->second;
}

std::string_view package_section(InstallKind kind) {
  switch (kind) {
    case InstallKind::AppImage:
      return "linux-appimage";
    case InstallKind::LinuxArchive:
      return "linux-x64";
    case InstallKind::WindowsZip:
    case InstallKind::WindowsSetup:
      return "windows-x64";
    case InstallKind::Elsewhere:
      break;
  }
  return {};
}

bool package_url_allowed(std::string_view url, std::string_view repo) {
  const std::string prefix = std::format("https://github.com/{}/releases/download/", repo);
  if (repo.empty() || !url.starts_with(prefix)) return false;
  url.remove_prefix(prefix.size());
  const std::size_t slash = url.find('/');
  if (slash == std::string_view::npos) return false;
  const std::string_view tag = url.substr(0, slash);
  return simple_name(tag) && simple_name(url.substr(slash + 1));
}

fs::path installed_executable(const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage) return place.target;
  return place.target / std::string(kExecutableName);
}

fs::path update_downloads(const fs::path& app_data) {
  return local_data(app_data) / "update-downloads";
}

std::expected<onnx::KeyLock, Refusal> lock_install(const fs::path& app_data, bool wait) {
  return onnx::KeyLock::acquire(app_data / "update-install.lock", {},
                                wait ? onnx::LockWait::Block : onnx::LockWait::TryOnly, kInstallLockWait);
}

std::optional<DownloadProgress> download_progress() {
  const std::scoped_lock lock(progress_mutex());
  const std::optional<Progress>& slot = progress_slot();
  if (!slot) return std::nullopt;
  std::error_code error;
  const auto done = fs::file_size(slot->part, error);
  return DownloadProgress{
      .version = slot->version, .done = error ? 0 : static_cast<std::int64_t>(done), .total = slot->total};
}

std::int64_t retry_delay_seconds(int failures) {
  constexpr std::int64_t kHour = 3600;
  if (failures <= 1) return kHour;
  if (failures == 2) return 4 * kHour;
  return 24 * kHour;
}

// --- Download and preparation ---

std::expected<fs::path, Refusal> fetch_package(const core::UpdatePackage& package, std::string_view version,
                                               const fs::path& downloads, const PackageFetch& fetch,
                                               bool background, const std::stop_token& stop) {
  if (package.size <= 0 || package.size > kMaxPackageBytes)
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update file has an unexpected size"));
  const std::string name(package.url.substr(package.url.rfind('/') + 1));
  if (!simple_name(name) || !simple_name(version))
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update file has an unexpected name"));
  // One folder per version: a .part of another version is never resumed with these bytes.
  const fs::path folder = downloads / std::string(version);
  std::error_code error;
  fs::create_directories(folder, error);
  if (error) return io_refusal(i18n::tr("cannot write"), folder, error);
  fs::path file = folder / name;
  fs::path part = file;
  part += ".part";
  if (fs::is_regular_file(file, error)) fs::rename(file, part, error);
  std::int64_t have =
      fs::is_regular_file(part, error) ? static_cast<std::int64_t>(fs::file_size(part, error)) : 0;
  if (have > package.size) {
    remove_quietly(part);
    have = 0;
  }
  if (have != package.size) {
    if (auto lacking = core::lacking_space(folder, static_cast<std::uintmax_t>(package.size - have)))
      return std::unexpected(std::move(*lacking));
    set_progress(Progress{.version = std::string(version), .part = part, .total = package.size});
    auto got = fetch(package.url, part, package.size, kPackageSeconds, background, stop);
    if (!got && got.error().code == RefusalCode::SeekFailed) {
      // Behind a proxy that ignores Range, the same partial file would be refused at each attempt.
      remove_quietly(part);
      got = fetch(package.url, part, package.size, kPackageSeconds, background, stop);
    }
    set_progress(std::nullopt);
    if (!got) return std::unexpected(got.error());
  }
  const auto size = static_cast<std::int64_t>(fs::file_size(part, error));
  if (error || size != package.size) {
    remove_quietly(part);
    return refuse(RefusalCode::HashMismatch,
                  i18n::tr("the downloaded update does not have the expected size"));
  }
  const auto hash = core::sha256_file(part);
  if (!hash) return std::unexpected(hash.error());
  if (*hash != package.sha256) {
    remove_quietly(part);
    return refuse(RefusalCode::HashMismatch,
                  i18n::tr("the downloaded update does not match the signed manifest"));
  }
  error = core::rename_retrying(part, file, core::kLargeFilePatience);
  if (error) return io_refusal(i18n::tr("cannot write"), file, error);
  return file;
}

namespace {

// The new .AppImage beside the old one, on its volume: the swap at closing is a rename. Copied under a
// temporary name first: a copy cut halfway is never the one update.toml names.
std::expected<PreparedUpdate, Refusal> prepare_appimage(const fs::path& file, std::string_view sha256,
                                                        std::string_view version, const fs::path& appimage) {
  const fs::path copy = copied_appimage(appimage, version);
  fs::path partial = copy;
  partial.replace_extension(".kirari-part");
  std::error_code error;
  if (auto lacking = core::lacking_space(appimage.parent_path(), fs::file_size(file, error)))
    return std::unexpected(std::move(*lacking));
  fs::copy_file(file, partial, fs::copy_options::overwrite_existing, error);
  if (!error)
    fs::permissions(partial,
                    fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    error);
  if (!error) error = core::sync_file(partial);
  if (!error) fs::rename(partial, copy, error);
  if (error) {
    remove_quietly(partial);
    return io_refusal(i18n::tr("cannot write"), copy, error);
  }
  remove_quietly(file);
  return PreparedUpdate{.path = copy, .sha256 = std::string(sha256)};
}

// The archive unpacked into <folder>/.kirari-update/<version>.part, renamed to <version> once complete; its
// root must hold the player.
std::expected<PreparedUpdate, Refusal> prepare_archive(const fs::path& file, std::string_view version,
                                                       const fs::path& folder, const Unpack& unpack,
                                                       const std::stop_token& stop) {
  const fs::path done = unpack_folder(folder) / std::string(version);
  const fs::path into = unpack_folder(folder) / std::format("{}.part", version);
  remove_quietly(into);
  remove_quietly(done);
  std::error_code error;
  fs::create_directories(into, error);
  if (error) return io_refusal(i18n::tr("cannot write"), into, error);
  if (auto lacking =
          core::lacking_space(into, fs::file_size(file, error) * static_cast<std::uintmax_t>(kUnpackedRatio)))
    return std::unexpected(std::move(*lacking));
  if (auto unpacked = unpack(file, into, stop); !unpacked) {
    remove_quietly(into);
    return std::unexpected(unpacked.error());
  }
  sync_unpacked(into);
  error = core::rename_retrying(into, done, core::kLargeFilePatience);
  if (error) {
    remove_quietly(into);
    return io_refusal(i18n::tr("cannot write"), done, error);
  }
  const fs::path root = archive_root(done);
  if (!prepared_complete(root)) {
    remove_quietly(done);
    return refuse(RefusalCode::IoFailed, i18n::tr("the update archive does not hold the player"));
  }
  remove_quietly(file);
  return PreparedUpdate{.path = root};
}

}  // namespace

std::expected<PreparedUpdate, Refusal> prepare_package(const fs::path& file, std::string_view sha256,
                                                       std::string_view version, const InstallPlace& place,
                                                       const Unpack& unpack, const std::stop_token& stop) {
  if (!simple_name(version))
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update file has an unexpected name"));
  if (place.kind == InstallKind::AppImage) return prepare_appimage(file, sha256, version, place.target);
  if (folder_kind(place.kind)) return prepare_archive(file, version, place.target, unpack, stop);
  return refuse(RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself"));
}

std::optional<Refusal> lacking_install_space(const core::UpdatePackage& package, const InstallPlace& place) {
  const auto size = static_cast<std::uintmax_t>(package.size);
  if (place.kind == InstallKind::AppImage) return core::lacking_space(place.target.parent_path(), size);
  return core::lacking_space(place.target, size * static_cast<std::uintmax_t>(kUnpackedRatio));
}

namespace {

// Told at the next video, not only in the page's last error: the old version would reopen without a word.
void say_not_installed(const fs::path& state_file, const std::string& version, const Refusal& why) {
  std::ignore = change_update_state(state_file, [&](UpdateState& s) {
    s.last_error = why.detail;
    s.notice = kept_outcome(UpdateOutcome::NotInstalled, version);
  });
}

// The failure of one round for this version: the next waits longer.
void note_failure(const fs::path& state_file, const std::string& version, const Refusal& why) {
  if (why.code == RefusalCode::Cancelled) return;
  std::ignore = change_update_state(state_file, [&](UpdateState& s) {
    if (s.attempt_version != version) {
      s.attempt_version = version;
      s.attempt_failures = 0;
    }
    ++s.attempt_failures;
    s.retry_after_unix = core::unix_now_s() + retry_delay_seconds(s.attempt_failures);
    s.last_error = why.detail;
  });
}

// The downloaded file, if update.toml names one for this version and this copy, and it is still there.
std::optional<fs::path> fetched_file(const UpdateState& state, std::string_view version,
                                     const InstallPlace& place) {
  if (state.fetched_version != version || state.fetched_path.empty() || state.fetched_sha256.empty() ||
      state.fetched_section != package_section(place.kind))
    return std::nullopt;
  fs::path file = core::path_from_utf8(state.fetched_path);
  std::error_code error;
  if (!fs::is_regular_file(file, error)) return std::nullopt;
  return file;
}

// The same, hashed again before it is prepared: a file that changed since its download is removed and
// forgotten. One that cannot be read this time (held by an antivirus or an indexer) is kept for a later
// round, as fetch_package keeps it.
std::expected<std::optional<fs::path>, Refusal> fetched_checked(const fs::path& state_file,
                                                                const UpdateState& state,
                                                                std::string_view version,
                                                                const InstallPlace& place) {
  auto file = fetched_file(state, version, place);
  if (!file) return std::nullopt;
  const auto hash = core::sha256_file(*file);
  if (!hash) return std::unexpected(hash.error());
  if (*hash == state.fetched_sha256) return file;
  remove_quietly(*file);
  std::ignore = change_update_state(state_file, forget_fetched);
  return refuse(RefusalCode::HashMismatch,
                i18n::tr("the downloaded update does not match the signed manifest"));
}

// "Install now" on a version skipped or put off: the player speaks of it again.
void take_back(UpdateState& state, const std::string& version) {
  if (state.skipped_version == version) state.skipped_version.clear();
  if (state.remind_version != version) return;
  state.remind_version.clear();
  state.remind_after_unix = 0;
}

bool playing_now(const DownloadWhen& when) {
  return when.playing && when.playing();
}

// The fetched file prepared and named in update.toml (ready_*). Another process of the player installing or
// cleaning: the preparation waits for the next round.
std::expected<std::string, Refusal> prepare_locked(const fs::path& state_file, const InstallPlace& place,
                                                   const fs::path& file, const std::string& sha256,
                                                   const std::string& version, const Unpack& unpack,
                                                   const std::stop_token& stop) {
  auto prepared = prepare_package(file, sha256, version, place, unpack, stop);
  if (!prepared) return std::unexpected(prepared.error());
  if (auto kept = change_update_state(state_file,
                                      [&](UpdateState& s) {
                                        forget_fetched(s);
                                        s.ready_version = version;
                                        s.ready_path = core::to_utf8(prepared->path);
                                        s.ready_sha256 = prepared->sha256;
                                        s.attempt_version.clear();
                                        s.attempt_failures = 0;
                                        s.retry_after_unix = 0;
                                        s.last_error.clear();
                                      });
      !kept)
    return std::unexpected(kept.error());
  log_channel("app")->info("update: {} ready ({})", version,  // i18n-ok: log
                           core::to_utf8(prepared->path.filename()));
  return ready_message(version);
}

std::expected<std::string, Refusal> prepare_fetched(const fs::path& state_file, const InstallPlace& place,
                                                    const fs::path& file, const std::string& sha256,
                                                    const std::string& version, const Unpack& unpack,
                                                    const std::stop_token& stop) {
  const auto locked = lock_install(state_file.parent_path(), false);
  if (!locked) return ready_message(version);
  return prepare_locked(state_file, place, file, sha256, version, unpack, stop);
}

// The release file named by the manifest, fetched and checked again: the file it names is the one that is
// installed. A manifest that moved on to a newer version than update.toml announces is taken as it is. Kept
// in update.toml (fetched_*, latest_version).
struct Fetched {
  fs::path file;
  std::string version;
  std::string sha256;
};

// tried: the version the manifest names, as soon as it is known, so a failure is counted for it.
std::expected<Fetched, Refusal> fetch_release(const fs::path& state_file, const UpdateState& state,
                                              const InstallPlace& place, const DownloadWhen& when,
                                              const std::stop_token& stop, const UpdateFetch& fetch_manifest,
                                              const PackageFetch& fetch_package_file, std::string& tried) {
  auto checked = check_for_update(stop, fetch_manifest, update_public_keys(state.revoked_keys),
                                  installed_version(), {}, when.channel);
  if (!checked) return std::unexpected(checked.error());
  // The revocations of a verified manifest are kept now, not at the next check (up to a week away).
  if (!checked->revoked_keys.empty())
    std::ignore = change_update_state(
        state_file, [&](UpdateState& s) { keep_revoked_keys(s.revoked_keys, checked->revoked_keys); });
  if (!checked->newer)
    return refuse(RefusalCode::SequenceOrder, i18n::tr("the release changed during the download"));
  const core::UpdateManifest& manifest = *checked->newer;
  const std::string version = manifest.version;
  tried = version;
  const core::UpdatePackage* package = core::find_package(manifest, package_section(place.kind));
  if (package == nullptr)
    return refuse(RefusalCode::TrackUnavailable,
                  i18n::tr("the new version has no file for this copy of the player"));
  if (!package_url_allowed(package->url, release_repo()))
    return refuse(RefusalCode::HashMismatch, i18n::tr("the update file is outside the releases repository"));
  if (auto lacking = lacking_install_space(*package, place)) return std::unexpected(std::move(*lacking));
  // One download at a time between the player's processes too.
  const auto downloading = onnx::KeyLock::acquire(state_file.parent_path() / "update-download.lock", stop,
                                                  onnx::LockWait::TryOnly);
  if (!downloading) return std::unexpected(downloading.error());
  log_channel("app")->info("update: downloading {} ({} bytes)", version,  // i18n-ok: log
                           package->size);
  // Bounded in rate during a video: playback stays smooth on a slow line. Outside one, the screen waits for
  // it.
  const bool background = playing_now(when);
  auto file = fetch_package(*package, version, update_downloads(state_file.parent_path()), fetch_package_file,
                            background, stop);
  if (!file) return std::unexpected(file.error());
  if (auto kept = change_update_state(state_file,
                                      [&](UpdateState& s) {
                                        s.latest_version = version;
                                        s.fetched_version = version;
                                        s.fetched_path = core::to_utf8(*file);
                                        s.fetched_section = std::string(package_section(place.kind));
                                        s.fetched_sha256 = package->sha256;
                                      });
      !kept)
    return std::unexpected(kept.error());
  return Fetched{.file = *file, .version = version, .sha256 = package->sha256};
}

// The prepared update is this copy's and still there? Another copy's (an AppImage beside an archive) does not
// keep this one from downloading its own.
bool located_here(const fs::path& ready, const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage) return is_copied_appimage(ready, place.target);
  return inside(ready, unpack_folder(place.target));
}

bool ready_for(const UpdateState& state, const InstallPlace& place) {
  return !prepared_here(state, place).empty();
}

// Why this round does not download version: an answer for the page, or nothing.
std::optional<std::string> not_now(const UpdateState& state, const std::string& version,
                                   const InstallPlace& place, const DownloadWhen& when) {
  if (version.empty()) return i18n::tr("The player is up to date");
  if (state.ready_version == version && ready_for(state, place)) return ready_message(version);
  if (state.refused_version == version && !when.manual)
    return i18n::tr_format("Kirari {} did not start on this computer: the player waits for the next version",
                           version);
  if (!when.manual && state.attempt_version == version && core::unix_now_s() < state.retry_after_unix)
    return i18n::tr_format("Kirari {}: the download is tried again later", version);
  return std::nullopt;
}

}  // namespace

std::expected<std::string, Refusal> download_update(const fs::path& state_file, const InstallPlace& place,
                                                    const DownloadWhen& when, const std::stop_token& stop) {
  return download_update(state_file, place, when, stop, UpdateFetch(fetch_https),
                         PackageFetch([](std::string_view url, const fs::path& file, std::int64_t max_bytes,
                                         int max_seconds, bool background, const std::stop_token& token) {
                           return fetch_https_package(url, file, max_bytes, max_seconds, background, token);
                         }),
                         Unpack(system_unpack));
}

std::expected<std::string, Refusal> download_update(const fs::path& state_file, const InstallPlace& place,
                                                    const DownloadWhen& when, const std::stop_token& stop,
                                                    const UpdateFetch& fetch_manifest,
                                                    const PackageFetch& fetch_package_file,
                                                    const Unpack& unpack) {
  const std::unique_lock busy(install_mutex(), std::try_to_lock);
  if (!busy.owns_lock()) return i18n::tr("The update is downloading");
  auto read = read_update_state(state_file);
  if (!read) return std::unexpected(read.error());
  const UpdateState state = std::move(*read);
  std::string version = state.latest_version;
  if (place.kind == InstallKind::Elsewhere && !version.empty())
    return refuse(RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself"));
  if (when.manual)
    std::ignore = change_update_state(state_file, [&version](UpdateState& s) { take_back(s, version); });
  if (auto answer = not_now(state, version, place, when)) return *answer;

  auto file = fetched_checked(state_file, state, version, place);
  if (!file) {
    note_failure(state_file, version, file.error());
    return std::unexpected(file.error());
  }
  std::string sha256 = state.fetched_sha256;
  if (!*file) {
    std::string tried = version;
    auto got = fetch_release(state_file, state, place, when, stop, fetch_manifest, fetch_package_file, tried);
    if (!got) {
      if (got.error().code != RefusalCode::CacheBusy) note_failure(state_file, tried, got.error());
      return std::unexpected(got.error());
    }
    *file = got->file;
    version = got->version;
    sha256 = got->sha256;
  }
  // Asked again by the user, a version set aside earlier is taken again: the preparation left to the
  // closing (prepare_late) and the launch screen no longer skip it. A new failure sets it aside again.
  if (when.manual && state.refused_version == version)
    std::ignore = change_update_state(state_file, [](UpdateState& s) { s.refused_version.clear(); });
  // During a video, the unpacking waits: the end of the video, or the restart, does it (prepare_asked).
  if (playing_now(when)) return ready_message(version);
  auto prepared = prepare_fetched(state_file, place, **file, sha256, version, unpack, stop);
  if (!prepared) note_failure(state_file, version, prepared.error());
  return prepared;
}

// --- Leftovers ---

namespace {

// The unpacked folders other than the ready one, and the half-unpacked ones.
void clean_unpacked(const fs::path& folder, const UpdateState& state) {
  const fs::path unpacked = unpack_folder(folder);
  const fs::path ready = core::path_from_utf8(state.ready_path);
  std::error_code error;
  std::vector<fs::path> gone;
  for (fs::directory_iterator it(unpacked, error), end; !error && it != end; it.increment(error))
    if (state.ready_path.empty() || !(it->path() == ready || inside(ready, it->path())))
      gone.push_back(it->path());
  for (const fs::path& path : gone) remove_quietly(path);
  if (fs::is_empty(unpacked, error)) remove_quietly(unpacked);
}

// A kept swap keeps its set-aside files.
void clean_set_aside(const InstallPlace& place) {
  if (!swap_kept(place)) remove_set_aside(place.target);
}

// ".<name>.kirari-old", ".<name>.kirari-trial", ".<name>.<version>.kirari-new": a file of the update whose
// .AppImage is no longer in the folder. A name and a version both hold dots: every reading is tried.
bool orphan_of_appimage(const fs::path& path) {
  std::string name = core::to_utf8(path.filename());
  const std::size_t kind = name.rfind(".kirari-");
  if (!name.starts_with('.') || kind == std::string::npos || kind == 0) return false;
  constexpr std::array<std::string_view, 4> kKinds{".kirari-old", ".kirari-trial", ".kirari-new",
                                                   ".kirari-part"};
  if (!std::ranges::contains(kKinds, std::string_view(name).substr(kind))) return false;
  for (std::size_t end = kind; end != std::string::npos && end > 1; end = name.rfind('.', end - 1)) {
    std::error_code error;
    const fs::path image = path.parent_path() / core::path_from_utf8(name.substr(1, end - 1));
    if (fs::symlink_status(image, error).type() != fs::file_type::not_found) return false;
  }
  return true;
}

void clean_beside_appimage(const fs::path& appimage, const UpdateState& state) {
  const fs::path ready = core::path_from_utf8(state.ready_path);
  std::error_code error;
  std::vector<fs::path> gone;
  for (fs::directory_iterator it(appimage.parent_path(), error), end; !error && it != end;
       it.increment(error))
    if ((is_copied_appimage(it->path(), appimage) && it->path() != ready) || orphan_of_appimage(it->path()))
      gone.push_back(it->path());
  for (const fs::path& path : gone) remove_quietly(path);
}

// Only the announced version's folder stays, and in it what is resumed or not prepared yet.
void clean_downloads(const fs::path& app_data, const UpdateState& state) {
  const fs::path fetched = core::path_from_utf8(state.fetched_path);
  std::error_code error;
  std::vector<fs::path> gone;
  for (fs::directory_iterator it(update_downloads(app_data), error), end; !error && it != end;
       it.increment(error)) {
    const bool announced =
        !state.latest_version.empty() && core::to_utf8(it->path().filename()) == state.latest_version &&
        state.ready_version != state.latest_version && state.skipped_version != state.latest_version;
    if (!announced && it->path() != fetched.parent_path()) gone.push_back(it->path());
  }
  for (const fs::path& path : gone) remove_quietly(path);
}

}  // namespace

void clean_install_leftovers(const InstallPlace& place, const fs::path& state_file) {
  const std::unique_lock busy(install_mutex(), std::try_to_lock);
  if (!busy.owns_lock()) return;
  // Another process of the player installing: its files are not leftovers.
  const auto locked = lock_install(state_file.parent_path(), false);
  if (!locked) return;
  const auto state = read_update_state(state_file);
  if (!state) {
    log_channel("app")->info("update: {}; no clean-up", state.error().detail);  // i18n-ok: log
    return;
  }
  if (folder_kind(place.kind)) {
    clean_unpacked(place.target, *state);
    clean_set_aside(place);
  }
  if (place.kind == InstallKind::AppImage) clean_beside_appimage(place.target, *state);
  clean_downloads(state_file.parent_path(), *state);
}

// --- Installation ---

std::expected<bool, Refusal> install_at_close(const fs::path& state_file, const InstallPlace& place,
                                              const SelfTest& self_test, const Unpack& unpack) {
  if (place.kind == InstallKind::Elsewhere) return false;
  // A launch of the player meanwhile waits in begin_update_trial, then starts again on the files in place.
  const auto locked = lock_install(state_file.parent_path(), true);
  if (!locked) return std::unexpected(locked.error());
  return install_at_close(state_file, place, *locked, self_test, unpack);
}

namespace {

// The video left no time to prepare the download: it is checked again and prepared now.
std::expected<void, Refusal> prepare_late(const fs::path& state_file, const InstallPlace& place,
                                          const UpdateState& state, const Unpack& unpack,
                                          const std::stop_token& stop = {}) {
  if (!state.ready_version.empty() || state.fetched_version.empty() ||
      state.refused_version == state.fetched_version)
    return {};
  const auto file = fetched_checked(state_file, state, state.fetched_version, place);
  if (!file) return std::unexpected(file.error());
  if (!*file) return {};
  auto prepared =
      prepare_locked(state_file, place, **file, state.fetched_sha256, state.fetched_version, unpack, stop);
  if (!prepared) {
    note_failure(state_file, state.fetched_version, prepared.error());
    return std::unexpected(prepared.error());
  }
  return {};
}

// What is swapped in is checked first: an image that changed since its download, or a tree cut short.
std::expected<void, Refusal> check_prepared(const fs::path& ready, const InstallPlace& place,
                                            const UpdateState& state) {
  if (place.kind == InstallKind::AppImage) {
    std::error_code error;
    if (!fs::is_regular_file(ready, error))
      return refuse(RefusalCode::IoFailed, i18n::tr("the prepared update is missing"));
    const auto hash = core::sha256_file(ready);
    if (!hash || *hash != state.ready_sha256) {
      remove_quietly(ready);
      return refuse(RefusalCode::HashMismatch,
                    i18n::tr("the downloaded update does not match the signed manifest"));
    }
    return {};
  }
  if (!prepared_complete(ready))
    return refuse(RefusalCode::IoFailed, i18n::tr("the prepared update is missing"));
  return {};
}

std::expected<void, Refusal> swap_in(const fs::path& ready, const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage) return swap_appimage(ready, place.target);
#ifdef _WIN32
  return swap_files(ready, place.target, /*case_insensitive=*/true);
#else
  return swap_files(ready, place.target, /*case_insensitive=*/false);
#endif
}

}  // namespace

fs::path prepared_here(const UpdateState& state, const InstallPlace& place) {
  if (state.ready_path.empty()) return {};
  fs::path ready = core::path_from_utf8(state.ready_path);
  std::error_code error;
  if (!fs::exists(ready, error) || !located_here(ready, place)) return {};
  return ready;
}

bool prepared_whole(const fs::path& ready, const InstallPlace& place) {
  if (folder_kind(place.kind)) return prepared_complete(ready);
  std::error_code error;
  return fs::is_regular_file(ready, error);
}

std::expected<void, Refusal> prepare_downloaded(const fs::path& state_file, const InstallPlace& place,
                                                const std::stop_token& stop) {
  return prepare_downloaded(state_file, place, stop, Unpack(system_unpack));
}

std::expected<void, Refusal> prepare_downloaded(const fs::path& state_file, const InstallPlace& place,
                                                const std::stop_token& stop, const Unpack& unpack) {
  if (place.kind == InstallKind::Elsewhere) return {};
  const std::unique_lock busy(install_mutex(), std::try_to_lock);
  if (!busy.owns_lock()) return {};  // a download or an installation of this process: its own round
  auto read = read_update_state(state_file);
  if (!read) return std::unexpected(read.error());
  if (!read->ready_version.empty() || read->fetched_version.empty() || blocked_here(place) ||
      !installs_at_close(*read, place))
    return {};
  // A preparation that failed waits its delay, as a download does (not_now): without it, a full disk or a
  // broken archive would be hashed and unpacked again every round.
  if (read->attempt_version == read->fetched_version && core::unix_now_s() < read->retry_after_unix)
    return {};
  // Another process of the player installing or cleaning: the next round.
  const auto locked = lock_install(state_file.parent_path(), false);
  if (!locked) return {};
  return prepare_late(state_file, place, *read, unpack, stop);
}

bool asked_unprepared(const UpdateState& state, const InstallPlace& place) {
  return state.install_asked && state.ready_version.empty() && !state.fetched_version.empty() &&
         state.refused_version != state.fetched_version && installs_at_close(state, place);
}

std::expected<void, Refusal> prepare_asked(const fs::path& state_file, const InstallPlace& place,
                                           const std::stop_token& stop) {
  return prepare_asked(state_file, place, stop, Unpack(system_unpack));
}

std::expected<void, Refusal> prepare_asked(const fs::path& state_file, const InstallPlace& place,
                                           const std::stop_token& stop, const Unpack& unpack) {
  std::unique_lock busy(install_mutex(), std::try_to_lock);
  while (!busy.owns_lock()) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::ignore = busy.try_lock();
  }
  const auto read = read_update_state(state_file);
  if (!read) return std::unexpected(read.error());
  if (!asked_unprepared(*read, place)) return {};
  const auto locked = lock_install(state_file.parent_path(), false);
  if (!locked) return {};
  return prepare_late(state_file, place, *read, unpack, stop);
}

bool blocked_here(const InstallPlace& place) {
  return !read_copy_record(place).empty() || swap_kept(place);
}

namespace {

// Installing the version announced needs the network: it is neither prepared nor downloaded here.
bool needs_download(const UpdateState& state, const InstallPlace& place) {
  const std::string& version = state.latest_version;
  return !(state.ready_version == version && ready_for(state, place)) && !fetched_file(state, version, place);
}

}  // namespace

bool install_due(const UpdateState& state, const InstallPlace& place, std::int64_t now_unix) {
  const std::string& version = state.latest_version;
  if (version.empty() || place.kind == InstallKind::Elsewhere || blocked_here(place)) return false;
  if (state.refused_version == version) return false;
  if (check_unanswered(state) && needs_download(state, place)) return false;
  return !(state.attempt_version == version && now_unix < state.retry_after_unix);
}

bool failure_holds_launch(const Refusal& why, bool asked) {
  return asked || why.code != RefusalCode::DecodeFailed;
}

bool reminded_later(const UpdateState& state, std::int64_t now_unix) {
  return !state.remind_version.empty() && state.remind_version == state.latest_version &&
         now_unix < state.remind_after_unix;
}

LaunchStep launch_step(const UpdateState& state, UpdateMode mode, const InstallPlace& place,
                       std::int64_t now_unix) {
  if (mode == UpdateMode::Never || state.latest_version.empty()) return LaunchStep::Nothing;
  if (place.kind == InstallKind::Elsewhere || blocked_here(place)) return LaunchStep::Nothing;
  if (mode == UpdateMode::Auto)
    return install_due(state, place, now_unix) ? LaunchStep::Install : LaunchStep::Nothing;
  // A version that did not start here is not put forward again; General > Application can still retry it.
  if (state.skipped_version == state.latest_version || state.refused_version == state.latest_version ||
      reminded_later(state, now_unix))
    return LaunchStep::Nothing;
  return LaunchStep::Offer;
}

bool installs_at_close(const UpdateState& state, const InstallPlace& place) {
  if (place.kind == InstallKind::Elsewhere || blocked_here(place)) return false;
  if (!state.ready_version.empty()) return ready_for(state, place);
  return fetched_file(state, state.fetched_version, place).has_value();
}

std::expected<bool, Refusal> install_at_close(const fs::path& state_file, const InstallPlace& place,
                                              const onnx::KeyLock& held, const SelfTest& self_test,
                                              const Unpack& unpack) {
  static_cast<void>(held);
  if (place.kind == InstallKind::Elsewhere) return false;
  const std::unique_lock busy(install_mutex());
  auto read = read_update_state(state_file);  // forgets a version that is not newer
  if (!read) return std::unexpected(read.error());
  // The version in place has not proved itself yet (update_trial.h), or a rollback is unfinished: nothing
  // goes over it before. A trial of another copy does not concern this one.
  if (blocked_here(place)) return false;
  if (auto late = prepare_late(state_file, place, *read, unpack); !late) {
    say_not_installed(state_file, read->fetched_version, late.error());
    return std::unexpected(late.error());
  }
  const UpdateState state = load_update_state(state_file);
  const fs::path ready = core::path_from_utf8(state.ready_path);
  // Another copy sharing update.toml (an AppImage and an archive) leaves this one's alone.
  if (state.ready_version.empty() || !located_here(ready, place)) return false;
  const std::string version = state.ready_version;
  // keep: the prepared update stays (the swap itself failed, a file held by an antivirus): checked again
  // (check_prepared) and swapped at the next "Restart to install", without a new download.
  const auto failed = [&](Refusal why, bool keep = false) -> std::expected<bool, Refusal> {
    if (!keep) std::ignore = change_update_state(state_file, forget_ready);
    note_failure(state_file, version, why);
    say_not_installed(state_file, version, why);
    return std::unexpected(std::move(why));
  };
  if (auto checked = check_prepared(ready, place, state); !checked) return failed(checked.error());

  // The swap, marked first in the copy: a closing cut in the middle is undone at the next launch
  // (update_trial.h). A rollback that could not finish keeps the mark, so the next launch tries again.
  const CopyRecord swapping{.swapping = version, .previous = std::string(installed_version())};
  if (auto marked = write_copy_record(place, swapping); !marked) return failed(marked.error(), true);
  if (auto swapped = swap_in(ready, place); !swapped) {
    if (!swap_kept(place)) std::ignore = write_copy_record(place, {});
    return failed(swapped.error(), prepared_whole(ready, place));
  }
  remove_quietly(unpack_folder(place.target));

  // The new player started once: a version that does not start here goes at once, and is not taken again.
  if (auto tried = self_test(installed_executable(place), version); !tried) {
    const auto restored = roll_back_swap(place);
    if (!restored)
      log_channel("app")->error("update: rollback: {}", restored.error().detail);  // i18n-ok: log
    // Unfinished: the next launch tries again, and says why.
    CopyRecord left = swapping;
    left.did_not_start = true;
    std::ignore = write_copy_record(place, restored.has_value() && !swap_kept(place) ? CopyRecord{} : left);
    std::ignore = change_update_state(state_file, [&](UpdateState& s) {
      forget_ready(s);
      s.refused_version = version;
      s.last_error = tried.error().detail;
      s.notice = kept_outcome(UpdateOutcome::DoesNotStart, version);
    });
    log_channel("app")->warn("update: {} set aside: {}", version, tried.error().detail);  // i18n-ok: log
    return std::unexpected(tried.error());
  }
  // The trial's record replaces the swap's: left at "swapping", the next launch would undo a sound
  // installation, and Auto would download the same version again at each launch. Not written: the swap is
  // undone now, and the version waits like any failed attempt (note_failure).
  if (auto trial =
          write_copy_record(place, {.version = version, .previous = std::string(installed_version())});
      !trial) {
    const auto restored = roll_back_swap(place);
    if (!restored)
      log_channel("app")->error("update: rollback: {}", restored.error().detail);  // i18n-ok: log
    else if (!swap_kept(place))
      std::ignore = write_copy_record(place, {});
    log_channel("app")->warn("update: {} undone, its trial record cannot be written: {}",  // i18n-ok: log
                             version, trial.error().detail);
    return failed(trial.error());
  }
  set_listed_version(place, version);
  std::ignore = change_update_state(state_file, [&](UpdateState& s) {
    forget_ready(s);
    s.last_error.clear();
    s.notice = kept_outcome(UpdateOutcome::Installed, version);
  });
  log_channel("app")->info("update: {} installed", version);  // i18n-ok: log
  return true;
}

std::expected<bool, Refusal> install_if_asked(const fs::path& state_file, const InstallPlace& place,
                                              bool restarting, const onnx::KeyLock& held) {
  return install_if_asked(state_file, place, restarting, held, SelfTest(run_self_test),
                          Unpack(system_unpack));
}

std::expected<bool, Refusal> install_if_asked(const fs::path& state_file, const InstallPlace& place,
                                              bool restarting, const onnx::KeyLock& held,
                                              const SelfTest& self_test, const Unpack& unpack) {
  if (!load_update_state(state_file).install_asked) return false;
  std::ignore = change_update_state(state_file, [](UpdateState& s) { s.install_asked = false; });
  if (!restarting) {
    log_channel("app")->info("update: install asked, but the player does not restart");  // i18n-ok: log
    return false;
  }
  return install_at_close(state_file, place, held, self_test, unpack);
}

void install_held_back(const fs::path& state_file, bool restarting, const Refusal& why, std::string version) {
  const UpdateState state = load_update_state(state_file);
  if (!state.install_asked) return;
  std::ignore = change_update_state(state_file, [](UpdateState& s) { s.install_asked = false; });
  if (version.empty()) version = state.ready_version.empty() ? state.fetched_version : state.ready_version;
  if (!restarting || version.empty()) return;
  log_channel("app")->warn("update: {} not installed: {}", version, why.detail);  // i18n-ok: log
  say_not_installed(state_file, version, why);
}

}  // namespace kirari::app::play
