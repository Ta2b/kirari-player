// Downloading, preparing and installing a player update (interface in update_install.h).
#include "app/play/system/update_install.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <fstream>
#include <mutex>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "app/play/engines/engine_tools.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/relaunch_args.h"
#include "core/log.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "onnx/process.h"
#include "onnx/sha256.h"
#include "onnx/utf8.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
constexpr std::string_view kExecutableName = "kirari.exe";
#else
constexpr std::string_view kExecutableName = "kirari";
#endif

// A release file of the player weighs about 200 MB: beyond 2 GB, the manifest is not believed.
constexpr std::int64_t kMaxPackageBytes = std::int64_t{2} << 30;
// One hour for each attempt: 200 MB at 1 Mbit/s still pass. A cut download is resumed.
constexpr int kPackageSeconds = 3600;

bool simple_name(std::string_view name) {
  return !name.empty() && name.size() <= 128 && name.front() != '.' && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '-' || c == '_';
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

// Is path inside folder (or folder itself)?
bool inside(const fs::path& path, const fs::path& folder) {
  const fs::path relative = path.lexically_normal().lexically_relative(folder.lexically_normal());
  return !relative.empty() && *relative.begin() != "..";
}

fs::path copied_appimage(const fs::path& appimage) {
  return appimage.parent_path() / std::format(".{}.kirari-new", core::to_utf8(appimage.filename()));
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
  onnx::ProcessSpec spec{.program = *tar,
                         .args = {"-xf", onnx::ansi_safe_path(archive), "-C", onnx::ansi_safe_path(into)},
                         .timeout = std::chrono::minutes(10)};
  auto exit = onnx::run_process(spec, [&](std::string_view line) { last_line = line; }, stop);
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == onnx::ExitKind::Cancelled)
    return refuse(RefusalCode::Cancelled, i18n::tr("download cancelled"));
  if (exit->kind != onnx::ExitKind::Exited || exit->code != 0)
    return refuse(RefusalCode::IoFailed, std::format("{}: {} {}", i18n::tr("cannot unpack the update"),
                                                     onnx::describe(*exit), last_line));
  return {};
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

std::unexpected<Refusal> io_refusal(std::string_view what, const fs::path& path,
                                    const std::error_code& error) {
  return refuse(RefusalCode::IoFailed, std::format("{} {}: {}", what, core::to_utf8(path), error.message()));
}

void remove_quietly(const fs::path& path) {
  std::error_code ignored;
  fs::remove_all(path, ignored);
}

// One download or one cleaning at a time in the process: the updates thread and "Check now".
std::mutex& install_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::string ready_message(std::string_view version) {
  return i18n::tr_format("Kirari {} is downloaded: it installs when you close the player", version);
}

#ifdef _WIN32
// The setup, silent, in the player's folder, once this process has ended (/KIRARIWAIT, kirari.iss). Its log
// stays beside it, for a report. Outside the player's job if it has one: closing the player must not take the
// setup with it.
std::expected<void, Refusal> start_setup(const fs::path& setup, const fs::path& folder) {
  fs::path log = setup;
  log += ".log";
  const std::vector<std::string> argv{core::to_utf8(setup),
                                      "/VERYSILENT",
                                      "/SUPPRESSMSGBOXES",
                                      "/NORESTART",
                                      "/SP-",
                                      "/DIR=" + core::to_utf8(folder),
                                      "/LOG=" + core::to_utf8(log),
                                      std::format("/KIRARIWAIT={}", GetCurrentProcessId())};
  std::wstring command = core::path_from_utf8(onnx::windows_command_line(argv)).native();
  const std::wstring program = setup.native();
  for (const DWORD flags : {DWORD{DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB}, DWORD{DETACHED_PROCESS}}) {
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION started{};
    if (CreateProcessW(program.c_str(), command.data(), nullptr, nullptr, FALSE, flags, nullptr, nullptr,
                       &startup, &started)) {
      CloseHandle(started.hThread);
      CloseHandle(started.hProcess);
      return {};
    }
  }
  return refuse(
      RefusalCode::IoFailed,
      std::format("{}: CreateProcessW {}", i18n::tr("cannot start the update setup"), GetLastError()));
}
#endif

}  // namespace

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

std::string_view package_section(InstallKind kind) {
  switch (kind) {
    case InstallKind::AppImage:
      return "linux-appimage";
    case InstallKind::LinuxArchive:
      return "linux-x64";
    case InstallKind::WindowsZip:
      return "windows-x64";
    case InstallKind::WindowsSetup:
      return "windows-setup";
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

fs::path update_downloads(const fs::path& app_data) {
  return app_data / "update-downloads";
}

// --- Download and preparation ---

namespace {

// The release file in downloads, its size and SHA-256 those of the signed manifest. A .part goes on where it
// stopped; a file already complete from an earlier launch is checked again rather than downloaded again.
std::expected<fs::path, Refusal> download_checked(const core::UpdatePackage& package,
                                                  const fs::path& downloads, const PackageFetch& fetch,
                                                  const std::stop_token& stop) {
  if (package.size <= 0 || package.size > kMaxPackageBytes)
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update file has an unexpected size"));
  const std::string name(package.url.substr(package.url.rfind('/') + 1));
  if (!simple_name(name))
    return refuse(RefusalCode::FieldOutOfRange, i18n::tr("the update file has an unexpected name"));
  std::error_code error;
  fs::create_directories(downloads, error);
  if (error) return io_refusal(i18n::tr("cannot write"), downloads, error);
  const fs::path file = downloads / name;
  fs::path part = file;
  part += ".part";
  if (fs::is_regular_file(file, error)) fs::rename(file, part, error);
  const std::int64_t have =
      fs::is_regular_file(part, error) ? static_cast<std::int64_t>(fs::file_size(part, error)) : 0;
  if (have > package.size) remove_quietly(part);
  if (have != package.size) {
    if (auto got = fetch(package.url, part, package.size, kPackageSeconds, stop); !got)
      return std::unexpected(got.error());
  }
  const auto size = static_cast<std::int64_t>(fs::file_size(part, error));
  if (error || size != package.size) {
    remove_quietly(part);
    return refuse(RefusalCode::HashMismatch,
                  i18n::tr("the downloaded update does not have the expected size"));
  }
  const auto hash = onnx::sha256_file(part);
  if (!hash) return std::unexpected(hash.error());
  if (*hash != package.sha256) {
    remove_quietly(part);
    return refuse(RefusalCode::HashMismatch,
                  i18n::tr("the downloaded update does not match the signed manifest"));
  }
  fs::rename(part, file, error);
  if (error) return io_refusal(i18n::tr("cannot write"), file, error);
  return file;
}

// The new .AppImage beside the old one, on its volume: the rename at closing is atomic.
std::expected<PreparedUpdate, Refusal> prepare_appimage(const fs::path& file, const fs::path& appimage) {
  const fs::path copy = copied_appimage(appimage);
  std::error_code error;
  fs::copy_file(file, copy, fs::copy_options::overwrite_existing, error);
  if (error) return io_refusal(i18n::tr("cannot write"), copy, error);
  fs::permissions(copy,
                  fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                      fs::perms::others_read | fs::perms::others_exec,
                  error);
  if (error) return io_refusal(i18n::tr("cannot write"), copy, error);
  remove_quietly(file);
  return PreparedUpdate{.path = copy};
}

// The archive unpacked inside the player's folder; its root must hold the player.
std::expected<PreparedUpdate, Refusal> prepare_archive(const fs::path& file, const fs::path& folder,
                                                       const Unpack& unpack, const std::stop_token& stop) {
  const fs::path into = unpack_folder(folder);
  remove_quietly(into);
  std::error_code error;
  fs::create_directories(into, error);
  if (error) return io_refusal(i18n::tr("cannot write"), into, error);
  if (auto unpacked = unpack(file, into, stop); !unpacked) {
    remove_quietly(into);
    return std::unexpected(unpacked.error());
  }
  const fs::path root = archive_root(into);
  if (!fs::is_regular_file(root / std::string(kExecutableName), error)) {
    remove_quietly(into);
    return refuse(RefusalCode::IoFailed, i18n::tr("the update archive does not hold the player"));
  }
  remove_quietly(file);
  return PreparedUpdate{.path = root};
}

}  // namespace

std::expected<PreparedUpdate, Refusal> prepare_package(const core::UpdatePackage& package,
                                                       const InstallPlace& place, const fs::path& downloads,
                                                       const PackageFetch& fetch, const Unpack& unpack,
                                                       const std::stop_token& stop) {
  if (place.kind == InstallKind::Elsewhere)
    return refuse(RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself"));
  const auto file = download_checked(package, downloads, fetch, stop);
  if (!file) return std::unexpected(file.error());
  switch (place.kind) {
    case InstallKind::AppImage:
      return prepare_appimage(*file, place.target);
    case InstallKind::LinuxArchive:
    case InstallKind::WindowsZip:
      return prepare_archive(*file, place.target, unpack, stop);
    case InstallKind::WindowsSetup:
      return PreparedUpdate{.path = *file, .sha256 = package.sha256};
    case InstallKind::Elsewhere:
      break;
  }
  return refuse(RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself"));
}

std::expected<std::string, Refusal> download_update(const fs::path& state_file, const InstallPlace& place,
                                                    const std::stop_token& stop) {
  return download_update(state_file, place, stop, UpdateFetch(fetch_https), PackageFetch(fetch_https_package),
                         Unpack(system_unpack));
}

std::expected<std::string, Refusal> download_update(const fs::path& state_file, const InstallPlace& place,
                                                    const std::stop_token& stop,
                                                    const UpdateFetch& fetch_manifest,
                                                    const PackageFetch& fetch_package, const Unpack& unpack) {
  const std::unique_lock busy(install_mutex(), std::try_to_lock);
  if (!busy.owns_lock()) return i18n::tr("The update is downloading");
  auto read = read_update_state(state_file);
  if (!read) return std::unexpected(read.error());
  const UpdateState state = std::move(*read);
  if (state.latest_version.empty()) return i18n::tr("The player is up to date");
  if (state.ready_version == state.latest_version) return ready_message(state.ready_version);
  if (place.kind == InstallKind::Elsewhere)
    return refuse(RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself"));

  // The manifest again, its signature checked: the file it names is the one that is installed.
  auto checked =
      check_for_update(stop, fetch_manifest, update_public_keys(state.revoked_keys), installed_version());
  if (!checked) return std::unexpected(checked.error());
  if (!checked->newer) return i18n::tr("The player is up to date");
  const core::UpdateManifest& manifest = *checked->newer;
  const core::UpdatePackage* package = core::find_package(manifest, package_section(place.kind));
  if (package == nullptr)
    return refuse(RefusalCode::TrackUnavailable,
                  i18n::tr("the new version has no file for this copy of the player"));
  if (!package_url_allowed(package->url, release_repo()))
    return refuse(RefusalCode::HashMismatch, i18n::tr("the update file is outside the releases repository"));
  log_channel("app")->info("update: downloading {} ({} bytes)", manifest.version,  // i18n-ok: log
                           package->size);
  auto prepared = prepare_package(*package, place, update_downloads(state_file.parent_path()), fetch_package,
                                  unpack, stop);
  if (!prepared) {
    if (prepared.error().code != RefusalCode::Cancelled)
      (void)change_update_state(state_file, [&](UpdateState& s) { s.last_error = prepared.error().detail; });
    return std::unexpected(prepared.error());
  }
  const auto kept = change_update_state(state_file, [&](UpdateState& s) {
    s.ready_version = manifest.version;
    s.ready_path = core::to_utf8(prepared->path);
    s.ready_sha256 = prepared->sha256;
    s.last_error.clear();
  });
  if (!kept) return std::unexpected(kept.error());
  log_channel("app")->info("update: {} ready ({})", manifest.version,  // i18n-ok: log
                           core::to_utf8(prepared->path.filename()));
  return ready_message(manifest.version);
}

// --- Installation ---

std::expected<void, Refusal> replace_files(const fs::path& from, const fs::path& into) {
  struct Moved {
    fs::path source;
    fs::path target;
    bool replaced = false;
  };
  std::vector<Moved> moved;
  const auto old_of = [](const fs::path& target) {
    fs::path old = target;
    old += std::string(kReplacedSuffix);
    return old;
  };
  const auto undo = [&] {
    std::error_code ignored;
    for (auto it = moved.rbegin(); it != moved.rend(); ++it) {
      fs::rename(it->target, it->source, ignored);
      if (it->replaced) fs::rename(old_of(it->target), it->target, ignored);
    }
  };
  std::error_code error;
  std::vector<fs::path> files;
  for (fs::recursive_directory_iterator it(from, error), end; !error && it != end; it.increment(error)) {
    const fs::path relative = it->path().lexically_relative(from);
    if (fs::is_directory(it->symlink_status())) {
      fs::create_directories(into / relative, error);
      if (error) return io_refusal(i18n::tr("cannot write"), into / relative, error);
    } else {
      files.push_back(relative);
    }
  }
  if (error) return io_refusal(i18n::tr("cannot read"), from, error);
  for (const fs::path& relative : files) {
    Moved move{.source = from / relative, .target = into / relative};
    if (fs::symlink_status(move.target, error).type() != fs::file_type::not_found) {
      remove_quietly(old_of(move.target));
      fs::rename(move.target, old_of(move.target), error);
      if (error) {
        undo();
        return io_refusal(i18n::tr("cannot replace"), move.target, error);
      }
      move.replaced = true;
    }
    fs::rename(move.source, move.target, error);
    if (error) {
      if (move.replaced) {
        std::error_code ignored;
        fs::rename(old_of(move.target), move.target, ignored);
      }
      undo();
      return io_refusal(i18n::tr("cannot replace"), move.target, error);
    }
    moved.push_back(std::move(move));
  }
  // Linux removes them now; Windows refuses for a running .exe or .dll, the next launch takes them.
  for (const Moved& move : moved)
    if (move.replaced) fs::remove(old_of(move.target), error);
  return {};
}

void clean_install_leftovers(const InstallPlace& place, const fs::path& app_data, const UpdateState& state) {
  const std::unique_lock busy(install_mutex(), std::try_to_lock);
  if (!busy.owns_lock()) return;
  const fs::path ready = core::path_from_utf8(state.ready_path);
  std::error_code error;
  if (place.kind == InstallKind::LinuxArchive || place.kind == InstallKind::WindowsZip) {
    const fs::path unpacked = unpack_folder(place.target);
    if (fs::exists(unpacked, error) && (state.ready_path.empty() || !inside(ready, unpacked)))
      remove_quietly(unpacked);
    std::vector<fs::path> replaced;
    for (fs::recursive_directory_iterator it(place.target, error), end; !error && it != end;
         it.increment(error))
      if (it->path().filename().native().ends_with(fs::path(std::string(kReplacedSuffix)).native()))
        replaced.push_back(it->path());
    for (const fs::path& old : replaced) fs::remove(old, error);
  }
  if (place.kind == InstallKind::AppImage) {
    const fs::path copy = copied_appimage(place.target);
    if (copy != ready && fs::exists(copy, error)) remove_quietly(copy);
  }
  // The downloads: a .part goes on while a newer version is announced; the rest goes, except the ready setup.
  const fs::path downloads = update_downloads(app_data);
  std::vector<fs::path> gone;
  for (fs::directory_iterator it(downloads, error), end; !error && it != end; it.increment(error)) {
    const bool resumed = !state.latest_version.empty() && it->path().extension() == ".part";
    if (it->path() != ready && !resumed) gone.push_back(it->path());
  }
  for (const fs::path& path : gone) remove_quietly(path);
}

std::expected<bool, Refusal> install_at_close(const fs::path& state_file, const InstallPlace& place,
                                              bool relaunching) {
  if (place.kind == InstallKind::Elsewhere) return false;
  auto read = read_update_state(state_file);  // forgets a ready version that is not newer
  if (!read) return std::unexpected(read.error());
  if (read->ready_version.empty()) return false;
  if (place.kind == InstallKind::WindowsSetup && relaunching) return false;
  const std::string version = read->ready_version;
  const fs::path ready = core::path_from_utf8(read->ready_path);
  const auto forget = [&] {
    return change_update_state(state_file, [](UpdateState& s) {
      s.ready_version.clear();
      s.ready_path.clear();
      s.ready_sha256.clear();
    });
  };
  const auto refused = [&](Refusal why) -> std::expected<bool, Refusal> {
    // Forgotten: the next launch downloads it again rather than failing at each closing.
    (void)forget();
    (void)change_update_state(state_file, [&](UpdateState& s) { s.last_error = why.detail; });
    return std::unexpected(std::move(why));
  };
  std::error_code error;
  switch (place.kind) {
    case InstallKind::AppImage: {
      if (ready != copied_appimage(place.target) || !fs::is_regular_file(ready, error))
        return refused({RefusalCode::IoFailed, i18n::tr("the prepared update is missing")});
      fs::rename(ready, place.target, error);
      if (error)
        return refused({RefusalCode::IoFailed, std::format("{} {}: {}", i18n::tr("cannot replace"),
                                                           core::to_utf8(place.target), error.message())});
      break;
    }
    case InstallKind::LinuxArchive:
    case InstallKind::WindowsZip: {
      if (!inside(ready, unpack_folder(place.target)) || !fs::is_directory(ready, error))
        return refused({RefusalCode::IoFailed, i18n::tr("the prepared update is missing")});
      if (auto replaced = replace_files(ready, place.target); !replaced) return refused(replaced.error());
      remove_quietly(unpack_folder(place.target));
      break;
    }
    case InstallKind::WindowsSetup: {
      // The setup has waited in the user's folder since the download: its hash is checked again.
      const auto hash = onnx::sha256_file(ready);
      if (!hash || *hash != read->ready_sha256)
        return refused({RefusalCode::HashMismatch,
                        i18n::tr("the downloaded update does not match the signed manifest")});
#ifdef _WIN32
      if (auto started = start_setup(ready, place.target); !started) return refused(started.error());
#else
      return refused(
          {RefusalCode::FeatureUnavailable, i18n::tr("this copy of the player cannot update itself")});
#endif
      break;
    }
    case InstallKind::Elsewhere:
      return false;
  }
  (void)forget();
  log_channel("app")->info("update: {} installed", version);  // i18n-ok: log
  return true;
}

}  // namespace kirari::app::play
