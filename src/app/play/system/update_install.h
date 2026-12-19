// Installing a player update without the user (updater.h finds it): the release file that the signed manifest
// names for this copy of the player is downloaded in the background, checked against the manifest's size and
// SHA-256, prepared beside the installed player, then put in place when the player closes. The next launch is
// the new version.
//
//   AppImage        the new .AppImage beside the old one, renamed over it at closing
//   Linux archive   kirari-linux-x64.tar.gz unpacked into <folder>/.kirari-update; at closing, its files are
//                   renamed over the installed ones (the running process keeps the old ones open)
//   Windows zip     the same with kirari-windows-x64.zip, through the system's tar.exe: Windows renames a
//                   running .exe or .dll but does not delete it, the old files go at the next launch
//   Windows setup   kirari-windows-x64-setup.exe, started silent at closing; it waits for the player to exit
//                   (tools/release/windows/kirari.iss)
// Only a copy marked by the packaging (kirari-package.txt) in a folder the user can write updates itself: a
// distribution package, Flatpak or a build tree is never touched, the player then only announces the version.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string>
#include <string_view>

#include "app/play/system/updater.h"
#include "core/types.h"
#include "core/update_manifest.h"

namespace kirari::app::play {

enum class InstallKind : std::uint8_t { Elsewhere, AppImage, LinuxArchive, WindowsZip, WindowsSetup };

struct InstallPlace {
  InstallKind kind = InstallKind::Elsewhere;
  std::filesystem::path target;  // the .AppImage file, or the player's folder
};

// Written by the packaging at the root of the archives: the manifest section that updates them.
inline constexpr std::string_view kPackageMarker = "kirari-package.txt";
// The folder the archives are unpacked into, inside the player's folder: renames stay on one volume.
inline constexpr std::string_view kUnpackFolder = ".kirari-update";
// The suffix of a replaced file, removed at the next launch.
inline constexpr std::string_view kReplacedSuffix = ".kirari-old";

// What a launch knows about its own copy; gathered by find_install_place, separate so the rules are tested.
struct InstallFacts {
  std::filesystem::path folder;  // the executable's
  std::string appimage;          // APPIMAGE (its launcher), empty outside an AppImage
  std::string marker;            // the first line of kirari-package.txt, empty without it
  bool uninstaller = false;      // unins000.exe beside the executable: installed by the setup
  bool folder_writable = false;
  bool appimage_folder_writable = false;
  bool windows = false;
};
InstallPlace install_place(const InstallFacts& facts);
InstallPlace find_install_place(const std::filesystem::path& executable);

// The manifest section that updates this kind ("linux-appimage"…); empty for Elsewhere.
std::string_view package_section(InstallKind kind);
// A release file's address: https://github.com/<repo>/releases/download/<tag>/<simple name>, nothing else.
bool package_url_allowed(std::string_view url, std::string_view repo);

// <data>/update-downloads: the downloads, resumed from one launch to the next (<data>/updates was the folder
// of the versions that applied themselves, data_dirs.h).
std::filesystem::path update_downloads(const std::filesystem::path& app_data);

// A download into a file of max_bytes at most (curl, resumed: fetch_https_package), and the unpacking of an
// archive into a folder (the system's tar). The tests give their own.
using PackageFetch = std::function<std::expected<void, Refusal>(
    std::string_view url, const std::filesystem::path& file, std::int64_t max_bytes, int max_seconds,
    const std::stop_token& stop)>;
using Unpack = std::function<std::expected<void, Refusal>(
    const std::filesystem::path& archive, const std::filesystem::path& into, const std::stop_token& stop)>;

struct PreparedUpdate {
  std::filesystem::path path;  // what the closing installs
  std::string sha256;          // the setup's, checked again before it runs; empty otherwise
};

// Downloads package into downloads (a .part goes on where it stopped), checks its size and SHA-256 against
// the manifest's, then prepares it for place: the .AppImage copied beside the old one, the archive unpacked,
// the setup left where it is.
std::expected<PreparedUpdate, Refusal> prepare_package(const core::UpdatePackage& package,
                                                       const InstallPlace& place,
                                                       const std::filesystem::path& downloads,
                                                       const PackageFetch& fetch, const Unpack& unpack,
                                                       const std::stop_token& stop);

// "Install automatically": when update.toml announces a newer version and this copy updates itself, the
// manifest is fetched and checked again, its file prepared, and update.toml names it (ready_*). The message
// for the page and the log. One download at a time in the process.
std::expected<std::string, Refusal> download_update(const std::filesystem::path& state_file,
                                                    const InstallPlace& place, const std::stop_token& stop);
std::expected<std::string, Refusal> download_update(const std::filesystem::path& state_file,
                                                    const InstallPlace& place, const std::stop_token& stop,
                                                    const UpdateFetch& fetch_manifest,
                                                    const PackageFetch& fetch_package, const Unpack& unpack);

// The files under from renamed over those under into, folders created as needed; each replaced file is first
// renamed with kReplacedSuffix, then removed if the system lets it. A failure puts back what was moved.
std::expected<void, Refusal> replace_files(const std::filesystem::path& from,
                                           const std::filesystem::path& into);

// At launch: the replaced files, an unpacked folder or a copied .AppImage that update.toml no longer names,
// and the downloads nobody resumes.
void clean_install_leftovers(const InstallPlace& place, const std::filesystem::path& app_data,
                             const UpdateState& state);

// At closing: the prepared update is put in place, and update.toml forgets it. relaunching: the player starts
// again at once; the setup, which needs the player gone, then waits for the next closing. True when an update
// was installed (or its setup started).
std::expected<bool, Refusal> install_at_close(const std::filesystem::path& state_file,
                                              const InstallPlace& place, bool relaunching);

}  // namespace kirari::app::play
