// Installing a player update without the user (updater.h finds it): the release file that the signed manifest
// names for this copy of the player is downloaded in the background, checked against the manifest's size and
// SHA-256, prepared beside the installed player, then put in place when the player closes. The next launch is
// the new version.
//
//   AppImage        the new .AppImage beside the old one, renamed over it at closing (the old one kept)
//   Linux archive   kirari-linux-x64.tar.gz unpacked into <folder>/.kirari-update/<version>; at closing, its
//                   files are renamed over the installed ones (update_swap.h)
//   Windows zip     the same with kirari-windows-x64.zip, through the system's tar.exe: Windows renames a
//                   running .exe or .dll, the old files go once the new version has proved itself
//   Windows setup   the copy installed by kirari-windows-x64-setup.exe: updated from the zip like the zip's
//                   copy, then the version Windows lists in its installed apps follows. No setup runs, so a
//                   player started again during the installation meets no half-installed folder.
// Only a copy marked by the packaging (kirari-package.txt) in a folder the user can write updates itself: a
// distribution package, Flatpak or a build tree is never touched, the player then only announces the version.
//
// A new version that does not start does not stay: at closing, the swapped player must answer --version
// (update_selftest), otherwise the old files come back at once; then, two launches that end before playing a
// video bring the old version back too (update_trial.h). Either way that version is set aside until a newer
// one.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>

#include "app/play/system/update_choice.h"
#include "app/play/system/updater.h"
#include "core/types.h"
#include "core/update_manifest.h"
#include "onnx/key_lock.h"

namespace kirari::app::play {

enum class InstallKind : std::uint8_t { Elsewhere, AppImage, LinuxArchive, WindowsZip, WindowsSetup };

struct InstallPlace {
  InstallKind kind = InstallKind::Elsewhere;
  std::filesystem::path target;  // the .AppImage file, or the player's folder
};

// Shared by the update's files (update_swap.cpp): a copy that is a folder (archive, zip, setup), a path
// removed without a word, and an input/output refusal that names the path.
bool folder_kind(InstallKind kind);
void remove_quietly(const std::filesystem::path& path);
std::unexpected<Refusal> io_refusal(std::string_view what, const std::filesystem::path& path,
                                    const std::error_code& error);

// Written by the packaging at the root of the archives: the manifest section that updates them.
inline constexpr std::string_view kPackageMarker = "kirari-package.txt";
// The folder the archives are unpacked into, inside the player's folder: renames stay on one volume.
inline constexpr std::string_view kUnpackFolder = ".kirari-update";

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
// find_install_place, gathered once per process and kept: the closing then writes no probe file in the
// player's folder, and a disk full at that moment does not turn the copy into Elsewhere.
InstallPlace launch_install_place(const std::filesystem::path& executable);

// The manifest section that updates this kind ("linux-appimage"…); empty for Elsewhere. The setup's copy
// takes the zip's.
std::string_view package_section(InstallKind kind);
// A release file's address: https://github.com/<repo>/releases/download/<tag>/<simple name>, nothing else.
bool package_url_allowed(std::string_view url, std::string_view repo);
// The executable the closing swaps in: the .AppImage, or kirari[.exe] in the player's folder.
std::filesystem::path installed_executable(const InstallPlace& place);

// <local data>/update-downloads (data_dirs.h: %LOCALAPPDATA% under Windows, not the roaming profile): one
// folder per version, resumed from one launch to the next (<data>/updates was the folder of the versions that
// applied themselves).
std::filesystem::path update_downloads(const std::filesystem::path& app_data);

// A download into a file of max_bytes at most (curl, resumed: fetch_https_package), and the unpacking of an
// archive into a folder (the system's tar). The tests give their own. background: during playback, the
// download is bounded in rate.
using PackageFetch = std::function<std::expected<void, Refusal>(
    std::string_view url, const std::filesystem::path& file, std::int64_t max_bytes, int max_seconds,
    bool background, const std::stop_token& stop)>;
using Unpack = std::function<std::expected<void, Refusal>(
    const std::filesystem::path& archive, const std::filesystem::path& into, const std::stop_token& stop)>;
// The swapped player started once (update_selftest.h): it must answer for this version.
using SelfTest = std::function<std::expected<void, Refusal>(const std::filesystem::path& executable,
                                                            std::string_view version)>;

// What a download in progress has written, for the page: read while the updates thread fills it.
struct DownloadProgress {
  std::string version;
  std::int64_t done = 0;
  std::int64_t total = 0;
};
std::optional<DownloadProgress> download_progress();

// Downloads package into downloads/<version> (a .part goes on where it stopped), checks its size and SHA-256
// against the manifest's. A file already complete from an earlier launch is checked again, not downloaded.
std::expected<std::filesystem::path, Refusal> fetch_package(const core::UpdatePackage& package,
                                                            std::string_view version,
                                                            const std::filesystem::path& downloads,
                                                            const PackageFetch& fetch, bool background,
                                                            const std::stop_token& stop);

struct PreparedUpdate {
  std::filesystem::path path;  // what the closing installs
  std::string sha256;          // the AppImage's, checked again before the swap; empty for a folder
};

// The downloaded file prepared for place: the .AppImage copied beside the old one under a name of its own
// version, the archive unpacked into <folder>/.kirari-update/<version>. A preparation cut halfway leaves
// nothing that the closing would take for ready.
std::expected<PreparedUpdate, Refusal> prepare_package(const std::filesystem::path& file,
                                                       std::string_view sha256, std::string_view version,
                                                       const InstallPlace& place, const Unpack& unpack,
                                                       const std::stop_token& stop);

// The refusal of a copy whose volume has no room for the update once prepared (unpacked, or the new
// .AppImage beside the old one): told before the download, not when the player closes.
std::optional<Refusal> lacking_install_space(const core::UpdatePackage& package, const InstallPlace& place);

// How download_update may go about it.
struct DownloadWhen {
  // A video plays, read again before each step: the download is bounded in rate and the unpacking waits for
  // the end of the video or the restart. Empty: no video.
  std::function<bool()> playing;
  // Asked by the user ("Install now"): without the wait after a failure, and a version refused here is tried
  // again.
  bool manual = false;
  // The channel chosen in the settings: whose manifest names the file.
  UpdateChannel channel = UpdateChannel::Stable;
};

// When update.toml announces a newer version and this copy updates itself, the manifest is fetched and
// checked again, its file downloaded (fetched_*), then prepared (ready_*): at launch (update_screen.h) or
// from "Install now" (General > Application), never on its own. After a failure, the same version waits
// (retry_after_unix), longer each time; a version that did not start here (refused_version) is not downloaded
// again. The message for the page and the log. One download at a time in the process.
std::expected<std::string, Refusal> download_update(const std::filesystem::path& state_file,
                                                    const InstallPlace& place, const DownloadWhen& when,
                                                    const std::stop_token& stop);
std::expected<std::string, Refusal> download_update(const std::filesystem::path& state_file,
                                                    const InstallPlace& place, const DownloadWhen& when,
                                                    const std::stop_token& stop,
                                                    const UpdateFetch& fetch_manifest,
                                                    const PackageFetch& fetch_package, const Unpack& unpack);

// Between the player's processes (the one closing and installing, one started again meanwhile): the
// installation, the preparation, the cleaning and a launch's trial hold <data>/update-install.lock. wait:
// up to kInstallLockWait, otherwise CacheBusy at once. The closing player takes it before it lets the single
// instance go (main.cpp), and keeps it through the end of the trial and the installation.
inline constexpr std::chrono::minutes kInstallLockWait{3};
std::expected<onnx::KeyLock, Refusal> lock_install(const std::filesystem::path& app_data, bool wait);

// The wait after the n-th failure for one version: one hour, then four, then a day.
std::int64_t retry_delay_seconds(int failures);

// At launch: unpacked folders and copied .AppImages that update.toml no longer names, the files a rollback
// set aside, what an .AppImage renamed or removed left beside it (its old image, its trial), and the
// downloads of other versions. An update.toml that does not read says nothing of them:
// they stay for a later launch.
void clean_install_leftovers(const InstallPlace& place, const std::filesystem::path& state_file);

// The prepared update of this copy that update.toml names (ready_*), while it is still there; empty without
// one, or for another copy's. prepared_whole: with every file its package lists.
std::filesystem::path prepared_here(const UpdateState& state, const InstallPlace& place);
bool prepared_whole(const std::filesystem::path& ready, const InstallPlace& place);

// This copy is in trial, or an installation or a rollback of it is unfinished (update_record.h): nothing goes
// over it before. installs_at_close: something to install over this copy at closing, not blocked; a
// preparation that has not run yet (fetched only) counts, the closing does it.
bool blocked_here(const InstallPlace& place);
bool installs_at_close(const UpdateState& state, const InstallPlace& place);
// "Remind me later" still holds for the version announced (UpdateState::remind_version).
bool reminded_later(const UpdateState& state, std::int64_t now_unix);

// What the launch screen does once the check is done (update_screen.h), in this order: nothing in "Never",
// without a newer version, for a copy the player cannot replace (system package: playback only announces it),
// or over a version still in trial; in "Install automatically", the installation if install_due; in "Ask
// before installing", the offer, unless that version was skipped, put off by "Remind me later", or did not
// start here (refused_version).
enum class LaunchStep : std::uint8_t { Nothing, Offer, Install };
LaunchStep launch_step(const UpdateState& state, UpdateMode mode, const InstallPlace& place,
                       std::int64_t now_unix);

// A newer version this copy can take at launch without being asked: neither refused here, nor waiting after a
// failure (download_update's rules outside "Check now"), nor to download while the last check got no answer
// (check_unanswered): the launch does not wait on a network known to be away. The updates thread checks again
// in the background, and the launch after an answer installs.
bool install_due(const UpdateState& state, const InstallPlace& place, std::int64_t now_unix);
// An installation at launch that did not get ready: does the screen say why, the video waiting for an answer?
// Always for one the user asked for ("Install now"). In "Install automatically", not for a download that did
// not come through (curl_failure: no network, no answer, a cut): nothing to decide, a later launch tries
// again.
bool failure_holds_launch(const Refusal& why, bool asked);

// A download left unprepared by a video (DownloadWhen::playing), prepared now that no video plays: the
// updates thread calls it, so the closing of "Restart to install" only swaps the files. Nothing to do,
// another process installing, or this process busy with its own download: nothing happens, the next round
// tries again.
std::expected<void, Refusal> prepare_downloaded(const std::filesystem::path& state_file,
                                                const InstallPlace& place, const std::stop_token& stop);
std::expected<void, Refusal> prepare_downloaded(const std::filesystem::path& state_file,
                                                const InstallPlace& place, const std::stop_token& stop,
                                                const Unpack& unpack);

// A restart asked to install (UpdateState::install_asked) a download that a video left unprepared.
bool asked_unprepared(const UpdateState& state, const InstallPlace& place);
// It is prepared before the window goes (prepare_asked_update, update_screen.h): what the updates thread is
// preparing is waited for, not done twice, and no delay holds it, the user asked. Another process
// installing: left to the closing, which waits for it.
std::expected<void, Refusal> prepare_asked(const std::filesystem::path& state_file, const InstallPlace& place,
                                           const std::stop_token& stop);
std::expected<void, Refusal> prepare_asked(const std::filesystem::path& state_file, const InstallPlace& place,
                                           const std::stop_token& stop, const Unpack& unpack);

// At the closing of a restart the user asked for (update_thread.h): the prepared update (or the downloaded
// file, prepared now, if nothing could prepare it before) is put in place and tried (self_test);
// update.toml forgets it, the copy keeps the trial (update_trial.h). A swap or a trial that fails puts the
// old files back. Nothing goes over a version of this copy still in trial or a swap still kept. True when an
// update was installed. held: the install lock, taken by the caller; without it, it is taken here.
std::expected<bool, Refusal> install_at_close(const std::filesystem::path& state_file,
                                              const InstallPlace& place, const onnx::KeyLock& held,
                                              const SelfTest& self_test, const Unpack& unpack);
std::expected<bool, Refusal> install_at_close(const std::filesystem::path& state_file,
                                              const InstallPlace& place, const SelfTest& self_test,
                                              const Unpack& unpack);

// The closing's rule: only a restart the user asked for installs (UpdateState::install_asked, set by the
// launch screen or "Restart to install"); any closing clears the request, so that a later one installs
// nothing unasked. True when an update was installed.
std::expected<bool, Refusal> install_if_asked(const std::filesystem::path& state_file,
                                              const InstallPlace& place, bool restarting,
                                              const onnx::KeyLock& held);
std::expected<bool, Refusal> install_if_asked(const std::filesystem::path& state_file,
                                              const InstallPlace& place, bool restarting,
                                              const onnx::KeyLock& held, const SelfTest& self_test,
                                              const Unpack& unpack);

// The preparation was refused, or the closing could not take the install lock (why): an installation asked
// for by a player that restarts is said to have failed at the next video, and the request goes in any case.
// version: the one asked for, which a preparation that found the download changed no longer leaves in
// update.toml; empty, read there.
void install_held_back(const std::filesystem::path& state_file, bool restarting, const Refusal& why,
                       std::string version = {});

}  // namespace kirari::app::play
