// Swapping a prepared update into the player's copy so that it can be undone (update_install.h): every file
// the new version replaces or makes obsolete is kept aside under kReplacedSuffix until the new version has
// proved itself (update_trial.h), and a journal beside the player lists what moved. Rolling back reads that
// journal; it holds after a crash in the middle of the swap, since each step is checked against the disk.
//
//   folder   <folder>/.kirari-update-journal: "R <path>" a file kept as <path>.kirari-old (replaced, or
//            obsolete: in the old kirari-files.txt and not in the new one), "A <path>" a file the new version
//            adds
//   AppImage <folder>/.<name>.kirari-old: the old image, linked (copied on a volume without links) before the
//            new one is renamed over it, so the .AppImage file is never missing
#pragma once

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/system/update_install.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::string_view kReplacedSuffix = ".kirari-old";
// A new file a rollback moved out of the way: Windows does not delete a running .exe, the next launch does.
inline constexpr std::string_view kDiscardedSuffix = ".kirari-bad";
inline constexpr std::string_view kSwapJournal = ".kirari-update-journal";
// Written by the packaging at the root of the archives: every file of the package, one per line.
inline constexpr std::string_view kFileList = "kirari-files.txt";
// The player at the root of a folder copy.
#ifdef _WIN32
inline constexpr std::string_view kExecutableName = "kirari.exe";
#else
inline constexpr std::string_view kExecutableName = "kirari";
#endif

// The files under from renamed over those under into (folders created as needed), the obsolete ones set
// aside; case_insensitive: the names of kirari-files.txt compared as Windows does. A failure puts everything
// back. An earlier swap still kept is settled first. The player goes in after the files it needs, and the
// obsolete ones leave after it: a swap cut in the middle leaves a player that starts and can undo it
// (update_trial.h), unless a library changed its interface under the same name.
std::expected<void, Refusal> swap_files(const std::filesystem::path& from, const std::filesystem::path& into,
                                        bool case_insensitive);
// The prepared image renamed over appimage, the old one kept beside it.
std::expected<void, Refusal> swap_appimage(const std::filesystem::path& prepared,
                                           const std::filesystem::path& appimage);
std::filesystem::path appimage_backup(const std::filesystem::path& appimage);

// Is a swap kept, waiting for the new version to prove itself?
bool swap_kept(const InstallPlace& place);
// The kept swap undone: the old files back in place, the new ones removed (or, running, set aside). True when
// something came back. give_back: the prepared folder the new files came from (a swap cut in the middle),
// where they return instead, for the next attempt.
std::expected<bool, Refusal> roll_back_swap(const InstallPlace& place,
                                            const std::filesystem::path& give_back = {});
// The new version proved itself: the old files kept aside go; those that do not go now join kirari-files.txt,
// for remove_set_aside.
void settle_swap(const InstallPlace& place);
// What a settled or undone swap could not remove (a running file under Windows): the files of the package
// (kirari-files.txt) with a set-aside suffix. Only those: the folder may be large, or a disk's root.
void remove_set_aside(const std::filesystem::path& folder);

// Tests only: the swap's and the rollback's renames of a path that contains text, and its removal when a swap
// is settled, fail, as for a file another process holds under Windows. Empty: none.
void fail_renames_for_tests(std::string_view text);

// What Windows lists in its installed apps, for a copy installed by the setup: the values that follow the
// version in place. Its name too: earlier setups left Inno Setup's, which holds the version installed first.
std::vector<std::pair<std::string_view, std::string>> listed_values(std::string_view version);
// Written there; nothing elsewhere.
void set_listed_version(const InstallPlace& place, std::string_view version);

}  // namespace kirari::app::play
