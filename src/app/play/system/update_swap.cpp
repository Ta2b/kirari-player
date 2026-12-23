// Swapping a prepared update in, and undoing it (interface in update_swap.h).
#include "app/play/system/update_swap.h"

#include <algorithm>
#include <format>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "app/play/i18n/i18n.h"
#include "app/play/system/default_player.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

fs::path with_suffix(const fs::path& path, std::string_view suffix) {
  fs::path out = path;
  out += std::string(suffix);
  return out;
}

bool present(const fs::path& path) {
  std::error_code error;
  return fs::symlink_status(path, error).type() != fs::file_type::not_found;
}

// A relative path with / whatever the system: the form of the journal and of kirari-files.txt.
std::string generic_name(const fs::path& relative) {
  std::string name = core::to_utf8(relative);
#ifdef _WIN32
  std::ranges::replace(name, '\\', '/');
#endif
  return name;
}

fs::path journal_of(const fs::path& folder) {
  return folder / std::string(kSwapJournal);
}

// --- Journal ---

struct Entry {
  bool replaced = false;  // R: kept as <path>.kirari-old; A: added
  fs::path relative;
};

// A path of the journal or of kirari-files.txt: relative, without "..", not one of the update's own files.
bool safe_relative(const fs::path& relative) {
  if (relative.empty() || relative.is_absolute() || relative.has_root_name()) return false;
  return std::ranges::none_of(relative, [](const fs::path& part) {
    const std::string text = core::to_utf8(part);
    return text.empty() || text == "." || text == ".." || text.starts_with(".kirari-");
  });
}

std::string format_journal(const std::vector<Entry>& entries) {
  std::string text;
  for (const Entry& entry : entries)
    text += std::format("{} {}\n", entry.replaced ? 'R' : 'A', generic_name(entry.relative));
  return text;
}

std::vector<Entry> read_journal(const fs::path& folder) {
  std::vector<Entry> entries;
  const auto text = core::read_text_file(journal_of(folder));
  if (!text) return entries;
  for (std::string_view line : core::split(*text, '\n')) {
    line = core::trim(line);
    if (line.size() < 3 || (line[0] != 'R' && line[0] != 'A') || line[1] != ' ') continue;
    const fs::path relative = core::path_from_utf8(line.substr(2));
    if (safe_relative(relative)) entries.push_back({.replaced = line[0] == 'R', .relative = relative});
  }
  return entries;
}

// The files of a package (kirari-files.txt), as written.
std::set<std::string> file_list(const fs::path& folder) {
  std::set<std::string> names;
  const auto text = core::read_text_file(folder / std::string(kFileList));
  if (!text) return names;
  for (std::string_view line : core::split(*text, '\n')) {
    const std::string_view name = core::trim(line);
    if (name.empty() || !safe_relative(core::path_from_utf8(name))) continue;
    names.emplace(name);
  }
  return names;
}

// The form a name is compared in: lower case on a case-insensitive file system (Windows).
std::string compared_name(std::string_view name, bool case_insensitive) {
  return case_insensitive ? core::ascii_lower(name) : std::string(name);
}

// --- Moves ---

std::string& failing_renames() {
  static std::string text;
  return text;
}

bool held_for_tests(const fs::path& path) {
  return !failing_renames().empty() &&
         core::to_utf8(path.generic_u8string()).find(failing_renames()) != std::string::npos;
}

std::error_code move_file(const fs::path& from, const fs::path& to) {
  if (held_for_tests(from)) return std::make_error_code(std::errc::permission_denied);
  return core::rename_retrying(from, to);
}

// --- Rollback of a folder ---

// Files set aside that a rollback or a settled swap could not remove (running or held under Windows) join the
// package's list: the next launch and the uninstaller remove them (remove_set_aside, kirari.iss).
void list_leftovers(const fs::path& folder, const std::vector<fs::path>& leftovers) {
  if (leftovers.empty()) return;
  const std::set<std::string> listed = file_list(folder);
  std::string text = core::read_text_file(folder / std::string(kFileList)).value_or(std::string());
  if (!text.empty() && !text.ends_with('\n')) text += '\n';
  for (const fs::path& relative : leftovers)
    if (!listed.contains(generic_name(relative))) text += generic_name(relative) + "\n";
  std::ignore = core::write_text_atomically(folder / std::string(kFileList), text);
}

// Each entry checked against the disk: a step the swap never reached is left as it is. A file that cannot
// come back leaves the new one in place, so that none is missing until the next attempt.
// give_back: the prepared tree the new files came from. They return to it, so the next attempt finds it
// whole.
std::expected<bool, Refusal> roll_back_folder(const fs::path& folder, const fs::path& give_back) {
  const std::vector<Entry> entries = read_journal(folder);
  bool restored = false;
  std::vector<std::pair<fs::path, fs::path>> discarded;  // relative, set-aside path
  std::error_code error;
  // The new files this attempt set aside go, even when it stops halfway: the next attempt skips their
  // entries.
  const auto clear_discarded = [&] {
    std::vector<fs::path> leftovers;
    for (const auto& [relative, aside] : discarded) {
      if (!give_back.empty() && !move_file(aside, give_back / relative)) continue;
      remove_quietly(aside);
      if (present(aside)) leftovers.push_back(relative);
    }
    list_leftovers(folder, leftovers);
  };
  for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
    const fs::path target = folder / it->relative;
    const fs::path old = with_suffix(target, kReplacedSuffix);
    if (it->replaced && !present(old)) continue;
    // The new file out of the way first: Windows renames a running file, it does not replace it.
    fs::path aside;
    if (present(target)) {
      aside = with_suffix(target, kDiscardedSuffix);
      remove_quietly(aside);
      error = move_file(target, aside);
      if (error) {
        clear_discarded();
        return io_refusal(i18n::tr("cannot restore"), target, error);
      }
    }
    error.clear();
    if (it->replaced) error = move_file(old, target);
    if (error) {
      if (!aside.empty()) std::ignore = move_file(aside, target);
      clear_discarded();
      return io_refusal(i18n::tr("cannot restore"), target, error);
    }
    if (!aside.empty()) discarded.emplace_back(it->relative, aside);
    restored = restored || it->replaced;
  }
  clear_discarded();
  fs::remove(journal_of(folder), error);
  return restored || !discarded.empty();
}

void settle_folder(const fs::path& folder) {
  std::vector<fs::path> leftovers;
  for (const Entry& entry : read_journal(folder)) {
    if (!entry.replaced) continue;
    const fs::path old = with_suffix(folder / entry.relative, kReplacedSuffix);
    if (!held_for_tests(old)) remove_quietly(old);
    if (present(old)) leftovers.push_back(entry.relative);
  }
  list_leftovers(folder, leftovers);
  std::error_code ignored;
  fs::remove(journal_of(folder), ignored);
}

}  // namespace

// --- Swap ---

std::expected<void, Refusal> swap_files(const fs::path& from, const fs::path& into, bool case_insensitive) {
  if (present(journal_of(into))) settle_folder(into);
  std::error_code error;
  std::vector<fs::path> folders;
  std::vector<Entry> entries;
  std::set<std::string> incoming;
  for (fs::recursive_directory_iterator it(from, error), end; !error && it != end; it.increment(error)) {
    const fs::path relative = it->path().lexically_relative(from);
    if (fs::is_directory(it->symlink_status())) {
      folders.push_back(relative);
      continue;
    }
    entries.push_back({.replaced = present(into / relative), .relative = relative});
    incoming.insert(compared_name(generic_name(relative), case_insensitive));
  }
  if (error) return io_refusal(i18n::tr("cannot read"), from, error);
  // Obsolete: listed by the installed package, absent from the new one. A copy without a list loses nothing.
  std::vector<fs::path> obsolete;
  // Compared in the file system's form, moved and journaled under the name as written.
  for (const std::string& name : file_list(into)) {
    const fs::path relative = core::path_from_utf8(name);
    if (incoming.contains(compared_name(name, case_insensitive)) || !present(into / relative) ||
        fs::is_directory(into / relative, error))
      continue;
    obsolete.push_back(relative);
    entries.push_back({.replaced = true, .relative = relative});
  }
  // What the old player does not know, what the new one replaces, the player, and only then what the old one
  // alone needed: whatever the moment of a cut, the player in place finds the libraries it names.
  const auto turn = [&](const Entry& entry) {
    if (std::ranges::contains(obsolete, entry.relative)) return 3;
    if (generic_name(entry.relative) == kExecutableName) return 2;
    return entry.replaced ? 1 : 0;
  };
  std::ranges::stable_sort(entries, {}, turn);
  for (const fs::path& relative : folders) {
    fs::create_directories(into / relative, error);
    if (error) return io_refusal(i18n::tr("cannot write"), into / relative, error);
  }
  // The journal before the first move: a crash in the middle is undone at the next launch.
  if (auto written = core::write_text_atomically(journal_of(into), format_journal(entries)); !written)
    return std::unexpected(written.error());
  const auto failed = [&](const fs::path& path) -> std::expected<void, Refusal> {
    const Refusal why = io_refusal(i18n::tr("cannot replace"), path, error).error();
    if (auto undone = roll_back_folder(into, from); !undone)
      log_channel("app")->error("update: rollback: {}", undone.error().detail);  // i18n-ok: log
    return std::unexpected(why);
  };
  for (const Entry& entry : entries) {
    const fs::path target = into / entry.relative;
    if (entry.replaced) {
      const fs::path old = with_suffix(target, kReplacedSuffix);
      remove_quietly(old);
      error = move_file(target, old);
      if (error) return failed(target);
    }
    if (std::ranges::contains(obsolete, entry.relative)) continue;
    error = move_file(from / entry.relative, target);
    if (error) return failed(target);
  }
  // The renames on disk before the caller records the swap as done: a power cut in the seconds that follow
  // would otherwise leave that record, and only a part of the files.
  std::set<fs::path> touched;
  for (const Entry& entry : entries) touched.insert((into / entry.relative).parent_path());
  for (const fs::path& folder : touched) core::sync_directory(folder);
  return {};
}

fs::path appimage_backup(const fs::path& appimage) {
  return appimage.parent_path() / std::format(".{}{}", core::to_utf8(appimage.filename()), kReplacedSuffix);
}

std::expected<void, Refusal> swap_appimage(const fs::path& prepared, const fs::path& appimage) {
  const fs::path backup = appimage_backup(appimage);
  remove_quietly(backup);
  std::error_code error;
  fs::create_hard_link(appimage, backup, error);
  if (error) {
    // No links on this volume (exFAT, FUSE): a full copy, under a temporary name until it is complete, so a
    // copy cut halfway is never taken for the backup.
    fs::path partial = backup;
    partial += ".kirari-part";
    error.clear();
    fs::copy_file(appimage, partial, fs::copy_options::overwrite_existing, error);
    if (!error) error = core::sync_file(partial);
    if (!error) error = core::rename_retrying(partial, backup);
    if (error) {
      remove_quietly(partial);
      return io_refusal(i18n::tr("cannot write"), backup, error);
    }
  }
  error = core::rename_retrying(prepared, appimage);
  if (error) {
    remove_quietly(backup);
    return io_refusal(i18n::tr("cannot replace"), appimage, error);
  }
  return {};
}

// --- Kept swap ---

bool swap_kept(const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage) return present(appimage_backup(place.target));
  return folder_kind(place.kind) && present(journal_of(place.target));
}

std::expected<bool, Refusal> roll_back_swap(const InstallPlace& place, const fs::path& give_back) {
  if (place.kind == InstallKind::AppImage) {
    const fs::path backup = appimage_backup(place.target);
    if (!present(backup)) return false;
    // A swap cut between the link and the rename: the backup is the image in place, nothing to bring back.
    std::error_code same_error;
    if (fs::equivalent(backup, place.target, same_error)) {
      remove_quietly(backup);
      return false;
    }
    if (const std::error_code error = move_file(backup, place.target))
      return io_refusal(i18n::tr("cannot restore"), place.target, error);
    return true;
  }
  if (!folder_kind(place.kind) || !present(journal_of(place.target))) return false;
  return roll_back_folder(place.target, give_back);
}

void settle_swap(const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage) remove_quietly(appimage_backup(place.target));
  if (folder_kind(place.kind)) settle_folder(place.target);
}

void fail_renames_for_tests(std::string_view text) {
  failing_renames() = std::string(text);
}

void remove_set_aside(const fs::path& folder) {
  for (const std::string& name : file_list(folder)) {
    const fs::path file = folder / core::path_from_utf8(name);
    for (const std::string_view suffix : {kReplacedSuffix, kDiscardedSuffix}) {
      const fs::path aside = with_suffix(file, suffix);
      if (present(aside)) remove_quietly(aside);
    }
  }
}

std::vector<std::pair<std::string_view, std::string>> listed_values(std::string_view version) {
  return {{"DisplayName", std::string(kAppName)}, {"DisplayVersion", std::string(version)}};
}

void set_listed_version(const InstallPlace& place, std::string_view version) {
#ifdef _WIN32
  if (place.kind != InstallKind::WindowsSetup || version.empty()) return;
  // The key the setup writes (tools/release/windows/kirari.iss: AppId, an installation for the user).
  const wchar_t* const key =
      L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{6F1D2B7A-3C4E-4D5A-9B8E-1A2C3D4E5F60}_is1";
  HKEY opened = nullptr;
  if (RegOpenKeyExW(HKEY_CURRENT_USER, key, 0, KEY_SET_VALUE, &opened) != ERROR_SUCCESS) return;
  for (const auto& [name, text] : listed_values(version)) {
    const std::wstring value = core::path_from_utf8(name).native();
    const std::wstring data = core::path_from_utf8(text).native();
    RegSetValueExW(opened, value.c_str(), 0, REG_SZ, reinterpret_cast<const BYTE*>(data.c_str()),
                   static_cast<DWORD>((data.size() + 1) * sizeof(wchar_t)));
  }
  RegCloseKey(opened);
#else
  static_cast<void>(place);
  static_cast<void>(version);
#endif
}

}  // namespace kirari::app::play
