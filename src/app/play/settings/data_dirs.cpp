// The data folders: local folder, moves from an earlier version and purges at launch; the contract is in
// data_dirs.h.
#include "app/play/settings/data_dirs.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>

#include "app/play/bench/machine_calibration.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

#ifdef _WIN32
#include <shlobj.h>
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Local folder for heavy data ---

namespace {

// What goes local: the built engines (engines), the engine packages (backends), the downloaded (models) and
// derived (modeles) models, the downloads in progress, the LUTs, the plan cache and the shader cache. The
// rest (play.toml, settings.toml, calibration.toml) stays roaming. The log is local from the start (main.cpp:
// open_journal).
constexpr std::array<std::string_view, 8> kHeavy{"engines",   "backends", "models", "modeles",
                                                 "downloads", "luts",     "plans",  "shaders.cache"};

// The first bytes of a file (at most `count`), empty if it cannot be read.
std::string head_of(const std::filesystem::path& file, std::size_t count) {
  std::ifstream in(file, std::ios::binary);
  std::string text(count, '\0');
  in.read(text.data(), static_cast<std::streamsize>(count));
  text.resize(static_cast<std::size_t>(std::max<std::streamsize>(in.gcount(), 0)));
  return text;
}

// "1.2.0", "v0.9.1-rc2": an update version folder.
bool version_name(std::string_view name) {
  if (name.starts_with('v')) name.remove_prefix(1);
  return !name.empty() && std::isdigit(static_cast<unsigned char>(name.front())) != 0 &&
         std::ranges::all_of(name, [](char c) {
           return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' || c == '-';
         });
}

// The updates/ folder of the versions that applied themselves: nothing but versions, extract and previous. A
// walk that fails recognises nothing: nothing goes. signed_by_updater: in a folder shared with other programs
// (~/.local/share, %APPDATA%), version names alone ("2.1") prove nothing; "extract" or "previous" is needed,
// which only the old player put there.
bool update_leftovers(const std::filesystem::path& updates, bool signed_by_updater = false) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (!fs::is_directory(updates, error)) return false;
  fs::directory_iterator it(updates, error);
  bool signed_here = false;
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (!it->is_directory(error) || !(name == "extract" || name == "previous" || version_name(name)))
      return false;
    signed_here = signed_here || name == "extract" || name == "previous";
  }
  return !error && (signed_here || !signed_by_updater);
}

}  // namespace

std::filesystem::path local_data(const std::filesystem::path& roaming) {
#ifdef _WIN32
  // Without a roaming folder (SDL found none), %LOCALAPPDATA% itself would become the heavy folder, and the
  // engine and package purges would sweep that shared folder.
  if (roaming.empty()) return {};
  PWSTR found = nullptr;
  if (SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &found) == S_OK && found) {
    std::filesystem::path local(found);
    CoTaskMemFree(found);
    // The name of SDL's folder ("kirari\", trailing separator included).
    std::filesystem::path pref = roaming;
    if (!pref.has_filename()) pref = pref.parent_path();
    if (pref.filename().empty()) return roaming;
    local /= pref.filename();
    std::error_code made;
    std::filesystem::create_directories(local, made);
    if (!made) return local;
  } else if (found) {
    CoTaskMemFree(found);
  }
#endif
  return roaming;
}

// --- Settings folder ---

std::filesystem::path prefs_dir() {
  char* pref = SDL_GetPrefPath("", std::string(kDataName).c_str());
  const std::filesystem::path data = pref != nullptr ? core::path_from_utf8(pref) : std::filesystem::path();
  SDL_free(pref);
  return data;
}

// --- The data of the player's first name ---

namespace {

void adopt_ajp_dir(std::filesystem::path folder, std::vector<std::string>& said) {
  namespace fs = std::filesystem;
  constexpr std::string_view kFirstName = "ajp";
  if (!folder.empty() && !folder.has_filename()) folder = folder.parent_path();  // SDL's trailing separator
  if (folder.empty()) return;
  const fs::path old_parent = folder.parent_path() / kFirstName;
  const fs::path old = old_parent / kFirstName;
  std::error_code error;
  if (!fs::is_directory(old, error) || !fs::is_empty(folder, error) || error) return;
  fs::remove(folder, error);  // Windows does not rename over a folder, even empty
  if (!error) fs::rename(old, folder, error);
  if (error) {
    std::error_code made;
    fs::create_directories(folder, made);                           // the player expects it
    constexpr std::string_view kKept = "{}: not moved to {} ({})";  // i18n-ok: log
    said.push_back(std::format(kKept, core::to_utf8(old), core::to_utf8(folder), error.message()));
    return;
  }
  said.push_back(std::format("{} moved to {}", core::to_utf8(old), core::to_utf8(folder)));  // i18n-ok: log
  if (fs::is_empty(old_parent, error) && !error) fs::remove(old_parent, error);
}

}  // namespace

std::vector<std::string> adopt_ajp_data(const std::filesystem::path& data) {
  std::vector<std::string> said;
  adopt_ajp_dir(data, said);
  if (const std::filesystem::path local = local_data(data); local != data) adopt_ajp_dir(local, said);
  return said;
}

// --- Moves to the local folder and the cache ---

namespace {

// The entries that can be rebuilt without losing anything: they go into the cache folder.
constexpr std::array<std::string_view, 4> kCaches{"engines", "modeles", "plans", "shaders.cache"};

// The rename failed because the target is on another volume (EXDEV; ERROR_NOT_SAME_DEVICE, 17, under Windows,
// in case the library does not translate it).
bool cross_volume(const std::error_code& error) {
  if (error == std::errc::cross_device_link) return true;
#ifdef _WIN32
  return error.category() == std::system_category() && error.value() == 17;
#else
  return false;
#endif
}

// Kept: personal data, copied to another volume. Rebuilt: caches and diagnostics that the player makes again;
// to another volume the source is removed instead of copied (several GB before the window, for nothing), and
// a source left beside a target already there is a leftover of an earlier move, removed.
enum class Entries : std::uint8_t { Kept, Rebuilt };

int move_entries(const std::filesystem::path& from, const std::filesystem::path& to,
                 std::span<const std::string_view> names, const std::function<void(const std::string&)>& said,
                 Entries kind) {
  namespace fs = std::filesystem;
  if (from.empty() || to.empty()) return 0;
  std::error_code same;
  if (fs::equivalent(from, to, same)) return 0;
  const auto say = [&](const std::string& line) {
    if (said) said(line);
  };
  int moved = 0;
  for (const std::string_view name : names) {
    const fs::path source = from / name;
    const fs::path target = to / name;
    fs::path staging = target;
    staging += ".migration";
    std::error_code error;
    // A cache among the heavy data is rebuilt too.
    const bool rebuilt = kind == Entries::Rebuilt || std::ranges::contains(kCaches, name);
    // An interrupted copy (process killed, power cut) only leaves ".migration": once removed, the copy starts
    // again.
    if (fs::exists(staging, error)) fs::remove_all(staging, error);
    if (!fs::exists(source, error)) continue;
    // The target only exists whole (renamed once copied): it is never overwritten. Beside it, a rebuilt
    // source is what an earlier move could not remove, or what an older player made again.
    if (fs::exists(target, error)) {
      if (rebuilt && fs::remove_all(source, error) > 0 && !error) {
        constexpr std::string_view kLeftover = "{} removed, {} already has it";  // i18n-ok: log
        say(std::format(kLeftover, core::to_utf8(source), core::to_utf8(to)));
      } else if (!rebuilt) {
        // A kept entry (models, downloads) is never merged: the one left behind is said, not silently kept
        // in a roaming profile.
        constexpr std::string_view kLeft = "{} left in {} (already in {})";  // i18n-ok: log
        say(std::format(kLeft, name, core::to_utf8(from), core::to_utf8(to)));
      }
      continue;
    }
    fs::create_directories(to, error);
    fs::rename(source, target, error);
    if (error) {
      // Only another volume justifies copying a kept entry (models, downloads, LUTs): a rename refused for
      // another reason (file open under Windows, permissions) is reported and retried at the next launch,
      // instead of freezing startup on a copy.
      if (!cross_volume(error)) {
        constexpr std::string_view kBlocked = "{}: not moved to {} ({})";  // i18n-ok: log
        say(std::format(kBlocked, core::to_utf8(source), core::to_utf8(to), error.message()));
        continue;
      }
      if (rebuilt) {
        error.clear();
        fs::remove_all(source, error);
        constexpr std::string_view kDropped = "{}: on another volume than {}, removed ({})";  // i18n-ok: log
        say(std::format(kDropped, core::to_utf8(source), core::to_utf8(to),
                        error ? error.message() : "rebuilt there when needed"));
        continue;
      }
      // Another volume: full copy alongside, then a rename on the target's volume; the source only goes
      // afterwards. A refused copy is removed, the old folder still serves. Announced before (it runs
      // before the window), its duration reported after.
      constexpr std::string_view kCopying = "{}: rename refused ({}), copy to {}";  // i18n-ok: log
      say(std::format(kCopying, core::to_utf8(source), error.message(), core::to_utf8(to)));
      const auto copy_from = std::chrono::steady_clock::now();
      error.clear();
      fs::copy(source, staging, fs::copy_options::recursive, error);
      constexpr std::string_view kCopied = "{}: copied in {} s";  // i18n-ok: log
      say(std::format(
          kCopied, core::to_utf8(source),
          std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - copy_from)
              .count()));
      if (!error) fs::rename(staging, target, error);
      if (error) {
        std::error_code ignored;
        fs::remove_all(staging, ignored);
        constexpr std::string_view kRefused = "{}: not moved to {} ({})";  // i18n-ok: log
        say(std::format(kRefused, core::to_utf8(source), core::to_utf8(to), error.message()));
        continue;
      }
      fs::remove_all(source, error);  // a leftover is no longer used: the full copy is read
    }
    ++moved;
    constexpr std::string_view kMoved = "{} moved to {}";  // i18n-ok: log
    say(std::format(kMoved, core::to_utf8(source), core::to_utf8(target)));
  }
  return moved;
}

// The log, its parts and the kept sessions (main.cpp), the minidumps and the bench sequence are rebuilt or
// thrown away: they do not travel with the roaming profile.
constexpr std::array<std::string_view, 14> kDiagnostics{
    "kirari.log",     "kirari.log.1",   "kirari.log.2",   "kirari.log.3", "kirari.1.log",
    "kirari.1.log.1", "kirari.1.log.2", "kirari.1.log.3", "kirari.2.log", "kirari.2.log.1",
    "kirari.2.log.2", "kirari.2.log.3", "crashes",        kBenchClipName};

}  // namespace

int move_diagnostics(const std::filesystem::path& from, const std::filesystem::path& to,
                     const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kDiagnostics, said, Entries::Rebuilt);
}

int move_heavy_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kHeavy, said, Entries::Kept);
}

int move_cache_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kCaches, said, Entries::Rebuilt);
}

std::filesystem::path cache_data([[maybe_unused]] const std::filesystem::path& home,
                                 const std::filesystem::path& heavy,
                                 [[maybe_unused]] const std::filesystem::path& xdg_cache) {
#if defined(__linux__)
  if (home.empty()) return heavy;
  if (xdg_cache.is_absolute()) return xdg_cache / kDataName;
  return home / ".cache" / kDataName;
#else
  return heavy;
#endif
}

// --- Purges at launch ---

int purge_misplaced(const std::filesystem::path& shared,
                    const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (shared.empty()) return 0;
  int removed = 0;
  std::error_code error;
  const auto drop = [&](const fs::path& path) {
    std::error_code gone;
    if (fs::remove_all(path, gone) > 0 && !gone) {
      ++removed;
      if (said)
        said(std::format("{} removed (from an earlier version)", core::to_utf8(path)));  // i18n-ok: log
    }
  };
  const fs::path state = shared / "update.toml";
  if (fs::is_regular_file(state, error) && fs::file_size(state, error) < 65536 &&
      head_of(state, 65536).contains("last_check_unix"))
    drop(state);
  const fs::path marker = shared / "engines-relaunched";
  if (fs::is_regular_file(marker, error) && fs::file_size(marker, error) <= 64) drop(marker);
  const fs::path cache = shared / "shaders.cache";
  if (fs::is_regular_file(cache, error) && head_of(cache, 8) == "pl_cache") drop(cache);
  const fs::path plans = shared / "plans";
  if (fs::is_directory(plans, error)) {
    // Walk without exceptions: a refused increment stops the loop.
    bool ours = false;
    fs::directory_iterator it(plans, error);
    for (; !error && it != fs::directory_iterator(); it.increment(error)) {
      std::error_code kind;
      if (it->is_regular_file(kind) && it->path().extension() == ".shots") {
        drop(it->path());
        ours = true;
      }
    }
    error.clear();
    // An empty "plans" folder is only ours if it held our shot files: another program's stays.
    if (ours && fs::is_empty(plans, error) && !error) drop(plans);
  }
  if (const fs::path updates = shared / "updates"; update_leftovers(updates, true)) drop(updates);
  return removed;
}

int purge_update_leftovers(const std::filesystem::path& data,
                           const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  const fs::path updates = data / "updates";
  if (!update_leftovers(updates)) return 0;
  std::error_code error;
  const auto count = fs::remove_all(updates, error);
  if (error) {
    if (said) said(std::format("{}: {}", core::to_utf8(updates), error.message()));  // i18n-ok: log
    return 0;
  }
  if (said && count > 0) said(std::format("{} removed, old update", core::to_utf8(updates)));  // i18n-ok: log
  return count > 0 ? 1 : 0;
}

int purge_bench_leftovers(const std::filesystem::path& data,
                          const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  constexpr std::string_view kClipPrefix = "bench-clip-v";
  int removed = 0;
  std::error_code error;
  const auto now = fs::file_time_type::clock::now();
  fs::directory_iterator it(data, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    std::error_code kind;
    bool stale = false;
    if ((name.starts_with(kCalibrationTrialsPrefix) || name.starts_with(kOldCalibrationTrialsPrefix)) &&
        it->is_directory(kind)) {
      const fs::file_time_type written = it->last_write_time(kind);
      stale = !kind && now - written > std::chrono::hours(24);
    } else if (name.starts_with(kClipPrefix) && name.ends_with(".mkv") && it->is_regular_file(kind)) {
      stale = name != kBenchClipName;
    }
    if (!stale) continue;
    std::error_code gone;
    if (fs::remove_all(it->path(), gone) > 0 && !gone) {
      ++removed;
      if (said) said(std::format("{} removed (bench leftover)", core::to_utf8(it->path())));  // i18n-ok: log
    }
  }
  return removed;
}

namespace {

// "<sha256>.part" and "<sha256>.morceau", written by the engine installation of earlier versions.
bool engine_download(const std::filesystem::path& file) {
  const std::string name = core::to_utf8(file.filename());
  constexpr std::size_t kDigest = 64;
  return name.size() > kDigest && (name.substr(kDigest) == ".part" || name.substr(kDigest) == ".morceau") &&
         std::ranges::all_of(std::string_view(name).substr(0, kDigest),
                             [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; });
}

void purge_engine_downloads(const std::filesystem::path& downloads,
                            const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  int removed = 0;
  std::error_code error;
  fs::directory_iterator it(downloads, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    std::error_code gone;
    if (engine_download(it->path()) && it->is_regular_file(gone) && fs::remove(it->path(), gone)) ++removed;
  }
  if (said && removed > 0)
    said(std::format("{}: {} unfinished engine download(s) removed",  // i18n-ok: log
                     core::to_utf8(downloads), removed));
}

void remove_if_empty(const std::filesystem::path& folder) {
  std::error_code error;
  if (std::filesystem::is_directory(folder, error) && std::filesystem::is_empty(folder, error) && !error)
    std::filesystem::remove(folder, error);
}

constexpr std::array<std::string_view, 4> kTensorRtModules{
    "kirari_backend_tensorrt.dll", "kirari_backend_tensorrt.so", "ajp_backend_tensorrt.dll",
    "ajp_backend_tensorrt.so"};

// The module goes last: an interrupted removal is recognised, and finished, at the next launch.
bool remove_package_version(const std::filesystem::path& version) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (std::ranges::none_of(kTensorRtModules, [&](std::string_view module) {
        return fs::is_regular_file(version / module, error);
      }))
    return false;
  fs::directory_iterator it(version, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    if (std::ranges::contains(kTensorRtModules, core::to_utf8(it->path().filename()))) continue;
    std::error_code gone;
    fs::remove_all(it->path(), gone);
    if (gone) return false;
  }
  return !error && fs::remove_all(version, error) > 0 && !error;
}

}  // namespace

std::filesystem::path chosen_packages_dir(const std::filesystem::path& settings_dir) {
  for (const std::string_view name : {"play.toml", "play.toml.v1", "play.toml.v0"}) {
    const auto text = core::read_text_file_if_present(settings_dir / name);
    if (!text || !*text) continue;
    const toml::parse_result parsed = toml::parse(**text);
    if (!parsed) continue;
    const auto chosen = parsed["engines"]["install_dir"].value<std::string>();
    if (!chosen) continue;
    if (std::filesystem::path dir = core::path_from_utf8(*chosen); dir.is_absolute()) return dir;
  }
  return {};
}

int purge_chosen_packages(const std::filesystem::path& chosen,
                          const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (chosen.empty()) return 0;
  purge_engine_downloads(chosen / "downloads", said);
  const fs::path packages = chosen / "backends" / "tensorrt";
  std::vector<fs::path> versions;
  std::error_code error;
  fs::directory_iterator it(packages, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    std::error_code kind;
    if (!it->is_symlink(kind) && !kind) versions.push_back(it->path());  // the player made real folders
  }
  int removed = 0;
  for (const fs::path& version : versions) {
    if (!remove_package_version(version)) continue;
    ++removed;
    if (said)
      said(std::format("{} removed, TensorRT package from an earlier version",  // i18n-ok: log
                       core::to_utf8(version)));
  }
  if (removed > 0) {
    remove_if_empty(packages);
    remove_if_empty(packages.parent_path());
  }
  return removed;
}

int purge_tensorrt_packages(const std::filesystem::path& data,
                            const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  purge_engine_downloads(data / "downloads", said);
  remove_if_empty(data / "downloads");
  const fs::path backends = data / "backends";
  const fs::path packages = backends / "tensorrt";
  std::error_code error;
  if (!fs::is_directory(packages, error)) return 0;
  const auto count = fs::remove_all(packages, error);
  if (error) {
    if (said) said(std::format("{}: {}", core::to_utf8(packages), error.message()));  // i18n-ok: log
    return 0;
  }
  remove_if_empty(backends);
  if (said && count > 0)
    said(std::format("{} removed, TensorRT package from an earlier version",  // i18n-ok: log
                     core::to_utf8(packages)));
  return count > 0 ? 1 : 0;
}

void tidy_at_launch(const std::filesystem::path& data, const std::filesystem::path& engines,
                    const std::function<void(const std::string&)>& said) {
  purge_update_leftovers(data, said);
  purge_bench_leftovers(data, said);
  purge_tensorrt_engines(engines, said);
}

void purge_tensorrt_engines(const std::filesystem::path& engines,
                            const std::function<void(const std::string&)>& said) {
  if (engines.empty()) return;
  // The TensorRT engine cache of earlier versions ("aji-v3-*.engine", their neighbours, the timing caches and
  // the working folders): nothing reads it any more. The rest of engines (Vulkan) stays.
  namespace fs = std::filesystem;
  int removed = 0;
  std::error_code error;
  fs::directory_iterator it(engines, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (!name.starts_with("aji-v3-") && !name.starts_with("aji-timing-") && !name.starts_with(".aji-build-"))
      continue;
    std::error_code gone;
    if (fs::remove_all(it->path(), gone) > 0 && !gone) ++removed;
  }
  if (said && removed > 0)
    said(std::format("TensorRT engine cache: {} entry(ies) removed", removed));  // i18n-ok: log
}

}  // namespace kirari::app::play
