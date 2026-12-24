// The player's data folders: heavy data, caches that rebuild themselves, and tidying up at launch what an
// earlier version left elsewhere.
#pragma once

#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// The name of the player's folders: a single level, under the system's data folder.
inline constexpr std::string_view kDataName = "kirari";

// The settings folder: <data>/kirari/ (SDL_GetPrefPath("", "kirari")), a single level. Empty if SDL does not
// give one.
std::filesystem::path prefs_dir();

// Up to 0.10.3 the player was called ajp and kept its data two levels down (<base>/ajp/ajp): that folder
// takes the place of data's, <base>/kirari, while that one is empty, resume points and shortcuts included;
// under Windows, the local folder's too. Before anything writes there, the log included. Returns the lines to
// log.
std::vector<std::string> adopt_ajp_data(const std::filesystem::path& data);

// The heavy data folder: built engines, packages, models, downloads, caches. Under Windows,
// %LOCALAPPDATA%\kirari (FOLDERID_LocalAppData), so that several GB do not follow a roaming profile; the
// settings stay in SDL_GetPrefPath's folder (Roaming). Elsewhere, the same folder.
std::filesystem::path local_data(const std::filesystem::path& roaming);

// Moves to `to` the heavy data an earlier version left in `from`, one by one, when `to` does not have them
// already; `said` receives one line per entry moved or refused. Returns the number of entries moved. From one
// volume to another, the copy is made into "<name>.migration", renamed once whole; a ".migration" left by an
// interrupted copy is removed and the copy starts again. A cache (engines, modeles, plans, shaders.cache) is
// not copied to another volume: removed, it is rebuilt there; beside a target already there, its source is
// removed.
int move_heavy_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said = {});

// The log (kirari.log and its parts, the three kept sessions), crashes/ and bench-clip-v4.mkv of an earlier
// version, from the settings folder (from, roaming under Windows) to the local folder (to), like
// move_heavy_data, as a cache: a source left beside its target is removed. Before the log opens: said must
// not write it at once.
int move_diagnostics(const std::filesystem::path& from, const std::filesystem::path& to,
                     const std::function<void(const std::string&)>& said = {});

// The folder of caches that rebuild themselves (built engines, derived models, plans, shader cache). Under
// Linux, <xdg_cache>/kirari, otherwise <home>/.cache/kirari: backup tools exclude it, not ~/.local/share.
// xdg_cache: $XDG_CACHE_HOME, which main reads as a system fact (the built engines follow the disk the user
// chose for their caches); a relative path is ignored, as the XDG standard requires. Elsewhere, and without a
// home folder: heavy.
std::filesystem::path cache_data(const std::filesystem::path& home, const std::filesystem::path& heavy,
                                 const std::filesystem::path& xdg_cache = {});
// Like move_heavy_data, for the cache entries only: from heavy to cache_data's folder.
int move_cache_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said = {});

// The files an earlier version wrote by mistake into the parent data folder (%APPDATA% under Windows,
// ~/.local/share elsewhere), a folder shared with other programs. Only those the player recognises by their
// content go: update.toml (its last_check_unix key), updates/ (nothing but versions, extract and previous),
// plans/*.shots, shaders.cache (libplacebo's cache header) and engines-relaunched. Returns the number of
// entries removed.
int purge_misplaced(const std::filesystem::path& shared,
                    const std::function<void(const std::string&)>& said = {});

// The <data>/updates folder of an earlier updater (prepared archives, extract, previous copy of the old
// installation): the current one works in update-downloads (update_install.cpp), nothing reads this folder
// again, it is removed at launch. Nothing goes if it contains anything other than versions, extract and
// previous. Returns 1 if it is removed.
int purge_update_leftovers(const std::filesystem::path& data,
                           const std::function<void(const std::string&)>& said = {});

// The prefix of a calibration's throwaway folder (machine_calibration.h: calibration_work_dir); the
// "calibration-essais-" of earlier versions is purged too, for one version.
inline constexpr std::string_view kCalibrationTrialsPrefix = "calibration-trials-";
inline constexpr std::string_view kOldCalibrationTrialsPrefix = "calibration-essais-";

// The bench's leftovers in the data folder: the calibration folders of a killed calibration
// (kCalibrationTrialsPrefix), older than a day (the name is unique, nothing takes them back), and the
// "bench-clip-v*.mkv" of earlier versions (today's, machine_calibration.h, stays). Returns the number of
// entries removed.
int purge_bench_leftovers(const std::filesystem::path& data,
                          const std::function<void(const std::string&)>& said = {});

// The TensorRT packages downloaded by earlier versions (<data>/backends/tensorrt, often more than a GB): the
// CUDA module ships with the player. Their unfinished downloads go too (<data>/downloads, "<sha256>.part" and
// "<sha256>.morceau"). A folder left empty is removed. Returns 1 if the package is removed.
int purge_tensorrt_packages(const std::filesystem::path& data,
                            const std::function<void(const std::string&)>& said = {});
// The folder the user had chosen for these packages (engines.install_dir), in the play.toml of an earlier
// version or its copy set aside in settings_dir; empty without one.
std::filesystem::path chosen_packages_dir(const std::filesystem::path& settings_dir);
// purge_tensorrt_packages in that folder, which the user may share with other files: only the versions that
// hold the player's TensorRT module go, and the same downloads. Returns the number of versions removed. The
// disk may answer late: off the path of the first frame.
int purge_chosen_packages(const std::filesystem::path& chosen,
                          const std::function<void(const std::string&)>& said = {});

// The TensorRT engine cache of earlier versions in engines ("aji-v3-*.engine", timing caches, working
// folders), removed; the rest (Vulkan) stays.
void purge_tensorrt_engines(const std::filesystem::path& engines,
                            const std::function<void(const std::string&)>& said);
// At launch, outside a trial: purge_update_leftovers, purge_bench_leftovers, then purge_tensorrt_engines;
// said receives what goes.
void tidy_at_launch(const std::filesystem::path& data, const std::filesystem::path& engines,
                    const std::function<void(const std::string&)>& said = {});

}  // namespace kirari::app::play
