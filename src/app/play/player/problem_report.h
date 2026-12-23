// "Report a problem": what the button copies for a public issue. A block of facts (version, system, card,
// driver, preset, engine, build refusal) held during the session and placed at the top; the log's opening and
// its end, the middle left out when it is long; those of the previous session when it ended badly, or of the
// last one that stopped abruptly while its log is kept; its minidump named; and a cleanup of paths, which
// only leaves the file name: the user name and the videos' folders do not leave.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kirari::app::play {

// --- Facts held during the session ---

// Keeps a fact for the report ("Card", "Driver"…). The same name replaces its value, the order of arrival is
// kept. Usable from any thread.
void note_report_fact(std::string_view name, std::string_view value);
// Removes a fact that has become false (nothing if absent).
void forget_report_fact(std::string_view name);
// The versions of the image and decoding libraries the repository does not pin (dav1d, shaderc, lcms2,
// FreeType, HarfBuzz, FriBidi: the distribution's under Linux, vcpkg's under Windows): those of the build,
// which the package ships, except FreeType and HarfBuzz under Linux, taken from the system that plays
// (package-linux.sh) and read there. A rendering or speed difference between two systems is looked for first
// in these versions. No effect if the build recorded none.
void note_system_library_facts();  // called by note_engine_facts
// Of the libraries the Linux package leaves to the system; empty where they do not read.
struct LoadedVersions {
  std::string freetype;
  std::string harfbuzz;
};
LoadedVersions loaded_versions();
// The list "name version, name version…" with this library's version replaced; as is if version is empty or
// the library is not in it. Pure.
std::string with_loaded_version(std::string_view built, std::string_view library, std::string_view version);
// The chosen engine and those that refused the device before it, with their reasons (empty: no refusal).
void note_engine_facts(std::string_view engine, std::string_view passed_over);
// Before any video, the engine chosen for them ("CUDA (chosen, not opened yet)"); no effect once one was
// opened.
void note_chosen_engine(std::string_view engine);
// The last refusal of an engine build, its cause in one line, held like the "Build" fact.
void note_build_failure(std::string_view code, std::string_view detail);
// At each opening of a chain: the facts of the one before (another video, a retry) would read as this one's.
// "Kernel verdict" stays while CUDA is set aside (Player::cuda_set_aside): this chain plays under Vulkan
// because of it, and no verdict runs there to say it again. "CUDA lanes" stays too: it belongs to the
// backend, which outlives the chain.
void forget_chain_facts(bool cuda_set_aside);
std::vector<std::pair<std::string, std::string>> report_facts();
void clear_report_facts();

// --- System, paths and report composition ---

// The system in one line: "Arch Linux · kernel 6.12", "Windows 10.0.26100", "macOS (Darwin 24.1)".
std::string os_description();
// The desktop and the type of its session, under Linux: "KDE, wayland"; empty when it says neither.
std::string desktop_description();
// The same from $XDG_CURRENT_DESKTOP and $XDG_SESSION_TYPE (null: not set). Pure.
std::string desktop_description(const char* desktop, const char* session);

// The executable's exact identity: under Linux, its GNU build-id in hexadecimal, which links a raw stack from
// the log ("kirari(+0x1a2b3c)") to the symbols of the release whose shipped binary is stripped; under
// Windows, its PDB key, which says which symbols to take to read a minidump, even between two builds of the
// same version. Empty elsewhere or unreadable.
std::string build_id_description();
// The key of a PDB in a symbol store, read from a CodeView "RSDS" record (IMAGE_DEBUG_TYPE_CODEVIEW): the
// GUID in capitals without dashes (its first three fields little-endian), then the age in hexadecimal. Empty
// if record is not one. Pure.
std::string codeview_key(std::span<const std::uint8_t> record);

// text without the folders: any absolute path (Windows "D:\…", UNC, POSIX "/…", "~/…") is reduced to "…/<file
// name>". The rest of the line after the name is kept. home serves the paths that would still carry its name
// (the log has already replaced them with "~").
std::string sanitize_report_paths(std::string_view text, std::string_view home);

// The first `opening` bytes and the last `end` ones of a log in several parts, oldest first, read as one
// text: whole lines only, a mark where the middle is left out; the whole text when it is no longer than both.
// A part that does not open is skipped.
std::string read_ends(std::span<const std::filesystem::path> parts, std::size_t opening, std::size_t end);

// The name of the most recent .dmp in dir, written at `since` or after when it is given; empty if there is
// none.
std::string latest_dump_name(const std::filesystem::path& dir,
                             std::optional<std::filesystem::file_time_type> since = std::nullopt);

struct ReportParts {
  std::vector<std::pair<std::string, std::string>> facts;
  std::string previous_log;    // the ends of kirari.log.1, if the previous session ended badly or relaunched
  std::string previous_title;  // empty: "stopped abruptly"; otherwise the previous session's title
  std::string current_log;
  std::string dump_name;  // the last minidump of the crashes folder; empty: none
  // Linux, previous session crashed: its dump is with systemd-coredump, the report says where.
  bool system_core = false;
  std::string home;
};

// The text to copy: facts, minidump, previous session, current session, all cleaned up and bounded to
// max_bytes (an issue body holds 65,536 characters) by leaving out the middle of the logs.
std::string compose_report(const ReportParts& parts, std::size_t max_bytes);

// --- The open session ---

enum class RelaunchedFor : std::uint8_t;
void start_diagnostics(const std::filesystem::path& settings_dir, const std::filesystem::path& log_file,
                       RelaunchedFor relaunched, bool scripted);
// A "session.open" mark set at launch and removed at a clean exit: found at the next launch, the previous
// session stopped abruptly (crash, power cut, forced stop). Sets the mark in dir; true if it was already
// there. Also keeps dir for end_session(). The crash found stays known, in "session.crashed", as long as its
// log is among those of set_report_log_file, called before.
bool begin_session(const std::filesystem::path& dir);
// on_error: the player closes by itself, on an error it tells. The next session's report then attaches this
// one's log, where the cause is (a "session.failed" file left in place of the mark).
void end_session(bool on_error = false);
// The result of begin_session, read again during the session.
bool previous_session_crashed();
bool previous_session_failed();
// The current step (note_crash_stage, crash_dump.h), written to "session.step" beside the mark this session
// owns, removed with it: a session that ended badly leaves its last step there, even after a freeze and a
// kill. Empty: removed. One write per call.
void note_session_step(std::string_view step);
// The last step the previous session left, if it stopped abruptly; empty otherwise.
std::string previous_session_step();
// This session comes from an intended relaunch (why: "gpu-lost", "engine-updated", "settings"): end_session
// removed the mark, but kirari.log.1 carries the cause (the GPU loss) and is attached to the report too.
void note_previous_session_relaunched(std::string_view why);
std::string previous_session_relaunched();

// The logs of the previous sessions the rotation keeps: kirari.log.1 to kirari.log.3.
inline constexpr int kKeptSessionLogs = 3;
// This session's log file (kirari.log, under --data-dir when it is given): the button reads it there, and its
// ".1" neighbour is the previous session.
void set_report_log_file(const std::filesystem::path& file);
std::filesystem::path report_log_file();

// The full report for this launch: reads the logs and the minidumps folder.
std::string current_report(std::string_view home);

// --- The page that receives the report ---

// The new issue page with the fields the facts answer: version, card, video driver, backend, system. A field
// nothing answers stays out of the address. The repository is the one that carries the form, whose field
// names and options these are (.github/ISSUE_TEMPLATE/bug.yml): the releases repository does not have this
// form.
std::string issue_page_url(std::string_view version, std::string_view gpu,
                           std::span<const std::pair<std::string, std::string>> facts);

}  // namespace kirari::app::play
