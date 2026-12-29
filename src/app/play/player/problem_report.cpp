// "Report a problem": the contract and the references are in problem_report.h; here, the facts held under a
// lock, the executable's identity (ELF build-id, PDB key), the bounded composition of the report and the
// session mark.
#include "app/play/player/problem_report.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

#include "app/play/player/crash_dump.h"
#include "app/play/player/options.h"
#include "app/play/screen/playback_hdr.h"
#include "app/play/system/updater.h"
#include "core/dynamic_library.h"
#include "core/log.h"
#include "core/log_file.h"
#include "core/log_redact.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <elf.h>
#include <link.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/time.h>
#endif

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// The last session that stopped abruptly, from the launch that finds its mark to the one that drops its log.
struct Crash {
  std::int64_t log_time = 0;  // when its log was last written: the rotation renames it, without touching it
  std::string dump;           // its minidump's name; empty: none
  std::string step;           // its last step
};

struct State {
  std::mutex mutex;
  std::vector<std::pair<std::string, std::string>> facts;
  fs::path session_dir;
  fs::path log_file;
  bool previous_crashed = false;
  bool previous_failed = false;                       // it closed by itself, on an error (session.failed)
  std::optional<fs::file_time_type> previous_opened;  // when it wrote its mark; nothing: unknown
  bool owns_mark = false;           // session.open carries this process's PID: only it removes it
  std::string previous_step;        // session.step left by a session that stopped abruptly
  std::optional<Crash> last_crash;  // the previous session's or an older one's; nothing: no log left of any
  std::string previous_relaunched;  // the reason for the intended relaunch that started this session; empty:
                                    // none
};

#ifdef __linux__
// The first object dl_iterate_phdr gives is the executable: its ELF notes carry the build-id.
int find_build_id(dl_phdr_info* info, std::size_t /*size*/, void* data) {
  std::string& hex = *static_cast<std::string*>(data);
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) & header = info->dlpi_phdr[i];
    if (header.p_type != PT_NOTE) continue;
    // The segment's address is an integer (load base + offset): the cast is intended.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    const auto* at = reinterpret_cast<const std::uint8_t*>(info->dlpi_addr + header.p_vaddr);
    const std::uint8_t* end = at + header.p_memsz;
    while (static_cast<std::size_t>(end - at) >= sizeof(ElfW(Nhdr))) {
      ElfW(Nhdr) note;
      std::memcpy(&note, at, sizeof note);
      const std::size_t desc_at = sizeof note + ((note.n_namesz + 3U) & ~3U);
      const std::size_t next = desc_at + ((note.n_descsz + 3U) & ~3U);
      if (next > static_cast<std::size_t>(end - at)) break;
      if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
          std::memcmp(at + sizeof note, "GNU", 4) == 0) {
        constexpr std::string_view kDigits = "0123456789abcdef";
        for (std::uint32_t b = 0; b < note.n_descsz; ++b) {
          hex += kDigits[at[desc_at + b] >> 4U];
          hex += kDigits[at[desc_at + b] & 15U];
        }
        return 1;
      }
      at += next;
    }
  }
  return 1;  // only the first object
}
#endif

State& state() {
  static State s;
  return s;
}

}  // namespace

// --- Report facts ---

void note_report_fact(std::string_view name, std::string_view value) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  for (auto& [key, old] : s.facts) {
    if (key == name) {
      old = std::string(value);
      return;
    }
  }
  s.facts.emplace_back(std::string(name), std::string(value));
}

void forget_report_fact(std::string_view name) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  std::erase_if(s.facts, [&](const auto& fact) { return fact.first == name; });
}

std::string with_loaded_version(std::string_view built, std::string_view library, std::string_view version) {
  const std::string listed = std::format(", {}", built);
  const std::size_t entry = listed.find(std::format(", {} ", library));
  if (version.empty() || entry == std::string::npos) return std::string(built);
  const std::size_t from = entry + library.size() + 3;
  const std::size_t to = std::min(listed.find(',', from), listed.size());
  return listed.substr(2, from - 2) + std::string(version) + listed.substr(to);
}

LoadedVersions loaded_versions() {
  LoadedVersions found;
#ifdef __linux__
  if (const auto harfbuzz = DynamicLibrary::open_system("libharfbuzz.so.0"))
    if (const auto version = harfbuzz->symbol<const char*()>("hb_version_string"))
      found.harfbuzz = (*version)();
  if (const auto freetype = DynamicLibrary::open_system("libfreetype.so.6")) {
    // FT_Library, an opaque pointer.
    const auto init = freetype->symbol<int(void**)>("FT_Init_FreeType");
    const auto version = freetype->symbol<void(void*, int*, int*, int*)>("FT_Library_Version");
    const auto done = freetype->symbol<int(void*)>("FT_Done_FreeType");
    void* library = nullptr;
    if (init && version && done && (*init)(&library) == 0) {
      int major = 0;
      int minor = 0;
      int patch = 0;
      (*version)(library, &major, &minor, &patch);
      (*done)(library);
      found.freetype = std::format("{}.{}.{}", major, minor, patch);
    }
  }
#endif
  return found;
}

void note_system_library_facts() {
#ifdef KIRARI_SYSTEM_LIBS
  const std::string_view built = KIRARI_SYSTEM_LIBS;
  if (built.empty()) return;
  static const LoadedVersions loaded = loaded_versions();
  note_report_fact("Libraries", with_loaded_version(with_loaded_version(built, "freetype2", loaded.freetype),
                                                    "harfbuzz", loaded.harfbuzz));
#endif
}

void note_engine_facts(std::string_view engine, std::string_view passed_over) {
  note_system_library_facts();
  note_report_fact("Engine", engine);
  // A refusal from a previous engine does not stay displayed when the next engine succeeded without a
  // refusal.
  if (!passed_over.empty())
    note_report_fact("Refused engines", passed_over);
  else
    forget_report_fact("Refused engines");
}

void note_chosen_engine(std::string_view engine) {
  constexpr std::string_view kNotOpened = " (chosen, not opened yet)";  // i18n-ok: report, read in English
  for (const auto& [name, value] : report_facts())
    if (name == "Engine" && !value.ends_with(kNotOpened)) return;
  note_report_fact("Engine", std::format("{}{}", engine, kNotOpened));
}

void note_build_failure(std::string_view code, std::string_view detail) {
  std::string text(code);
  if (!detail.empty()) text.append(": ").append(detail);
  note_report_fact("Engine build", text);
}

void forget_chain_facts(bool cuda_set_aside) {
  for (const std::string_view fact : {"Engine build", "SPAN precision"}) forget_report_fact(fact);
  if (!cuda_set_aside) forget_report_fact("Kernel verdict");
}

std::vector<std::pair<std::string, std::string>> report_facts() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.facts;
}

void clear_report_facts() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  s.facts.clear();
}

// --- System and executable ---

std::string codeview_key(std::span<const std::uint8_t> record) {
  constexpr std::size_t kRsds = 4 + 16 + 4;  // signature, GUID, age
  if (record.size() < kRsds || std::memcmp(record.data(), "RSDS", 4) != 0) return {};
  const auto little = [&](std::size_t at, std::size_t bytes) {
    std::uint32_t value = 0;
    for (std::size_t i = bytes; i-- > 0;) value = (value << 8U) | record[at + i];
    return value;
  };
  std::string key = std::format("{:08X}{:04X}{:04X}", little(4, 4), little(8, 2), little(10, 2));
  for (std::size_t i = 12; i < 20; ++i) key += std::format("{:02X}", record[i]);
  key += std::format("{:X}", little(20, 4));
  return key;
}

std::string build_id_description() {
#ifdef __linux__
  std::string hex;
  dl_iterate_phdr(find_build_id, &hex);
  return hex;
#elif defined(_WIN32)
  // The PE header of the loaded executable, then its debug directory: the CodeView entry names the PDB.
  const auto* base =
      reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));  // NOLINT(*-reinterpret-cast)
  if (base == nullptr) return {};
  IMAGE_DOS_HEADER dos{};
  std::memcpy(&dos, base, sizeof dos);
  if (dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0) return {};
  IMAGE_NT_HEADERS nt{};
  std::memcpy(&nt, base + dos.e_lfanew, sizeof nt);
  if (nt.Signature != IMAGE_NT_SIGNATURE) return {};
  const IMAGE_DATA_DIRECTORY& directory = nt.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DEBUG];
  const std::size_t count = directory.Size / sizeof(IMAGE_DEBUG_DIRECTORY);
  for (std::size_t i = 0; directory.VirtualAddress != 0 && i < count; ++i) {
    IMAGE_DEBUG_DIRECTORY entry{};
    std::memcpy(&entry, base + directory.VirtualAddress + i * sizeof entry, sizeof entry);
    if (entry.Type != IMAGE_DEBUG_TYPE_CODEVIEW || entry.AddressOfRawData == 0) continue;
    const std::string key = codeview_key(std::span(base + entry.AddressOfRawData, entry.SizeOfData));
    if (!key.empty()) return "PDB " + key;
  }
  return {};
#else
  return {};
#endif
}

std::string os_description() {
#ifdef _WIN32
  using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
  OSVERSIONINFOW info{};
  info.dwOSVersionInfoSize = sizeof(info);
  if (const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"); ntdll != nullptr) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto get =
        reinterpret_cast<RtlGetVersionFn>(reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")));
    if (get != nullptr && get(&info) == 0)
      return "Windows " + std::to_string(info.dwMajorVersion) + "." + std::to_string(info.dwMinorVersion) +
             "." + std::to_string(info.dwBuildNumber);
  }
  return "Windows";
#else
  std::string name;
#ifdef __linux__
  std::ifstream release("/etc/os-release");
  for (std::string line; std::getline(release, line);) {
    constexpr std::string_view kKey = "PRETTY_NAME=";
    if (line.starts_with(kKey)) {
      name = line.substr(kKey.size());
      std::erase(name, '"');
      break;
    }
  }
#endif
  utsname uts{};
  if (uname(&uts) != 0) return name.empty() ? "unknown" : name;
  const std::string kernel = std::string(uts.sysname) + " " + uts.release;
  return name.empty() ? kernel : name + " · " + kernel;
#endif
}

std::string desktop_description(const char* desktop, const char* session) {
  std::string out;
  for (const char* part : {desktop, session}) {
    if (part == nullptr || *part == '\0') continue;
    if (!out.empty()) out += ", ";
    out += part;
  }
  return out;
}

std::string desktop_description() {
#ifdef __linux__
  return desktop_description(std::getenv("XDG_CURRENT_DESKTOP"),  // env: system
                             std::getenv("XDG_SESSION_TYPE"));    // env: system
#else
  return {};
#endif
}

// --- Paths, logs and composition ---

std::string sanitize_report_paths(std::string_view text, std::string_view home) {
  std::string out = reduce_log_paths(text);
  if (!home.empty()) {
    // The home folder that would have escaped the log (other case, other separator).
    for (std::size_t from = out.find(home); from != std::string::npos; from = out.find(home, from)) {
      out.replace(from, home.size(), "~");
      ++from;
    }
  }
  return out;
}

namespace {

// Tells the report's reader where lines are missing.
constexpr std::string_view kLogCut = "[… middle of the log omitted]\n";
// The opening's share of a log cut to its room: the decoder, the presentation, the engines and the verdict
// are said there once, and an hour of playback must not push them out.
constexpr std::size_t kOpeningShare = 3;

std::string_view whole_lines_from_start(std::string_view text) {
  return text.substr(0, text.rfind('\n') + 1);  // no line end: nothing (npos + 1)
}

std::string_view whole_lines_to_end(std::string_view text) {
  const std::size_t newline = text.find('\n');
  return newline == std::string_view::npos ? std::string_view() : text.substr(newline + 1);
}

// text in room bytes: its first lines and its last ones around the cut mark.
std::string keep_ends(std::string_view text, std::size_t room) {
  if (text.size() <= room) return std::string(text);
  if (room <= kLogCut.size()) return {};
  room -= kLogCut.size();
  const std::size_t gap = text.find(kLogCut);  // already cut when read: one mark is enough
  const std::string_view after = gap == std::string_view::npos ? text : text.substr(gap + kLogCut.size());
  const std::string_view opening =
      whole_lines_from_start(text.substr(0, std::min(gap, room / kOpeningShare)));
  const std::size_t left = room - opening.size();
  std::string out(opening);
  out += kLogCut;
  out += after.size() <= left ? after : whole_lines_to_end(after.substr(after.size() - left));
  return out;
}

}  // namespace

std::string read_ends(std::span<const fs::path> parts, std::size_t opening, std::size_t end) {
  std::uintmax_t total = 0;
  std::vector<std::uintmax_t> sizes;
  for (const fs::path& part : parts) {
    std::error_code error;
    const std::uintmax_t size = fs::file_size(part, error);
    sizes.push_back(error ? 0 : size);
    total += sizes.back();
  }
  // The parts read as one text, from byte `from`.
  const auto read = [&](std::uintmax_t from, std::uintmax_t count) {
    std::string text;
    for (std::size_t i = 0; i < parts.size() && count > 0; ++i) {
      if (from >= sizes[i]) {
        from -= sizes[i];
        continue;
      }
      std::string chunk(static_cast<std::size_t>(std::min(count, sizes[i] - from)), '\0');
      count -= chunk.size();
      std::ifstream in(parts[i], std::ios::binary);
      in.seekg(static_cast<std::streamoff>(from));
      in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
      chunk.resize(static_cast<std::size_t>(in.gcount()));
      text += chunk;
      from = 0;
    }
    return text;
  };
  if (total <= opening + end) return read(0, total);
  std::string text(whole_lines_from_start(read(0, opening)));
  text += kLogCut;
  text += whole_lines_to_end(read(total - end, end));
  return text;
}

std::string latest_dump_name(const fs::path& dir, std::optional<fs::file_time_type> since) {
  std::error_code error;
  std::string best;
  fs::file_time_type best_time{};
  for (fs::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    if (it->path().extension() != ".dmp") continue;
    const auto time = it->last_write_time(error);
    if (since && time < *since) continue;
    if (best.empty() || time > best_time) {
      best = core::to_utf8(it->path().filename());
      best_time = time;
    }
  }
  return best;
}

std::string compose_report(const ReportParts& parts, std::size_t max_bytes) {
  std::string head;
  for (const auto& [name, value] : parts.facts) {
    head.append(name).append(": ").append(value).append("\n");
  }
  if (!parts.dump_name.empty())
    head.append("Minidump: ")
        .append(parts.dump_name)
        .append(" (to attach privately if asked, it may contain paths)\n");
  if (parts.system_core)
    head.append(
        "System dump: \"coredumpctl info kirari\" (systemd-coredump), to attach privately if "
        "asked\n");
  head = sanitize_report_paths(head, parts.home);
  head += "\n";
  const std::string previous = sanitize_report_paths(parts.previous_log, parts.home);
  const std::string current = sanitize_report_paths(parts.current_log, parts.home);
  const std::string kPrevious = parts.previous_title.empty()
                                    ? std::string("--- previous session (stopped abruptly) ---\n")
                                    : std::format("--- previous session ({}) ---\n", parts.previous_title);
  constexpr std::string_view kCurrent = "--- current session ---\n";
  const bool both = !previous.empty();
  std::size_t room = max_bytes > head.size() ? max_bytes - head.size() : 0;
  if (both) room = room > kPrevious.size() + kCurrent.size() ? room - kPrevious.size() - kCurrent.size() : 0;
  // The previous session keeps half the room: it is the one that carries the crash. What it does not use goes
  // to the current one, and the other way round.
  std::size_t previous_room = both ? room / 2 : 0;
  std::size_t current_room = room - previous_room;
  if (both && previous.size() < previous_room) {
    current_room += previous_room - previous.size();
    previous_room = previous.size();
  } else if (both && current.size() < current_room) {
    previous_room += current_room - current.size();
    current_room = current.size();
  }
  std::string report = head;
  if (both) {
    report += kPrevious;
    report += keep_ends(previous, previous_room);
    if (!report.empty() && report.back() != '\n') report += '\n';
    report += kCurrent;
  }
  report += keep_ends(current, current_room);
  return report;
}

// --- The open session ---

namespace {

std::uint64_t own_pid() {
#ifdef _WIN32
  return GetCurrentProcessId();
#else
  return static_cast<std::uint64_t>(getpid());
#endif
}

// Is the process with this PID running? A mark from a player still there is not that of a crash.
bool process_alive(std::uint64_t pid) {
  if (pid == 0) return false;
#ifdef _WIN32
  const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (process == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = GetExitCodeProcess(process, &code) != 0 && code == STILL_ACTIVE;
  CloseHandle(process);
  return alive;
#else
  return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

// When the process started, in the system's own unit (Linux: clock ticks since boot, /proc/<pid>/stat;
// Windows: its creation time; macOS: its date in microseconds): a PID taken again by another process after a
// reboot has another one. Nothing when it cannot be read.
std::optional<std::uint64_t> process_start(std::uint64_t pid) {
#ifdef _WIN32
  const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (process == nullptr) return std::nullopt;
  FILETIME created{};
  FILETIME exited{};
  FILETIME kernel{};
  FILETIME user{};
  const bool read = GetProcessTimes(process, &created, &exited, &kernel, &user) != 0;
  CloseHandle(process);
  if (!read) return std::nullopt;
  return (std::uint64_t{created.dwHighDateTime} << 32U) | created.dwLowDateTime;
#elif defined(__linux__)
  std::ifstream in(std::format("/proc/{}/stat", pid), std::ios::binary);
  std::string line;
  if (!std::getline(in, line)) return std::nullopt;
  // The name, field 2, is in parentheses and may hold spaces: the fields are counted after the last ')'.
  const std::size_t name_end = line.rfind(')');
  if (name_end == std::string::npos) return std::nullopt;
  std::istringstream fields(line.substr(name_end + 1));
  std::string field;
  for (int index = 3; index <= 22 && fields >> field; ++index)
    if (index == 22) {
      std::uint64_t start = 0;
      const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), start);
      if (error == std::errc() && end == field.data() + field.size()) return start;
    }
  return std::nullopt;
#elif defined(__APPLE__)
  int name[] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, static_cast<int>(pid)};
  kinfo_proc process{};
  std::size_t size = sizeof(process);
  if (sysctl(static_cast<int*>(name), 4, &process, &size, nullptr, 0) != 0 || size == 0) return std::nullopt;
  const timeval& start = process.kp_proc.p_starttime;
  return static_cast<std::uint64_t>(start.tv_sec) * 1'000'000 + static_cast<std::uint64_t>(start.tv_usec);
#else
  static_cast<void>(pid);
  return std::nullopt;
#endif
}

fs::path rotated(const fs::path& log, int sessions_ago) {
  fs::path file = log;
  file += std::format(".{}", sessions_ago);
  return file;
}

std::int64_t written_at(const fs::path& file) {
  std::error_code error;
  const fs::file_time_type time = fs::last_write_time(file, error);
  return error ? 0 : static_cast<std::int64_t>(time.time_since_epoch().count());
}

// Nothing: its log is gone.
std::optional<int> sessions_since(const Crash& crash, const fs::path& log) {
  for (int ago = 1; ago <= kKeptSessionLogs; ++ago)
    if (crash.log_time != 0 && written_at(rotated(log, ago)) == crash.log_time) return ago;
  return std::nullopt;
}

constexpr std::string_view kCrashFile = "session.crashed";

void write_crash(const fs::path& dir, const Crash& crash) {
  std::ofstream(dir / kCrashFile, std::ios::binary) << crash.log_time << '\n'
                                                    << crash.dump << '\n'
                                                    << crash.step << '\n';
}

std::optional<Crash> read_crash(const fs::path& dir) {
  std::ifstream in(dir / kCrashFile, std::ios::binary);
  Crash crash;
  std::string time;
  if (!std::getline(in, time) || !std::getline(in, crash.dump) || !std::getline(in, crash.step))
    return std::nullopt;
  const auto [end, error] = std::from_chars(time.data(), time.data() + time.size(), crash.log_time);
  return error == std::errc() && end == time.data() + time.size() ? std::optional(crash) : std::nullopt;
}

}  // namespace

// A session's diagnosis: a crash leaves a minidump next to the log under Windows, and the "Report a problem"
// report keeps at the top the version, the system and the log to read. The session mark, left open, says the
// previous session stopped abruptly: its log is then kirari.log.1. After an intended relaunch (GPU loss,
// engine updated), the previous session did not crash but its log, kirari.log.1, carries the cause: the
// report attaches it too.
void start_diagnostics(const std::filesystem::path& settings_dir, const std::filesystem::path& log_file,
                       RelaunchedFor relaunched, bool scripted) {
  if (!log_file.empty()) install_crash_dumps(log_file.parent_path() / "crashes", log_file);
  set_report_log_file(log_file);
  note_report_fact("kirari", installed_version());
  std::string system = os_description();
  if (const std::string desktop = desktop_description(); !desktop.empty()) system += " · " + desktop;
  const std::string build = build_id_description();
  note_report_fact("System", system);
  if (!build.empty()) note_report_fact("Build", build);
  // In the log too: a kirari.log attached by hand (the player no longer starts) must carry the build that
  // resolves its stack (module + offset), not only the version.
  log_channel("app")->info("system: {} · build {}", system, build.empty() ? std::string("unknown") : build);
  // A scripted launch (--keys, --snapshot, benchmark) shares the player's folder without being it: it neither
  // takes nor removes the mark of the player that may be running next to it.
  if (!scripted && !settings_dir.empty() && begin_session(settings_dir))
    log_channel("app")->warn("the previous session stopped abruptly: its log is kirari.log.1");
  if (previous_session_failed())
    log_channel("app")->warn("the previous session stopped on an error: its log is kirari.log.1");
  if (const std::string step = previous_session_step(); !step.empty())
    log_channel("app")->warn("the previous session's last step: {}", step);
  // The system's HDR turned on for a playback and never restored (crash) comes back as it was.
  if (!scripted && !settings_dir.empty()) restore_left_hdr(settings_dir);
  if (relaunched != RelaunchedFor::None) {
    note_previous_session_relaunched(relaunched_name(relaunched));
    log_channel("app")->info("player restarted ({}): the session before is in kirari.log.1",
                             relaunched_name(relaunched));
  }
}

bool begin_session(const fs::path& dir) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  s.session_dir = dir;
  std::error_code error;
  const fs::path mark = dir / "session.open";
  const bool existed = fs::exists(mark, error);
  s.previous_opened.reset();
  if (existed)
    if (const auto opened = fs::last_write_time(mark, error); !error) s.previous_opened = opened;
  // The PID of the player that set it (a mark without a PID, from an old format: unknown). Another player
  // still alive on this folder (a launch that does not go through the single instance) has not crashed: its
  // mark stays its own, this launch does not touch it and will not remove it on exit.
  // With it, its start (process_start): a PID taken again by another process, after a power cut and a
  // reboot, is not that player.
  std::uint64_t other = 0;
  std::uint64_t other_start = 0;
  if (existed) {
    std::ifstream in(mark, std::ios::binary);
    in >> other >> other_start;
  }
  const auto same_process = [&] {
    if (!process_alive(other)) return false;
    if (other_start == 0) return true;  // a mark of an earlier version: the PID alone
    const auto start = process_start(other);
    return !start || *start == other_start;
  };
  if (existed && other != 0 && other != own_pid() && same_process()) {
    s.owns_mark = false;
    s.previous_crashed = false;
    s.previous_failed = false;
    return false;
  }
  {
    // The previous session's step, read before this one writes its own; a step without a mark is stale.
    std::ifstream in(dir / "session.step", std::ios::binary);
    s.previous_step.clear();
    if (existed && in) std::getline(in, s.previous_step);
  }
  std::ofstream(mark, std::ios::binary) << own_pid() << ' ' << process_start(own_pid()).value_or(0) << '\n';
  fs::remove(dir / "session.step", error);
  s.previous_failed = fs::remove(dir / "session.failed", error) && !existed;
  s.owns_mark = true;
  s.previous_crashed = existed;
  if (existed) {
    s.last_crash = Crash{.step = s.previous_step};
    if (!s.log_file.empty()) {
      s.last_crash->log_time = written_at(rotated(s.log_file, 1));
      // The minidump is only named if that session wrote it: an old unrelated .dmp would make one ask for a
      // file for nothing. A session killed from outside leaves none.
      s.last_crash->dump = latest_dump_name(s.log_file.parent_path() / "crashes", s.previous_opened);
    }
    write_crash(dir, *s.last_crash);
  } else {
    s.last_crash = read_crash(dir);
    if (s.last_crash && !sessions_since(*s.last_crash, s.log_file)) {
      s.last_crash.reset();
      fs::remove(dir / kCrashFile, error);
    }
  }
  return existed;
}

void end_session(bool on_error) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  if (s.session_dir.empty()) return;
  std::error_code error;
  if (s.owns_mark) {
    fs::remove(s.session_dir / "session.step", error);
    fs::remove(s.session_dir / "session.open", error);
    if (on_error) const std::ofstream left(s.session_dir / "session.failed");
  }
  s.owns_mark = false;
  s.session_dir.clear();
}

void note_previous_session_relaunched(std::string_view why) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  s.previous_relaunched = std::string(why);
}

std::string previous_session_relaunched() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.previous_relaunched;
}

namespace {

std::optional<Crash> last_crash() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.last_crash;
}

// The session the report attaches, besides the current one.
struct Attached {
  int sessions_ago = 0;  // 0: none
  std::string title;     // ReportParts::previous_title
  std::optional<Crash> crash;
};

// The previous one if it went wrong, otherwise the last one that stopped abruptly; a restart the user or an
// update asked for only comes after it.
Attached attached_session(const fs::path& log) {
  const std::optional<Crash> crash = last_crash();
  if (previous_session_crashed()) return {.sessions_ago = 1, .crash = crash};
  const std::string relaunched = previous_session_relaunched();
  Attached restarted{.sessions_ago = relaunched.empty() ? 0 : 1, .title = "restarted: " + relaunched};
  if (previous_session_failed())
    return relaunched.empty() ? Attached{.sessions_ago = 1, .title = "stopped on an error"} : restarted;
  const bool asked = relaunched == relaunched_name(RelaunchedFor::Settings) ||
                     relaunched == relaunched_name(RelaunchedFor::EngineUpdated);
  if (!relaunched.empty() && !asked) return restarted;
  if (const auto ago = crash ? sessions_since(*crash, log) : std::nullopt)
    return {.sessions_ago = *ago,
            .title = std::format("stopped abruptly, {} sessions ago", *ago),
            .crash = crash};
  return restarted;
}

}  // namespace

bool previous_session_crashed() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.previous_crashed;
}

bool previous_session_failed() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.previous_failed;
}

void note_session_step(std::string_view step) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  if (!s.owns_mark || s.session_dir.empty()) return;
  const fs::path file = s.session_dir / "session.step";
  std::error_code error;
  if (step.empty()) {
    fs::remove(file, error);
    return;
  }
  std::ofstream(file, std::ios::binary | std::ios::trunc) << step << '\n';
}

std::string previous_session_step() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.previous_crashed ? s.previous_step : std::string();
}

void set_report_log_file(const fs::path& file) {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  s.log_file = file;
}

fs::path report_log_file() {
  State& s = state();
  const std::scoped_lock lock(s.mutex);
  return s.log_file;
}

std::string current_report(std::string_view home) {
  // An issue body holds 65,536 characters in all: the rest of the bug form (description, steps, crash
  // details) keeps about 12 KiB.
  constexpr std::size_t kBody = std::size_t{52} * 1024;
  // Read a little beyond it: compose_report shares the room between the two sessions.
  constexpr std::size_t kOpening = kBody / kOpeningShare;
  constexpr std::size_t kEnd = kBody;
  const fs::path log = report_log_file();
  ReportParts parts;
  parts.facts = report_facts();
  parts.home = std::string(home);
  const Attached attached = attached_session(log);
  if (attached.crash && !attached.crash->step.empty())
    parts.facts.emplace_back(
        previous_session_crashed() ? "Previous session's last step" : "Last step before the crash",
        attached.crash->step);
  if (!log.empty()) {
    // The lines still in the asynchronous queue (an error logged just before the click) go into the file
    // first; bounded, the window waits a quarter of a second at most.
    constexpr std::chrono::milliseconds kFlushLimit{250};
    (void)flush_log(kFlushLimit);
    // Past 32 MB in one session the log moved to kirari.1.log, then kirari.2.log: the session starts in the
    // oldest part (rotate_session_logs keeps the parts with their log).
    const auto session_log = [&](std::string_view session) {
      std::vector<fs::path> pieces{log_part(log, 2), log_part(log, 1), log};
      for (fs::path& piece : pieces) piece += session;
      return read_ends(pieces, kOpening, kEnd);
    };
    parts.current_log = session_log("");
    if (attached.sessions_ago > 0) {
      parts.previous_log = session_log(std::format(".{}", attached.sessions_ago));
      parts.previous_title = attached.title;
    }
    if (attached.crash) parts.dump_name = attached.crash->dump;
#ifdef __linux__
    parts.system_core = attached.crash.has_value();
#endif
  }
  if (parts.current_log.empty()) parts.current_log = "(log not found)\n";
  return compose_report(parts, kBody);
}

// --- The page that receives the report ---

namespace {

// Encodes a value for a query string (everything that is not unreserved becomes %XX).
std::string url_encoded(std::string_view text) {
  std::string out;
  for (const char raw : text) {
    const auto c = static_cast<unsigned char>(raw);
    if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(raw);
    } else {
      out += std::format("%{:02X}", c);
    }
  }
  return out;
}

// The form's choice for the "System" fact (os_description); empty: the form has none for it.
std::string_view system_choice(std::string_view system) {
  constexpr std::string_view kWindows = "Windows 10.0.";  // Windows 11 kept the version of 10
  constexpr int kFirstWindows11Build = 22000;
  if (system.starts_with(kWindows)) {
    system.remove_prefix(kWindows.size());
    int build = 0;
    std::from_chars(system.data(), system.data() + system.size(), build);
    return build >= kFirstWindows11Build ? "Windows 11" : "Windows 10";
  }
  return system.contains("Linux") ? "Linux" : "";
}

}  // namespace

std::string issue_page_url(std::string_view version, std::string_view gpu,
                           std::span<const std::pair<std::string, std::string>> facts) {
  const auto fact = [&](std::string_view name) {
    const auto found = std::ranges::find(facts, name, &std::pair<std::string, std::string>::first);
    return found == facts.end() ? std::string_view() : std::string_view(found->second);
  };
  std::string url = "https://github.com/Ta2b/kirari-player/issues/new?template=bug.yml";
  const auto field = [&](std::string_view id, std::string_view value) {
    if (!value.empty()) url += std::format("&{}={}", id, url_encoded(value));
  };
  // "vulkan on Radeon 860M · Mesa 25.3" (announce_backend). Under CUDA the end is CUDA's version: the card's
  // own fact carries the driver.
  const std::string_view backend = fact("Backend");
  std::string_view driver = fact("Driver");
  constexpr std::string_view kDriverMark = " · ";
  if (const std::size_t mark = backend.rfind(kDriverMark); driver.empty() && mark != std::string_view::npos)
    driver = backend.substr(mark + kDriverMark.size());
  // Before any video, the engine chosen for them.
  const std::string_view chosen = backend.empty() ? fact("Engine") : std::string_view();
  field("version", version);
  field("gpu", gpu);
  field("driver", driver);
  if (backend.starts_with("cuda") || chosen.starts_with("CUDA")) field("engine", "CUDA");
  if (backend.starts_with("vulkan") || chosen.starts_with("Vulkan")) field("engine", "Vulkan");
  field("os", system_choice(fact("System")));
  return url;
}

}  // namespace kirari::app::play
