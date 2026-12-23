// The player's registration (interface in default_player.h): .desktop entry and xdg-mime under Linux, the
// user's registry under Windows, and the question "is it the default player?" asked on a thread.
#include "app/play/system/default_player.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stop_token>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_args.h"
#include "core/ansi_path.h"
#include "core/binary_file.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/process.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/thread.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// The shell after windows.h.
#include <shlobj.h>
#include <shlwapi.h>

#include <SDL3/SDL_misc.h>
#endif

namespace kirari::app::play {
namespace {

// --- Video types and .desktop texts ---

// The common video containers, all read by FFmpeg. AVI has two names in shared-mime-info, and so has
// Matroska since shared-mime-info 2.5 (Arch, CachyOS), which made video/matroska (RFC 9559) the canonical
// one: both are declared, associated and asked.
constexpr std::array<std::string_view, 17> kMimeTypes{
    "video/matroska",     "video/x-matroska", "video/webm",    "video/mp4",  "video/x-m4v",
    "video/quicktime",    "video/x-msvideo",  "video/vnd.avi", "video/mpeg", "video/mp2t",
    "video/x-flv",        "video/x-ms-wmv",   "video/ogg",     "video/3gpp", "video/x-ogm+ogg",
    "video/x-theora+ogg", "video/x-ms-asf"};
// The only table of video extensions: registration, episodes, dropped files, "Open" dialog. .ogm (declared
// x-ogm+ogg type), .vob, .asf and .divx: old anime files that FFmpeg reads.
constexpr std::array<std::string_view, 19> kExtensions{
    ".mkv", ".webm", ".mp4", ".m4v", ".mov", ".avi", ".mpg", ".mpeg", ".ts",  ".m2ts",
    ".mts", ".flv",  ".wmv", ".ogv", ".3gp", ".ogm", ".vob", ".asf",  ".divx"};

constexpr std::string_view kClasses = "Software\\Classes\\";
constexpr std::string_view kCapabilities = "Software\\Kirari\\Capabilities";
constexpr std::string_view kRegisteredApplications = "Software\\RegisteredApplications";

// A string value of a .desktop: "\" is written "\\". The other escapes (\n, \t, \r, \s) are not used: control
// characters are refused before.
std::string desktop_string(std::string_view text) {
  std::string escaped;
  for (const char c : text) {
    if (c == '\\') escaped += '\\';
    escaped += c;
  }
  return escaped;
}

// The Exec argument. In quotes only for a reserved character (Desktop Entry specification): xdg-utils takes
// the first word as it is, quotes included, and finds no executable there. Inside quotes, """, "`", "$" and
// "\" take a backslash; "%" is doubled everywhere (field code); then the string rule applies to everything.
std::string exec_argument(std::string_view text) {
  constexpr std::string_view kReserved = " \t\n\"'\\><~|&;$*?#()`";
  const bool quoted = text.find_first_of(kReserved) != std::string_view::npos;
  std::string argument;
  for (const char c : text) {
    if (c == '"' || c == '`' || c == '$' || c == '\\') argument += '\\';
    if (c == '%') argument += '%';
    argument += c;
  }
  return desktop_string(quoted ? std::format("\"{}\"", argument) : argument);
}

std::string_view file_name(std::string_view windows_path) {
  const std::size_t slash = windows_path.find_last_of("\\/");
  return slash == std::string_view::npos ? windows_path : windows_path.substr(slash + 1);
}

[[maybe_unused]] std::string mime_list() {
  std::string text;
  for (const std::string_view mime : kMimeTypes) text += std::format(" {}", mime);
  return text;
}

// --- Registry and type cache ---

#if defined(_WIN32)

std::wstring wide(std::string_view utf8) {
  if (utf8.empty()) return {};
  const auto size = static_cast<int>(utf8.size());
  const int count = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), size, nullptr, 0);
  std::wstring text(static_cast<std::size_t>(count), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8.data(), size, text.data(), count);
  return text;
}

std::expected<void, Refusal> write_registry(std::span<const RegistryValue> values) {
  for (const RegistryValue& value : values) {
    const std::wstring key = wide(value.key);
    const std::wstring name = wide(value.name);
    const std::wstring data = wide(value.data);
    const LSTATUS status =
        RegSetKeyValueW(HKEY_CURRENT_USER, key.c_str(), value.name.empty() ? nullptr : name.c_str(), REG_SZ,
                        data.c_str(), static_cast<DWORD>((data.size() + 1) * sizeof(wchar_t)));
    if (status != ERROR_SUCCESS)
      return refuse(RefusalCode::FileUnwritable,
                    i18n::tr_format("registry: HKCU\\{} (error {})", value.key, status));
  }
  SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
  return {};
}

// The value in the user's registry is the one this version writes? A missing or different one (an extension
// or an icon a newer version adds) asks for the registration to be written again.
bool registry_holds(const RegistryValue& value) {
  std::array<wchar_t, 2048> data{};
  DWORD size = static_cast<DWORD>(data.size() * sizeof(wchar_t));
  const std::wstring key = wide(value.key);
  const std::wstring name = wide(value.name);
  if (RegGetValueW(HKEY_CURRENT_USER, key.c_str(), value.name.empty() ? nullptr : name.c_str(), RRF_RT_REG_SZ,
                   nullptr, data.data(), &size) != ERROR_SUCCESS)
    return false;
  return std::wstring(data.data()) == wide(value.data);
}

// A key or a value already missing is not an error.
bool removed(LSTATUS status) {
  return status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND;
}

std::expected<void, Refusal> erase_registry(std::string_view executable) {
  for (const std::string& tree : registry_trees(executable)) {
    const LSTATUS status = RegDeleteTreeW(HKEY_CURRENT_USER, wide(tree).c_str());  // the key and its subkeys
    if (!removed(status))
      return refuse(RefusalCode::FileUnwritable,
                    i18n::tr_format("registry: HKCU\\{} (error {})", tree, status));
  }
  RegDeleteKeyW(HKEY_CURRENT_USER, L"Software\\Kirari");  // only empty: nothing else in it is ours
  for (const RegistryValue& value : registry_shared_values()) {
    const LSTATUS status =
        RegDeleteKeyValueW(HKEY_CURRENT_USER, wide(value.key).c_str(), wide(value.name).c_str());
    if (!removed(status))
      return refuse(RefusalCode::FileUnwritable,
                    i18n::tr_format("registry: HKCU\\{}: {} (error {})", value.key, value.name, status));
  }
  SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
  return {};
}

#elif !defined(__APPLE__)

// update-desktop-database recomputes the folder's type cache, which some desktops read rather than the
// .desktop files; without it, those wait for their own pass. Best effort: nothing depends on its success.
void refresh_desktop_database(const std::filesystem::path& dir) {
  for (const char* tool : {"/usr/bin/update-desktop-database", "/usr/local/bin/update-desktop-database"}) {
    std::error_code error;
    if (!std::filesystem::exists(tool, error)) continue;
    const core::ProcessSpec spec{
        .program = tool, .args = {core::to_utf8(dir)}, .timeout = std::chrono::seconds(15)};
    const bool refreshed = core::run_process(spec, [](std::string_view) {}, std::stop_token()).has_value();
    static_cast<void>(refreshed);  // best effort, see above
    return;
  }
}

#endif

}  // namespace

// --- .desktop entry, icon and registry keys ---

std::span<const std::string_view> video_mime_types() {
  return kMimeTypes;
}

std::span<const std::string_view> video_extensions() {
  return kExtensions;
}

const char* video_dialog_pattern() {
  static const std::string pattern = [] {
    // The portal and GTK compare these patterns case-sensitively: "Episode 01.MKV" needs its own.
    std::string joined;
    for (const std::string_view extension : kExtensions) {
      const std::string_view lower = extension.substr(1);
      std::string upper(lower);
      for (char& c : upper) c = core::ascii_upper(c);
      if (!joined.empty()) joined += ';';
      joined += lower;
      if (upper != lower) joined += ';' + upper;
    }
    return joined;
  }();
  return pattern.c_str();
}

std::expected<std::string, Refusal> desktop_entry(const std::filesystem::path& executable,
                                                  bool icon_installed) {
  const std::string path = core::to_utf8(executable);
  const bool control = std::ranges::any_of(path, [](char c) {
    const auto byte = static_cast<unsigned char>(c);
    return byte < 0x20 || byte == 0x7F;
  });
  if (path.empty() || control || !core::is_utf8(path)) {
    return refuse(RefusalCode::FieldOutOfRange,
                  "default player: the player's path does not fit in a .desktop file");
  }
  std::string mimes;
  for (const std::string_view mime : kMimeTypes) mimes += std::format("{};", mime);
  return std::format(
      "[Desktop Entry]\n"
      "Type=Application\n"
      "Version=1.5\n"
      "Name={}\n"
      "GenericName=Video Player\n"
      "GenericName[fr]=Lecteur vidéo\n"
      "Comment=Upscaled and interpolated anime in real time\n"
      "Comment[fr]=Anime agrandi et interpolé en temps réel\n"
      "Icon={}\n"
      "StartupWMClass={}\n"
      "TryExec={}\n"
      "Exec={} %f\n"
      "Terminal=false\n"
      "Categories=AudioVideo;Video;Player;\n"
      "MimeType={}\n",
      kAppName, icon_installed ? kAppId : std::string_view("video-x-generic"), kAppId, desktop_string(path),
      exec_argument(path), mimes);
}

std::expected<std::string, Refusal> window_entry(const std::filesystem::path& executable,
                                                 bool icon_installed) {
  // The path goes through the same refusals as the registration entry: we start from it.
  if (auto full = desktop_entry(executable, icon_installed); !full) return std::unexpected(full.error());
  const std::string path = core::to_utf8(executable);
  return std::format(
      "[Desktop Entry]\n"
      "Type=Application\n"
      "Version=1.5\n"
      "Name={}\n"
      "Icon={}\n"
      "StartupWMClass={}\n"
      "TryExec={}\n"
      "Exec={} %f\n"
      "Terminal=false\n"
      "NoDisplay=true\n",
      kAppName, icon_installed ? kAppId : std::string_view("video-x-generic"), kAppId, desktop_string(path),
      exec_argument(path));
}

std::filesystem::path mimeapps_file(const PlayerPlace& place) {
  if (!place.config.empty()) return place.config / "mimeapps.list";
  if (place.home.empty()) return {};
  return place.home / ".config" / "mimeapps.list";
}

std::string without_desktop_id(std::string_view mimeapps, std::string_view id) {
  std::string out;
  out.reserve(mimeapps.size());
  while (!mimeapps.empty()) {
    const std::size_t end = mimeapps.find('\n');
    std::string_view line = mimeapps.substr(0, end);
    mimeapps.remove_prefix(end == std::string_view::npos ? mimeapps.size() : end + 1);
    const std::size_t equal = line.find('=');
    if (equal == std::string_view::npos || line.starts_with('[') || line.starts_with('#')) {
      out.append(line);
      if (end != std::string_view::npos) out += '\n';
      continue;
    }
    // "video/x-matroska=kirari.desktop;vlc.desktop;": the list without the player's entry.
    std::string kept;
    std::string_view values = line.substr(equal + 1);
    bool removed = false;
    while (!values.empty()) {
      const std::size_t semi = values.find(';');
      const std::string_view value = core::trim(values.substr(0, semi));
      values.remove_prefix(semi == std::string_view::npos ? values.size() : semi + 1);
      if (value == id) {
        removed = true;
      } else if (!value.empty()) {
        kept.append(value);
        kept += ';';
      }
    }
    if (!removed) {
      out.append(line);
    } else if (!kept.empty()) {
      out.append(line.substr(0, equal + 1));
      out += kept;
    } else {
      continue;  // nothing left for this type: the line goes
    }
    if (end != std::string_view::npos) out += '\n';
  }
  return out;
}

namespace {

constexpr std::string_view kDefaultsSection = "[Default Applications]";

// One line of mimeapps.list, "video/mp4=kirari.desktop;vlc.desktop;"; no type for the others.
struct AssociationLine {
  std::string_view type;
  std::vector<std::string_view> applications;
};

AssociationLine association_line(std::string_view line) {
  const std::size_t equal = line.find('=');
  if (equal == std::string_view::npos || line.starts_with('#')) return {};
  AssociationLine read{.type = core::trim(line.substr(0, equal))};
  for (const std::string_view value : core::split(line.substr(equal + 1), ';'))
    if (const std::string_view application = core::trim(value); !application.empty())
      read.applications.push_back(application);
  return read;
}

}  // namespace

std::string default_application(std::string_view mimeapps, std::span<const std::string_view> types) {
  std::vector<std::string> found(types.size());
  bool defaults = false;
  for (std::string_view line : core::split(mimeapps, '\n')) {
    line = core::trim(line);
    if (line.starts_with('[')) defaults = line == kDefaultsSection;
    if (!defaults) continue;
    const AssociationLine read = association_line(line);
    const auto type = std::ranges::find(types, read.type);
    if (type != types.end() && !read.applications.empty())
      found[static_cast<std::size_t>(type - types.begin())] = std::string(read.applications.front());
  }
  const auto first = std::ranges::find_if(found, [](const std::string& one) { return !one.empty(); });
  return first == found.end() ? std::string() : *first;
}

std::string with_default_id(std::string_view mimeapps, std::string_view id,
                            std::span<const std::string_view> types) {
  std::vector<std::string> lines;
  if (!mimeapps.empty() && mimeapps.back() == '\n') mimeapps.remove_suffix(1);
  if (!mimeapps.empty())
    for (const std::string_view line : core::split(mimeapps, '\n')) lines.emplace_back(line);
  auto section =
      std::ranges::find_if(lines, [](const std::string& l) { return core::trim(l) == kDefaultsSection; });
  if (section == lines.end()) section = lines.insert(lines.end(), std::string(kDefaultsSection));
  auto at = section + 1;
  std::vector<std::string_view> missing(types.begin(), types.end());
  // The types are added after the last line of the section, before the blank line that follows it.
  auto last = at;
  for (; at != lines.end() && !at->starts_with('['); ++at) {
    const AssociationLine read = association_line(*at);
    if (!core::trim(*at).empty()) last = at + 1;
    if (std::erase(missing, read.type) == 0) continue;
    std::string line = std::format("{}={};", read.type, id);
    for (const std::string_view application : read.applications)
      if (application != id) line += std::format("{};", application);
    *at = std::move(line);
  }
  std::vector<std::string> added;
  added.reserve(missing.size());
  for (const std::string_view type : missing) added.push_back(std::format("{}={};", type, id));
  lines.insert(last, added.begin(), added.end());
  std::string text;
  for (const std::string& line : lines) text += line + '\n';
  return text;
}

std::filesystem::path desktop_file(const PlayerPlace& place) {
  const std::filesystem::path data = place.data.empty() ? place.home / ".local" / "share" : place.data;
  return data / "applications" / std::string(kDesktopId);
}

std::filesystem::path window_desktop_file(const PlayerPlace& place) {
  return desktop_file(place).parent_path() / std::string(kWindowDesktopId);
}

#if !defined(_WIN32) && !defined(__APPLE__)
// The player's icon under <data>/icons/hicolor, where the desktop looks for it by its name. It comes from
// kirari.png next to the executable (the Linux package ships it); without it, the entry keeps the generic
// icon.
std::filesystem::path icon_file(const PlayerPlace& place) {
  const std::filesystem::path data = place.data.empty() ? place.home / ".local" / "share" : place.data;
  return data / "icons" / "hicolor" / "256x256" / "apps" / (std::string(kAppId) + ".png");
}

bool install_icon(const PlayerPlace& place) {
  namespace fs = std::filesystem;
  std::error_code error;
  const fs::path source = place.executable.parent_path() / "kirari.png";
  if (!fs::is_regular_file(source, error)) return false;
  const fs::path target = icon_file(place);
  // By content: a new logo of the same size (a PNG compressed again) replaces the old one, and atomically, so
  // the desktop never reads half an icon.
  constexpr std::uintmax_t kMaxIconBytes = std::uintmax_t{8} << 20;
  const auto wanted = core::read_binary_file(source, kMaxIconBytes);
  if (!wanted) return false;
  if (const auto current = core::read_binary_file(target, kMaxIconBytes); current && *current == *wanted)
    return true;
  return core::write_atomic(target, *wanted).has_value();
}

// An entry that still names another present executable is not taken over (two installations that alternate
// would rewrite it, with update-desktop-database, at each launch); only the one whose executable has
// disappeared follows this one.
bool names_other_live_launcher(const std::string& current, const std::string& wanted) {
  const auto try_exec = [](const std::string& text) {
    constexpr std::string_view kKey = "\nTryExec=";
    const std::size_t at = text.find(kKey);
    if (at == std::string::npos) return std::string();
    const std::size_t start = at + kKey.size();
    return text.substr(start, text.find('\n', start) - start);
  };
  const std::string old_launcher = try_exec(current);
  if (old_launcher.empty() || old_launcher == try_exec(wanted)) return false;
  std::string path = old_launcher;
  for (std::size_t at = path.find("\\\\"); at != std::string::npos; at = path.find("\\\\", at + 1))
    path.erase(at, 1);  // "\\" in the file: a backslash
  std::error_code error;
  return std::filesystem::is_regular_file(core::path_from_utf8(path), error);
}
#endif

#if defined(_WIN32)
// Does the executable a registry command names ("C:\\x\\kirari.exe" "%1", or without quotes) exist?
bool names_other_live_executable(const std::string& command) {
  if (command.empty()) return false;
  std::string executable;
  if (command.front() == '"') {
    const std::size_t end = command.find('"', 1);
    executable = command.substr(1, end == std::string::npos ? std::string::npos : end - 1);
  } else {
    executable = command.substr(0, command.find(' '));
  }
  if (executable.empty()) return false;
  std::error_code error;
  return std::filesystem::is_regular_file(core::path_from_utf8(executable), error);
}
#endif

#ifdef _WIN32
// The command the ProgId opens videos with, as registered (any copy's); empty if there is none.
std::string registered_command() {
  const std::wstring key = wide(std::format("{}{}\\shell\\open\\command", kClasses, kProgId));
  std::array<wchar_t, 2048> data{};
  DWORD size = static_cast<DWORD>(data.size() * sizeof(wchar_t));
  if (RegGetValueW(HKEY_CURRENT_USER, key.c_str(), nullptr, RRF_RT_REG_SZ, nullptr, data.data(), &size) !=
      ERROR_SUCCESS)
    return {};
  return core::to_utf8(std::filesystem::path(std::wstring(data.data())));
}
#endif

std::filesystem::path user_data(std::filesystem::path pref) {
  if (pref.empty()) return {};
  if (!pref.has_filename()) pref = pref.parent_path();  // SDL's trailing separator
  return pref.parent_path();
}

std::vector<RegistryValue> registry_values(std::string_view executable) {
  const std::string command = std::format("\"{}\" \"%1\"", executable);
  const std::string prog = std::format("{}{}", kClasses, kProgId);
  const std::string app = std::format("{}Applications\\{}", kClasses, file_name(executable));
  std::vector<RegistryValue> values{
      {prog, "", i18n::tr_format("Video ({})", kAppName)},
      {prog + "\\DefaultIcon", "", std::format("\"{}\",0", executable)},
      {prog + "\\shell\\open", "FriendlyAppName", std::string(kAppName)},
      {prog + "\\shell\\open\\command", "", command},
      {app, "FriendlyAppName", std::string(kAppName)},
      {app + "\\shell\\open\\command", "", command},
      {std::string(kCapabilities), "ApplicationName", std::string(kAppName)},
      {std::string(kCapabilities), "ApplicationDescription",
       i18n::tr("Upscaled and interpolated anime in real time")},
      // Settings > Default apps shows this icon rather than a generic one.
      {std::string(kCapabilities), "ApplicationIcon", std::format("\"{}\",0", executable)},
  };
  for (const std::string_view extension : kExtensions) {
    values.push_back({app + "\\SupportedTypes", std::string(extension), ""});
    values.push_back(
        {std::format("{}\\FileAssociations", kCapabilities), std::string(extension), std::string(kProgId)});
    values.push_back({std::format("{}{}\\OpenWithProgids", kClasses, extension), std::string(kProgId), ""});
  }
  values.push_back(
      {std::string(kRegisteredApplications), std::string(kRegisteredName), std::string(kCapabilities)});
  return values;
}

std::vector<std::string> registry_trees(std::string_view executable) {
  return {std::format("{}{}", kClasses, kProgId),
          std::format("{}Applications\\{}", kClasses, file_name(executable)), std::string(kCapabilities)};
}

std::vector<RegistryValue> registry_shared_values() {
  std::vector<RegistryValue> values;
  values.reserve(kExtensions.size() + 1);
  for (const std::string_view extension : kExtensions)
    values.push_back({std::format("{}{}\\OpenWithProgids", kClasses, extension), std::string(kProgId), ""});
  values.push_back({std::string(kRegisteredApplications), std::string(kRegisteredName), ""});
  return values;
}

// --- Registration and removal ---

namespace {
// xdg-mime does not run at each chain opening, "Apply" or episode: the answer is kept kDefaultFresh and
// forgotten after a registration or a removal. The question goes out on a thread of its own (xdg-mime can
// take 10 s, twice); as long as it has no answer, the player is not called "default". generation sets aside
// the answer to a question asked before a registration or a removal.
std::mutex g_default_mutex;           // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::optional<bool> g_default_known;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
// When it was asked: the answer is asked again after this delay. Under Windows, the setting is changed in the
// system's settings page, after the click; kept for the whole session, the value would stay wrong.
std::chrono::steady_clock::time_point
    g_default_known_at;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
constexpr std::chrono::seconds kDefaultFresh{20};
bool g_default_asking = false;           // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t g_default_generation = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void forget_default_player() {
  const std::scoped_lock lock(g_default_mutex);
  g_default_known.reset();
  g_default_asking = false;
  ++g_default_generation;
}
}  // namespace

#if !defined(_WIN32) && !defined(__APPLE__)
namespace {
// In an AppImage the executable is mounted at a temporary place: the entry points to the .AppImage file
// itself. The variable is validated as for the relaunch: one inherited from another AppImage (a terminal
// inside an IDE packaged that way) would register that application in place of the player.
std::filesystem::path launcher_of(const PlayerPlace& place) {
  const std::string image = appimage_launcher();
  return image.empty() ? place.executable : std::filesystem::path(image);
}
}  // namespace
#endif

std::expected<std::string, Refusal> register_player(const PlayerPlace& place) {
  forget_default_player();
#if defined(_WIN32)
  if (auto written = write_registry(registry_values(core::to_utf8(place.executable))); !written)
    return std::unexpected(std::move(written.error()));
  return i18n::tr_format(
      "Kirari is in \"Open with\". To make it the default: \"Make this the default player\" in Settings > "
      "General > Application, or Settings > Apps > Default apps > {}.",
      kAppName);
#elif defined(__APPLE__)
  static_cast<void>(place);
  return std::string(i18n::tr(
      "Kirari.app already declares the videos it opens. To make it the default: right-click a video > "
      "Get Info > Open with: Kirari > Change All."));
#else
  if (place.home.empty() && place.data.empty())
    return refuse(RefusalCode::FieldMissing, i18n::tr("default player: home folder unknown"));
  auto text = desktop_entry(launcher_of(place), install_icon(place));
  if (!text) return std::unexpected(std::move(text.error()));
  const std::filesystem::path file = desktop_file(place);
  if (auto written = core::write_text_atomically(file, *text); !written)
    return std::unexpected(written.error());
  std::error_code ignored;
  std::filesystem::remove(window_desktop_file(place), ignored);  // the registration entry replaces it
  refresh_desktop_database(file.parent_path());
  return i18n::tr_format(
      "Kirari is in \"Open with\" ({}). To make it the default: \"Make this the default player\" in Settings "
      "> "
      "General > Application, or xdg-mime default {}{}",
      core::to_utf8(file), kDesktopId, mime_list());
#endif
}

bool refresh_registration(const PlayerPlace& place) {
#if defined(_WIN32)
  // Registered if the ProgId has its command; to redo if it names another executable.
  const std::vector<RegistryValue> values = registry_values(core::to_utf8(place.executable));
  const auto command = std::ranges::find_if(values, [](const RegistryValue& value) {
    return value.key.ends_with("Kirari.Video\\shell\\open\\command");
  });
  if (command == values.end()) return false;
  const std::string current = registered_command();
  if (current.empty()) return false;
  // The same executable: written again only if this version's Capabilities differ (an extension, the icon),
  // like the Linux entry compared whole. Not on the translated description: this runs at launch, before the
  // interface's language is set, and would rewrite a French registration in English at each launch.
  if (current == command->data)
    return !std::ranges::all_of(values, [](const RegistryValue& value) {
      return !value.key.starts_with(kCapabilities) || value.name == "ApplicationDescription" ||
             registry_holds(value);
    }) && write_registry(values).has_value();
  // A command that still names another present kirari.exe (a published version and a development folder) is
  // not taken over: two installations that alternate would rewrite it, and Explorer would reload its icons
  // and associations (SHCNE_ASSOCCHANGED), at each launch. Only a command whose executable has disappeared
  // follows this one, like the Linux entry.
  if (names_other_live_executable(current)) return false;
  return write_registry(values).has_value();
#elif defined(__APPLE__)
  static_cast<void>(place);
  return false;  // the Info.plist follows Kirari.app wherever it is
#else
  // Registered if the entry exists; to redo if it is no longer this executable's.
  const std::filesystem::path file = desktop_file(place);
  std::error_code error;
  if ((place.home.empty() && place.data.empty()) || !std::filesystem::is_regular_file(file, error))
    return false;
  const auto wanted = desktop_entry(launcher_of(place), install_icon(place));
  std::ifstream in(file, std::ios::binary);
  const std::string current{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (!wanted || current == *wanted || names_other_live_launcher(current, *wanted)) return false;
  if (!core::write_text_atomically(file, *wanted)) return false;
  refresh_desktop_database(file.parent_path());
  return true;
#endif
}

bool make_window_known(const PlayerPlace& place) {
#if defined(_WIN32) || defined(__APPLE__)
  static_cast<void>(place);
  return false;  // the executable (Windows) or Kirari.app (macOS) carries its icon
#else
  if (place.home.empty() && place.data.empty()) return false;
  const std::filesystem::path file = window_desktop_file(place);
  std::error_code error;
  if (std::filesystem::is_regular_file(desktop_file(place), error)) {
    std::filesystem::remove(file, error);  // registered: the registration entry already carries the app_id
    return false;
  }
  const auto wanted = window_entry(launcher_of(place), install_icon(place));
  if (!wanted) return false;
  std::string current;
  if (std::ifstream in(file, std::ios::binary); in)
    current.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  if (current == *wanted || names_other_live_launcher(current, *wanted)) return false;
  // No update-desktop-database: the entry has no MIME type; the desktop sees it through its folder.
  return core::write_text_atomically(file, *wanted).has_value();
#endif
}

std::expected<std::string, Refusal> unregister_player(const PlayerPlace& place) {
  forget_default_player();
#if defined(_WIN32)
  // Another copy registered and still there (a portable one beside the installed one): its "Open with" and
  // default app stay; the uninstaller of this copy does not take them away.
  const std::string registered = registered_command();
  const std::string mine = std::format("\"{}\" \"%1\"", core::to_utf8(place.executable));
  if (!registered.empty() && registered != mine && names_other_live_executable(registered))
    return std::string(i18n::tr("Kirari was not registered: nothing to remove."));
  if (auto erased = erase_registry(core::to_utf8(place.executable)); !erased)
    return std::unexpected(std::move(erased.error()));
  return std::string(i18n::tr("Kirari is no longer in \"Open with\"."));
#elif defined(__APPLE__)
  static_cast<void>(place);
  return std::string(
      i18n::tr("On macOS the registration follows Kirari.app: remove it by trashing the app."));
#else
  if (place.home.empty() && place.data.empty())
    return refuse(RefusalCode::FieldMissing, i18n::tr("default player: home folder unknown"));
  const std::filesystem::path file = desktop_file(place);
  // Another copy registered and still there: its entry, its icon and its default stay, as on Windows.
  if (const auto current = core::read_text_file_if_present(file);
      current && *current &&
      names_other_live_launcher(**current, desktop_entry(launcher_of(place)).value_or(std::string())))
    return std::string(i18n::tr("Kirari was not registered: nothing to remove."));
  std::error_code error;
  // The hidden entry goes too, with the icon; the next launch puts them back.
  std::filesystem::remove(window_desktop_file(place), error);
  error.clear();
  const bool registered = std::filesystem::remove(file, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable, std::format("{}: {}", core::to_utf8(file), error.message()));
  std::filesystem::remove(icon_file(place), error);
  // The lines xdg-mime default wrote no longer point to anything; removed, even when the entry was already
  // gone (deleted by hand): the desktop would otherwise keep a default that no longer exists.
  bool cleaned_mimeapps = false;
  if (const std::filesystem::path mimeapps = mimeapps_file(place); !mimeapps.empty()) {
    if (auto text = core::read_text_file_if_present(mimeapps); text && *text) {
      if (const std::string cleaned = without_desktop_id(**text, kDesktopId); cleaned != **text)
        cleaned_mimeapps = core::write_text_atomically(mimeapps, cleaned).has_value();
    }
  }
  if (!registered && !cleaned_mimeapps)
    return std::string(i18n::tr("Kirari was not registered: nothing to remove."));
  refresh_desktop_database(file.parent_path());
  return std::string(i18n::tr("Kirari is no longer in \"Open with\"."));
#endif
}

std::expected<void, Refusal> set_default_with(const std::filesystem::path& xdg_mime,
                                              const PlayerPlace& place) {
  core::ProcessSpec spec{
      .program = xdg_mime, .args = {"default", std::string(kDesktopId)}, .timeout = std::chrono::seconds(30)};
  for (const std::string_view mime : kMimeTypes) spec.args.emplace_back(mime);
  std::string last;
  auto run = core::run_process(spec, [&](std::string_view line) { last = line; }, std::stop_token());
  if (!run) return std::unexpected(std::move(run.error()));
  if (run->kind == core::ExitKind::Exited && run->code == 0) return {};
  log_channel("app")->info("xdg-mime: {} {}; mimeapps.list written by the player", core::describe(*run),
                           last);
  const std::filesystem::path mimeapps = mimeapps_file(place);
  if (mimeapps.empty())
    return refuse(RefusalCode::FieldMissing, i18n::tr("default player: home folder unknown"));
  const auto text = core::read_text_file_if_present(mimeapps);
  if (!text) return std::unexpected(text.error());
  return core::write_text_atomically(mimeapps,
                                     with_default_id(text->value_or(std::string()), kDesktopId, kMimeTypes));
}

bool player_registered(const PlayerPlace& place) {
#if defined(_WIN32)
  static_cast<void>(place);
  return !registered_command().empty();
#elif defined(__APPLE__)
  static_cast<void>(place);
  return true;
#else
  std::error_code error;
  return std::filesystem::is_regular_file(desktop_file(place), error);
#endif
}

std::expected<std::string, Refusal> choose_as_default(const PlayerPlace& place) {
  auto registered = register_player(place);
  if (!registered) return registered;
  return default_once_registered(place, *registered);
}

namespace {
std::expected<std::string, Refusal> make_default([[maybe_unused]] const PlayerPlace& place,
                                                 [[maybe_unused]] const std::string& registered) {
#if defined(_WIN32)
  // Windows 11 opens the player's page, with "Set default" for all its types; Windows 10 opens the list of
  // default apps.
  if (!SDL_OpenURL(std::format("ms-settings:defaultapps?registeredAppUser={}", kRegisteredName).c_str()))
    return registered;
  return i18n::tr_format(
      "Settings opened on {}: \"Set default\" at the top of the page, or one type at a time.", kAppName);
#elif defined(__APPLE__)
  return registered;
#else
  // No search in PATH (core/process.h): the locations of the xdg-utils packages.
  for (const char* tool : {"/usr/bin/xdg-mime", "/usr/local/bin/xdg-mime", "/bin/xdg-mime"}) {
    std::error_code error;
    if (!std::filesystem::exists(tool, error)) continue;
    if (auto set = set_default_with(tool, place); !set) return std::unexpected(std::move(set.error()));
    return std::string(i18n::tr("Kirari is now the video player (mkv, mp4, webm, avi, mov…)."));
  }
  return refuse(
      RefusalCode::LibraryUnavailable,
      i18n::tr("xdg-mime not found (xdg-utils package): right-click a video > Open with > Kirari and "
               "tick \"always\""));
#endif
}
}  // namespace

std::expected<std::string, Refusal> default_once_registered(const PlayerPlace& place,
                                                            const std::string& registered) {
  auto made = make_default(place, registered);
  // A question asked while xdg-mime default ran (the page refreshes every few seconds) got the old answer:
  // asked again, rather than kept kDefaultFresh after the success message.
  forget_default_player();
  return made;
}

// --- Default player? ---

bool default_handler_is_kirari(std::string_view query_output) {
  while (!query_output.empty() &&
         (query_output.back() == '\n' || query_output.back() == '\r' || query_output.back() == ' '))
    query_output.remove_suffix(1);
  return query_output == kDesktopId;
}

namespace {

// The two containers that are opened most: Kirari is the default player if it is for both. The second
// question only goes out if the first says yes.
#if defined(_WIN32)
constexpr std::array<std::string_view, 2> kAskedExtensions{".mkv", ".mp4"};

// The user's choice, which Windows keeps under FileExts\<extension>\UserChoice (ProgId).
std::string user_choice(std::string_view extension) {
  const std::wstring key = wide(std::format(
      "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\{}\\UserChoice", extension));
  std::array<wchar_t, 256> data{};
  DWORD size = static_cast<DWORD>(data.size() * sizeof(wchar_t));
  if (RegGetValueW(HKEY_CURRENT_USER, key.c_str(), L"ProgId", RRF_RT_REG_SZ, nullptr, data.data(), &size) !=
      ERROR_SUCCESS)
    return {};
  return core::to_utf8(std::filesystem::path(std::wstring(data.data())));
}

// The executable Windows associates with the extension for "open", by the system's rule (UserChoice,
// UserChoiceLatest of recent Windows 11, machine rules) and not by the UserChoice key alone.
std::string associated_executable(std::string_view extension) {
  const std::wstring name = wide(std::string(extension));
  std::array<wchar_t, 1024> data{};
  DWORD size = static_cast<DWORD>(data.size());
  if (FAILED(AssocQueryStringW(ASSOCF_NOTRUNCATE, ASSOCSTR_EXECUTABLE, name.c_str(), L"open", data.data(),
                               &size)))
    return {};
  return core::to_utf8(std::filesystem::path(std::wstring(data.data())));
}
#elif !defined(__APPLE__)
// The names of Matroska, the one of this system's files first: a desktop records the user's choice under it.
std::array<std::string_view, 2> matroska_types() {
  std::error_code error;
  if (std::filesystem::exists("/usr/share/mime/video/matroska.xml", error))
    return {"video/matroska", "video/x-matroska"};
  return {"video/x-matroska", "video/matroska"};
}

bool xdg_default_is_kirari(const char* tool, std::string_view mime) {
  const core::ProcessSpec spec{
      .program = tool, .args = {"query", "default", std::string(mime)}, .timeout = std::chrono::seconds(10)};
  // All the lines (stdout and stderr mixed): a Qt or KDE warning written after the identifier must not make
  // it compare anything other than the .desktop entry.
  bool found = false;
  auto run = core::run_process(
      spec, [&](std::string_view line) { found = found || default_handler_is_kirari(line); },
      std::stop_token());
  return run && run->kind == core::ExitKind::Exited && run->code == 0 && found;
}
#endif

bool query_default_player([[maybe_unused]] const std::filesystem::path& mimeapps) {
#if defined(_WIN32)
  // The system's answer first (it follows UserChoiceLatest on recent Windows 11): a UserChoice key left on
  // Kirari after the user chose another player does not win over it. UserChoice only without an answer.
  return std::ranges::all_of(kAskedExtensions, [](std::string_view extension) {
    const std::string executable = associated_executable(extension);
    if (!executable.empty()) return executable_is_kirari(executable);
    return user_choice_is_kirari(user_choice(extension));
  });
#elif defined(__APPLE__)
  return false;  // the Finder does not say it without LaunchServices: the checkbox is enough
#else
  // The user's own choice first, read where the desktops read it: xdg-mime skips an entry whose Exec it does
  // not parse (a path with a space). It answers for the types the user never chose.
  const std::string chosen = core::read_text_file(mimeapps).value_or(std::string());
  const auto opens = [&chosen](std::span<const std::string_view> types) {
    if (const std::string application = default_application(chosen, types); !application.empty())
      return application == kDesktopId;
    for (const char* tool : {"/usr/bin/xdg-mime", "/usr/local/bin/xdg-mime", "/bin/xdg-mime"}) {
      std::error_code error;
      if (std::filesystem::exists(tool, error)) return xdg_default_is_kirari(tool, types.front());
    }
    return false;
  };
  constexpr std::array<std::string_view, 1> kMp4{"video/mp4"};
  return opens(matroska_types()) && opens(kMp4);
#endif
}
}  // namespace

bool user_choice_is_kirari(std::string_view prog_id) {
  // "Open with > Always" writes "Applications\kirari.exe" and not our ProgId.
  constexpr std::string_view kApplication = "Applications\\kirari.exe";
  if (prog_id == kProgId) return true;
  return prog_id.size() == kApplication.size() &&
         std::ranges::equal(prog_id, kApplication,
                            [](char a, char b) { return core::ascii_lower(a) == core::ascii_lower(b); });
}

bool executable_is_kirari(std::string_view executable) {
  const std::size_t cut = executable.find_last_of("/\\");
  const std::string_view name = cut == std::string_view::npos ? executable : executable.substr(cut + 1);
  return core::ascii_lower(name) == "kirari.exe";
}

bool is_default_player(const PlayerPlace& place) {
  const std::scoped_lock lock(g_default_mutex);
  const bool fresh = g_default_known && std::chrono::steady_clock::now() - g_default_known_at < kDefaultFresh;
  if (fresh) return *g_default_known;
  const bool stale_answer = g_default_known.value_or(false);  // the previous one, until the new one comes
  if (!g_default_asking) {
    g_default_asking = true;
    const std::uint64_t generation = g_default_generation;
    // Through start_thread, guarded by abandon_thread: the question (xdg-mime, 10 s at most, twice) does not
    // hold back the exit and is not a detached thread outside core/thread.h.
    const auto finished = std::make_shared<std::atomic<bool>>(false);
    auto started = start_thread(
        "default-player", ThreadReport([](const Refusal&) {}),
        [generation, finished, mimeapps = mimeapps_file(place)](const std::stop_token&, const ThreadReport&) {
          bool answer = false;
          try {
            answer = query_default_player(mimeapps);
          } catch (...) {  // NOLINT(bugprone-empty-catch): without an answer, not default
          }
          {
            const std::scoped_lock done(g_default_mutex);
            if (generation == g_default_generation) {
              g_default_known = answer;
              g_default_known_at = std::chrono::steady_clock::now();
              g_default_asking = false;
            }
          }
          finished->store(true);
        });
    if (started) {
      abandon_thread(std::move(*started), [finished] { return finished->load(); });
    } else {  // no thread: the question is not asked, the player is not called default
      g_default_known = false;
      g_default_known_at = std::chrono::steady_clock::now();
      g_default_asking = false;
    }
  }
  return stale_answer;
}

}  // namespace kirari::app::play
