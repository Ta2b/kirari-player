// The player's registry keys (interface in player_registry.h).
#include "app/play/system/player_registry.h"

#include <cstddef>
#include <format>
#include <system_error>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/system/default_player.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#include <array>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// The shell after windows.h.
#include <shlobj.h>
#endif

namespace kirari::app::play {

// --- What registration writes ---

namespace {

constexpr std::string_view kClasses = "Software\\Classes\\";
constexpr std::string_view kRegisteredApplications = "Software\\RegisteredApplications";

std::string_view file_name(std::string_view windows_path) {
  const std::size_t slash = windows_path.find_last_of("\\/");
  return slash == std::string_view::npos ? windows_path : windows_path.substr(slash + 1);
}

}  // namespace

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
  for (const std::string_view extension : video_extensions()) {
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
  values.reserve(video_extensions().size() + 1);
  for (const std::string_view extension : video_extensions())
    values.push_back({std::format("{}{}\\OpenWithProgids", kClasses, extension), std::string(kProgId), ""});
  values.push_back({std::string(kRegisteredApplications), std::string(kRegisteredName), ""});
  return values;
}

// --- Which copy a command opens ---

std::string command_executable(std::string_view command) {
  if (!command.starts_with('"')) return std::string(command.substr(0, command.find(' ')));
  command.remove_prefix(1);
  return std::string(command.substr(0, command.find('"')));
}

bool opens_executable(std::string_view command, const std::filesystem::path& executable) {
  const std::string named = command_executable(command);
  if (named.empty()) return false;
  std::error_code error;
  return named == core::to_utf8(executable) ||
         std::filesystem::equivalent(core::path_from_utf8(named), executable, error);
}

bool names_other_live_executable(std::string_view command, const std::filesystem::path& executable) {
  const std::string named = command_executable(command);
  std::error_code error;
  return !named.empty() && !opens_executable(command, executable) &&
         std::filesystem::is_regular_file(core::path_from_utf8(named), error);
}

// --- The user's registry ---

#ifdef _WIN32

namespace {

std::wstring wide(std::string_view utf8) {
  if (utf8.empty()) return {};
  const auto size = static_cast<int>(utf8.size());
  const int count = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), size, nullptr, 0);
  std::wstring text(static_cast<std::size_t>(count), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8.data(), size, text.data(), count);
  return text;
}

// A key or a value already missing is not an error.
bool removed(LSTATUS status) {
  return status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND;
}

}  // namespace

std::optional<std::string> read_registry_text(std::string_view key, std::string_view name) {
  std::array<wchar_t, 2048> data{};
  DWORD size = static_cast<DWORD>(data.size() * sizeof(wchar_t));
  const std::wstring value = wide(name);
  if (RegGetValueW(HKEY_CURRENT_USER, wide(key).c_str(), name.empty() ? nullptr : value.c_str(),
                   RRF_RT_REG_SZ, nullptr, data.data(), &size) != ERROR_SUCCESS)
    return std::nullopt;
  return core::to_utf8(std::filesystem::path(std::wstring(data.data())));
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

bool registry_holds(const RegistryValue& value) {
  return read_registry_text(value.key, value.name) == value.data;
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

std::string registered_command() {
  return read_registry_text(std::format("{}{}\\shell\\open\\command", kClasses, kProgId))
      .value_or(std::string());
}

#endif

}  // namespace kirari::app::play
