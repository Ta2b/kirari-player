// The player's keys in the user's registry (HKCU), which make it one of the video players of Windows: a
// ProgId, "Open with" for the video extensions, and Capabilities, which Settings > Default apps reads. What
// is written and what removal erases are the same lists on every system, for the tests; only Windows writes
// them.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::string_view kProgId = "Kirari.Video";
inline constexpr std::string_view kRegisteredName = "Kirari";  // HKCU\Software\RegisteredApplications
// What Settings > Default apps reads.
inline constexpr std::string_view kCapabilities = "Software\\Kirari\\Capabilities";

// A string value (REG_SZ) of the user's registry, in UTF-8: key under HKEY_CURRENT_USER, name (empty: the
// key's default value), data.
struct RegistryValue {
  std::string key;
  std::string name;
  std::string data;
  friend bool operator==(const RegistryValue&, const RegistryValue&) = default;
};
// What registration writes for the executable, Windows path in UTF-8 ("C:\…\kirari.exe").
std::vector<RegistryValue> registry_values(std::string_view executable);
// What removal erases: the player's keys whole, then its values in the shared keys (extensions,
// RegisteredApplications), whose rest does not belong to it.
std::vector<std::string> registry_trees(std::string_view executable);
std::vector<RegistryValue> registry_shared_values();

#ifdef _WIN32
std::expected<void, Refusal> write_registry(std::span<const RegistryValue> values);
std::expected<void, Refusal> erase_registry(std::string_view executable);
// A string value (REG_SZ) of the user's registry; name empty: the key's default value. Nothing without one.
std::optional<std::string> read_registry_text(std::string_view key, std::string_view name = {});
// The value in the user's registry is the one this version writes? A missing or different one (an extension
// or an icon a newer version adds) asks for the registration to be written again.
bool registry_holds(const RegistryValue& value);
// The command the ProgId opens videos with, as registered (any copy's); empty if there is none.
std::string registered_command();
// Does the executable a registry command names ("C:\\x\\kirari.exe" "%1", or without quotes) exist?
bool names_other_live_executable(const std::string& command);
#endif

}  // namespace kirari::app::play
