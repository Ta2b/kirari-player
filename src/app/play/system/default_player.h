// The default player: Kirari registers with the system to appear in "Open with" and be able to become the
// video player ("kirari --register", Settings > General > Application).
//
//   Linux:    a .desktop file in $XDG_DATA_HOME/applications, ~/.local/share/applications
//             without the variable (XDG Desktop Entry specification); "Set as default" gives
//             it to xdg-mime for each video type.
//   Windows:  the user's registry keys (HKCU) for a ProgID, the video extensions and
//             Capabilities, which Settings > Default apps offers. Windows lets no program
//             choose itself: "Set as default" opens that page.
//   macOS:    nothing to write, Kirari.app's Info.plist declares the videos it opens
//             (tools/release/package-macos.sh); the Finder does the rest.
//
// Nothing is read from the environment here: the user's folders come from SDL and config_home (main.cpp), the
// AppImage's launcher from appimage_launcher (relaunch_args.h), which validates APPIMAGE.
#pragma once

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// Where the player lives.
struct PlayerPlace {
  std::filesystem::path executable;  // kirari or kirari.exe, absolute path
  std::filesystem::path home;        // user's folder (SDL_GetUserFolder)
  // User data, SDL_GetPrefPath's (user_data): under Linux $XDG_DATA_HOME, ~/.local/share without the
  // variable. Empty: <home>/.local/share. Only used for registration.
  std::filesystem::path data;
  // The user's configuration folder (config_home: $XDG_CONFIG_HOME first), where xdg-mime writes
  // mimeapps.list. Empty: <home>/.config.
  std::filesystem::path config;
  // The player's own folder (SDL_GetPrefPath): update.toml and update-downloads/ live there.
  std::filesystem::path app_data;
  // The user's player, holder of the single instance: only it downloads and installs updates.
  bool installs = false;
};

inline constexpr std::string_view kAppName = "Kirari Player";
// The application's identifier (Wayland app_id, X11 WM_CLASS, icon name) and that of its .desktop entry: the
// desktop ties the window to the entry by the first one.
inline constexpr std::string_view kAppId = "io.github.ta2b.kirari";
inline constexpr std::string_view kDesktopId = "io.github.ta2b.kirari.desktop";
// The hidden entry of a player that was never registered: GNOME (Mutter) does not read the icon the window
// gives (xdg-toplevel-icon); without an entry whose StartupWMClass or name equals the app_id, its dock shows
// the generic icon and the raw app_id. This one tells it, without "Open with" or a menu entry.
inline constexpr std::string_view kWindowDesktopId = "io.github.ta2b.kirari.window.desktop";
inline constexpr std::string_view kProgId = "Kirari.Video";
inline constexpr std::string_view kRegisteredName = "Kirari";  // HKCU\Software\RegisteredApplications

// The video types offered to the system: MIME types (Linux) and extensions (Windows).
std::span<const std::string_view> video_mime_types();
std::span<const std::string_view> video_extensions();
// The same extensions for SDL's "Open a video" dialog ("mkv;webm;…"), valid until exit.
const char* video_dialog_pattern();

// The player's .desktop. FieldOutOfRange refusal for a path a line cannot carry (line break, control
// character, malformed UTF-8). icon_installed: the player's icon is under <data>/icons (otherwise the generic
// icon of a video player).
std::expected<std::string, Refusal> desktop_entry(const std::filesystem::path& executable,
                                                  bool icon_installed = false);
// <data>/applications/io.github.ta2b.kirari.desktop; without data, under <home>/.local/share.
std::filesystem::path desktop_file(const PlayerPlace& place);
// The hidden entry (kWindowDesktopId): name, icon and app_id of the window, NoDisplay, no MIME type. Same
// refusals as desktop_entry.
std::expected<std::string, Refusal> window_entry(const std::filesystem::path& executable,
                                                 bool icon_installed = false);
// <data>/applications/io.github.ta2b.kirari.window.desktop, next to desktop_file.
std::filesystem::path window_desktop_file(const PlayerPlace& place);
// At launch, before the window: a player that was never registered puts down its hidden entry and its icon,
// so that the desktop (GNOME) ties the window to its name and its logo; a registered player removes its own,
// the registration entry is enough. Returns true if it wrote. Linux only; elsewhere, nothing. Like
// refresh_registration, an entry that names another present executable is not taken over.
bool make_window_known(const PlayerPlace& place);
// The mimeapps.list xdg-mime writes to: <config>/mimeapps.list, otherwise <home>/.config/mimeapps.list;
// empty without either folder.
std::filesystem::path mimeapps_file(const PlayerPlace& place);
// The application mimeapps.list makes the default (the first of [Default Applications]) for the first of
// these types it names; empty when it names none of them.
std::string default_application(std::string_view mimeapps, std::span<const std::string_view> types);
// The text of mimeapps.list with the entry id as the default of each type, the applications already there
// after it.
std::string with_default_id(std::string_view mimeapps, std::string_view id,
                            std::span<const std::string_view> types);
// The text of mimeapps.list without the entry id in the type lists; an emptied list removes its line, the
// rest is returned as it is.
std::string without_desktop_id(std::string_view mimeapps, std::string_view id);

// The user's data according to SDL's preferences folder (<data>/kirari/, SDL_GetPrefPath("", "kirari"));
// empty for an empty folder.
std::filesystem::path user_data(std::filesystem::path pref);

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

// At launch: an already registered player whose executable has moved (portable folder moved, AppImage
// renamed) registers again at its new place, without asking anything. Returns true if it did; nothing is
// written for a player that was never registered.
bool refresh_registration(const PlayerPlace& place);
// Registers the player; returns what was done and what remains to do oneself.
std::expected<std::string, Refusal> register_player(const PlayerPlace& place);
// Removes the registration (nothing to remove is not an error).
std::expected<std::string, Refusal> unregister_player(const PlayerPlace& place);
// Registers the player and makes it the video player where the system allows it (Linux: xdg-mime), otherwise
// opens the system page that does it (Windows) or says how to do it (macOS).
std::expected<std::string, Refusal> choose_as_default(const PlayerPlace& place);
// The second half of choose_as_default, for whoever has just registered the player: the assistant does not
// run update-desktop-database again (15 s at most) right after having run it. registered: what
// register_player returned, taken back where the system does not let anything more be done.
std::expected<std::string, Refusal> default_once_registered(const PlayerPlace& place,
                                                            const std::string& registered);
// Linux: asks xdg_mime to make the registered player the default; mimeapps.list is written here when it
// refuses (xdg-utils does not read a path with a space, which must be quoted in Exec). Exposed for the tests.
std::expected<void, Refusal> set_default_with(const std::filesystem::path& xdg_mime,
                                              const PlayerPlace& place);
// Is the player registered, this copy or another one?
bool player_registered(const PlayerPlace& place);

// Does the output of "xdg-mime query default <type>" designate this player?
bool default_handler_is_kirari(std::string_view query_output);
// Windows: UserChoice's ProgId (FileExts\.mkv\UserChoice) designates Kirari.
bool user_choice_is_kirari(std::string_view prog_id);
// Windows: the executable the system associates with the extension (AssocQueryString) is kirari.exe. A path
// of any form, without a registry entry; only its file part counts.
bool executable_is_kirari(std::string_view executable);
// Is this player already the video player, for MKV and MP4? Linux: mimeapps.list, then xdg-mime; Windows:
// UserChoice; macOS: unknown (false). Never blocks: the first time, the question goes out on a thread of its
// own and the answer is false until it arrives.
bool is_default_player(const PlayerPlace& place);

}  // namespace kirari::app::play
