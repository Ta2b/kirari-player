// The system's language, for the default preferred languages (Japanese audio and subtitles in the system's
// language, then audio in the system's language without subtitles). Read once at startup
// (set_system_language): under KDE Plasma in plasma-localerc (System Settings > Language), then through SDL
// (Windows: the user's display languages; Linux and macOS: the session's).
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "media/selection.h"

namespace kirari::app::play {

// The user's languages, the preferred one first, as tags ("fr_FR", "en-US", "fr"). config: the user's
// configuration folder (config_home), where KDE stores plasma-localerc; empty, only SDL is read.
std::vector<std::string> system_locales(const std::filesystem::path& config);

// KDE Plasma's languages read from the text of plasma-localerc ([Translations] LANGUAGE, "fr:en_US") or,
// failing that, from kdeglobals ([Locale] Language); empty without them.
std::vector<std::string> kde_locales(std::string_view plasma_localerc, std::string_view kdeglobals);

// gettext's order: LANGUAGE ("fr:en_US"), ignored when the messages locale is C or missing, then the messages
// locale, LC_ALL before LC_MESSAGES before LANG. SDL reads LANG before LANGUAGE: a desktop set to en_US
// formats and the fr language would come out in English.
std::vector<std::string> gettext_locales(std::string_view language, std::string_view lc_all,
                                         std::string_view lc_messages, std::string_view lang);

// The code (ISO 639-2/B, "fre") of the first language of locales that the preferred-language menus offer;
// "eng" without any.
std::string pick_menu_language(std::span<const std::string> locales);

// The simple choice of languages (Languages > Languages, wizard): the original version subtitled in one's
// language, or the version dubbed in one's language; Custom: the preferences set one by one (Advanced).
enum class LanguageVersion : std::uint8_t { Original, Dubbed, Custom };
inline constexpr std::size_t kLanguageVersionCount = 3;
std::string_view version_name(LanguageVersion version);  // "original", "dubbed", "custom" (play.toml)
std::optional<LanguageVersion> version_from_name(std::string_view name);

// The track preferences of a language (ISO 639-2/B code, "fre") and a version. The original: the track the
// file marks as original, then Japanese, then Chinese (Chinese animation), subtitled in one's language, then
// Japanese subtitled in English, finally one's language dubbed without subtitles. The dubbed one: one's
// language without subtitles first, then the same sequence as the original. Audio in one's own language never
// takes subtitles. Custom has no sequence of its own: the original's.
std::vector<media::LanguagePreset> language_presets_for(std::string_view own, LanguageVersion version);
// The two default preferences from before the simple choice ({jpn, X}, {X, ""}): the language X, to read an
// old play.toml back as the original in that language; nothing for other preferences.
std::optional<std::string> legacy_default_language(const std::vector<media::LanguagePreset>& presets);

// The desktop's reduced motion, read at startup for the default of "Reduce animations" in the wizard: KDE
// ([KDE] AnimationDurationFactor=0 in kdeglobals), GTK (gtk-enable-animations=false in settings.ini, which
// GNOME copies there), Windows (system animations turned off). The texts, pure, for the tests.
bool reduced_motion_in(std::string_view kdeglobals, std::string_view gtk_settings);
bool system_reduces_motion(const std::filesystem::path& config);
void set_system_reduced_motion(bool reduced);
bool system_reduced_motion();
// Reads the system's language (system_locales, pick_menu_language) and reduced motion at startup, from
// config_home (XDG_CONFIG_HOME first), otherwise <home>/.config.
void read_system_preferences(const std::filesystem::path& home);

// The system language chosen at startup ("eng" as long as none has been) and the default language preferences
// that follow from it (the original in that language).
void set_system_language(std::string code);
std::string_view system_language();
std::vector<media::LanguagePreset> default_language_presets();
// The interface language the "system" setting (the default) follows: "fr" on a system in French, "en"
// otherwise, English for any language the interface does not have.
std::string default_interface_language();
// The interface language setting (interface.language in play.toml) that follows the system's.
inline constexpr std::string_view kSystemInterfaceLanguage = "system";
// The language shown for a "system", "en" or "fr" setting: "system" takes the system's.
i18n::Language interface_language(std::string_view setting);
// "system", "en" or "fr": what play.toml can say about the interface language.
bool known_interface_language(std::string_view setting);

}  // namespace kirari::app::play
