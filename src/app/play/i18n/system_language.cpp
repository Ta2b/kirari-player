// La langue et le mouvement réduit du système, et les préférences de pistes qui en découlent
// (system_language.h).
#include "app/play/i18n/system_language.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <utility>

#include <SDL3/SDL_locale.h>
#include <SDL3/SDL_stdinc.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "app/play/session/tracks.h"
#include "core/text.h"
#include "media/language.h"

namespace kirari::app::play {

// --- Langues du système ---

namespace {

std::string g_system_language = "eng";  // NOLINT : posée une fois au démarrage, avant les réglages
bool g_system_reduced_motion = false;   // NOLINT : posée une fois au démarrage, avant les réglages

std::string read_text(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return {};
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// La valeur de key dans la section [group] d'un fichier de configuration KDE (format INI) ; vide sans elle.
std::string ini_value(std::string_view text, std::string_view group, std::string_view key) {
  bool inside = false;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    const std::string_view line = core::trim(text.substr(0, end));
    text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
    if (line.starts_with('[')) {
      inside = line == "[" + std::string(group) + "]";
      continue;
    }
    const std::size_t eq = line.find('=');
    if (!inside || eq == std::string_view::npos) continue;
    // « LANGUAGE[$e]=… » : KDE marque ainsi une valeur à développer ; la clé reste LANGUAGE.
    std::string_view name = core::trim(line.substr(0, eq));
    name = name.substr(0, name.find('['));
    if (name == key) return std::string(core::trim(line.substr(eq + 1)));
  }
  return {};
}

// « fr:en_US » (LANGUAGE de gettext) : chaque langue, dans l'ordre.
std::vector<std::string> split_list(std::string_view list) {
  std::vector<std::string> out;
  while (!list.empty()) {
    const std::size_t colon = list.find(':');
    const std::string_view one = core::trim(list.substr(0, colon));
    if (!one.empty()) out.emplace_back(one);
    list = colon == std::string_view::npos ? std::string_view{} : list.substr(colon + 1);
  }
  return out;
}

// La langue primaire d'une balise, en minuscules : « fr_FR.UTF-8@euro », « fr-CA » et « FR » donnent « fr ».
std::string primary(std::string_view tag) {
  std::string out(tag.substr(0, tag.find_first_of("-_.@")));
  out = core::ascii_lower(out);
  return out;
}

}  // namespace

std::vector<std::string> kde_locales(std::string_view plasma_localerc, std::string_view kdeglobals) {
  std::vector<std::string> out = split_list(ini_value(plasma_localerc, "Translations", "LANGUAGE"));
  if (out.empty()) out = split_list(ini_value(kdeglobals, "Locale", "Language"));
  return out;
}

std::vector<std::string> gettext_locales(std::string_view language, std::string_view lc_all,
                                         std::string_view lc_messages, std::string_view lang) {
  const std::string_view messages = !lc_all.empty() ? lc_all : !lc_messages.empty() ? lc_messages : lang;
  const std::string code = primary(messages);
  std::vector<std::string> out;
  if (!code.empty() && code != "c" && code != "posix") out = split_list(language);
  if (!messages.empty()) out.emplace_back(messages);
  return out;
}

namespace {

std::string_view env_or_empty(const char* value) {
  return value != nullptr ? std::string_view(value) : std::string_view{};
}

}  // namespace

std::vector<std::string> system_locales(const std::filesystem::path& home) {
  std::vector<std::string> out;
#if !defined(_WIN32) && !defined(__APPLE__)
  out = gettext_locales(env_or_empty(std::getenv("LANGUAGE")),     // env: système
                        env_or_empty(std::getenv("LC_ALL")),       // env: système
                        env_or_empty(std::getenv("LC_MESSAGES")),  // env: système
                        env_or_empty(std::getenv("LANG")));        // env: système
#endif
  int count = 0;
  if (SDL_Locale** locales = SDL_GetPreferredLocales(&count); locales != nullptr) {
    for (int i = 0; i < count; ++i) {
      if (locales[i] == nullptr || locales[i]->language == nullptr) continue;
      std::string tag = locales[i]->language;
      if (locales[i]->country != nullptr) tag += std::string("_") + locales[i]->country;
      out.push_back(std::move(tag));
    }
    SDL_free(reinterpret_cast<void*>(locales));  // un seul bloc, pointeurs compris
  }
  // Les fichiers de KDE ne passent devant que si le système ne dit rien de plus précis que « C » ou
  // l'anglais : un ancien plasma-localerc resté après un passage à une autre session ne l'emporte pas sur
  // LANG (A19-12). Sous Plasma, LANG suit déjà la langue choisie dans ses réglages.
  const bool vague = std::ranges::all_of(out, [](const std::string& tag) {
    const std::string code = primary(tag);
    return code.empty() || code == "c" || code == "posix" || code == "en";
  });
  if (vague && !home.empty()) {
    const std::filesystem::path config = home / ".config";
    std::vector<std::string> kde =
        kde_locales(read_text(config / "plasma-localerc"), read_text(config / "kdeglobals"));
    out.insert(out.begin(), kde.begin(), kde.end());
  }
  return out;
}

std::string pick_menu_language(std::span<const std::string> locales) {
  for (const std::string& tag : locales) {
    const std::string code = primary(tag);
    if (code.empty() || code == "c" || code == "posix") continue;
    const std::string_view canonical = media::canonical_language(code);
    for (const Language& language : menu_languages())
      if (language.code == canonical) return std::string(language.code);
  }
  return "eng";
}

// --- Mouvement réduit du bureau ---

bool reduced_motion_in(std::string_view kdeglobals, std::string_view gtk_settings) {
  const std::string factor = ini_value(kdeglobals, "KDE", "AnimationDurationFactor");
  if (factor == "0" || factor == "0.0" || factor == "0,0") return true;
  const std::string gtk = core::ascii_lower(ini_value(gtk_settings, "Settings", "gtk-enable-animations"));
  return gtk == "false" || gtk == "0";
}

bool system_reduces_motion([[maybe_unused]] const std::filesystem::path& home) {
#ifdef _WIN32
  BOOL animations = TRUE;
  return SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &animations, 0) != FALSE && animations == FALSE;
#elif defined(__APPLE__)
  return false;
#else
  if (home.empty()) return false;
  const std::filesystem::path config = home / ".config";
  const std::string kde = read_text(config / "kdeglobals");
  return reduced_motion_in(kde, read_text(config / "gtk-4.0" / "settings.ini")) ||
         reduced_motion_in(kde, read_text(config / "gtk-3.0" / "settings.ini"));
#endif
}

void set_system_reduced_motion(bool reduced) {
  g_system_reduced_motion = reduced;
}

bool system_reduced_motion() {
  return g_system_reduced_motion;
}

void read_system_preferences(const std::filesystem::path& home) {
  set_system_language(pick_menu_language(system_locales(home)));
  set_system_reduced_motion(system_reduces_motion(home));
}

// --- Langue retenue et langue de l'interface ---

void set_system_language(std::string code) {
  g_system_language = std::move(code);
}

std::string_view system_language() {
  return g_system_language;
}

std::string default_interface_language() {
  return g_system_language == "fre" ? "fr" : "en";
}

i18n::Language interface_language(std::string_view setting) {
  return i18n::language_from_code(setting == kSystemInterfaceLanguage ? default_interface_language()
                                                                      : std::string(setting));
}

bool known_interface_language(std::string_view setting) {
  return setting == kSystemInterfaceLanguage || setting == "en" || setting == "fr";
}

// --- Versions et préférences de pistes ---

std::string_view version_name(LanguageVersion version) {
  switch (version) {
    case LanguageVersion::Original:
      return "original";
    case LanguageVersion::Dubbed:
      return "dubbed";
    case LanguageVersion::Custom:
      return "custom";
  }
  return "original";
}

std::optional<LanguageVersion> version_from_name(std::string_view name) {
  for (std::size_t i = 0; i < kLanguageVersionCount; ++i) {
    const auto version = static_cast<LanguageVersion>(i);
    if (version_name(version) == name) return version;
  }
  return std::nullopt;
}

std::vector<media::LanguagePreset> language_presets_for(std::string_view own_in, LanguageVersion version) {
  const std::string own = own_in.empty() ? std::string("eng") : std::string(own_in);
  std::vector<media::LanguagePreset> out;
  const auto add_with = [&](std::string_view audio, std::string_view subtitles) {
    // Sa propre langue en audio : pas de sous-titres par-dessus.
    media::LanguagePreset preset{std::string(audio), audio == own ? std::string{} : std::string(subtitles)};
    if (std::ranges::find(out, preset) == out.end()) out.push_back(std::move(preset));
  };
  const auto add = [&](std::string_view audio) { add_with(audio, own); };
  if (version == LanguageVersion::Dubbed) add(own);
  add(media::kOriginalAudio);
  add("jpn");
  add("chi");
  // Sans sous-titres dans sa langue, les anglais, bien plus répandus ; sans eux non plus, rien.
  if (own != "jpn") add_with("jpn", "eng");
  if (version != LanguageVersion::Dubbed) add(own);
  return out;
}

std::optional<std::string> legacy_default_language(const std::vector<media::LanguagePreset>& presets) {
  // Les listes attendues sont nommées : comparées en temporaires, GCC 16 en -O3 y voit un pointeur pendant
  // (-Wdangling-pointer, faux positif sur leur initializer_list).
  using Presets = std::vector<media::LanguagePreset>;
  const Presets japanese{{"jpn", ""}, {"", ""}};
  if (presets == japanese) return "jpn";  // le défaut d'un système en japonais
  if (presets.size() != 2) return std::nullopt;
  std::string own = presets[1].audio;
  const Presets expected{{"jpn", own}, {own, ""}};
  if (own.empty() || presets != expected) return std::nullopt;
  return own;
}

std::vector<media::LanguagePreset> default_language_presets() {
  return language_presets_for(g_system_language, LanguageVersion::Original);
}

}  // namespace kirari::app::play
