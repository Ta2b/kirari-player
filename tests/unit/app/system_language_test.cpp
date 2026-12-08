// La langue du système : KDE Plasma (plasma-localerc, kdeglobals), le choix d'une langue des menus et les
// préférences de langue par défaut.
#include "app/play/i18n/system_language.h"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"

TEST_CASE("langue du système : KDE Plasma la range dans plasma-localerc, sinon dans kdeglobals",
          "[app][language]") {
  using kirari::app::play::kde_locales;
  const std::string plasma = "[Formats]\nLANG=en_US.UTF-8\n\n[Translations]\nLANGUAGE=fr:en_US\n";
  CHECK(kde_locales(plasma, "") == std::vector<std::string>{"fr", "en_US"});
  CHECK(kde_locales("[Translations]\nLANGUAGE[$e]= de : en \n", "") == std::vector<std::string>{"de", "en"});
  // Seule la région posée ([Formats]) : ce n'est pas la langue de l'interface.
  CHECK(kde_locales("[Formats]\nLANG=fr_FR.UTF-8\n", "").empty());
  CHECK(kde_locales("", "[General]\nLanguage=it\n[Locale]\nLanguage=es\n") == std::vector<std::string>{"es"});
  CHECK(kde_locales("", "").empty());
}

TEST_CASE("mouvement réduit du bureau : KDE et GTK", "[app][language]") {
  using kirari::app::play::reduced_motion_in;
  CHECK(reduced_motion_in("[KDE]\nAnimationDurationFactor=0\n", ""));
  CHECK_FALSE(reduced_motion_in("[KDE]\nAnimationDurationFactor=0.5\n", ""));
  CHECK(reduced_motion_in("", "[Settings]\ngtk-enable-animations=false\n"));
  CHECK_FALSE(reduced_motion_in("", "[Settings]\ngtk-enable-animations=true\n"));
  CHECK_FALSE(reduced_motion_in("", ""));
}

TEST_CASE("langue du système : l'ordre de gettext, LANGUAGE avant LANG", "[app][language]") {
  using kirari::app::play::gettext_locales;
  // Plasma réglé en formats en_US et langue fr : LANGUAGE l'emporte.
  CHECK(gettext_locales("fr:en_US", "", "", "en_US.UTF-8") ==
        std::vector<std::string>{"fr", "en_US", "en_US.UTF-8"});
  // LC_ALL passe devant LC_MESSAGES et LANG.
  CHECK(gettext_locales("", "de_DE.UTF-8", "it_IT", "en_US") == std::vector<std::string>{"de_DE.UTF-8"});
  CHECK(gettext_locales("", "", "it_IT", "en_US") == std::vector<std::string>{"it_IT"});
  // Sous la locale C, gettext ignore LANGUAGE.
  CHECK(gettext_locales("fr", "", "", "C") == std::vector<std::string>{"C"});
  CHECK(gettext_locales("fr", "", "", "").empty());
}

TEST_CASE("langue du système : la première que les menus proposent, l'anglais sinon", "[app][language]") {
  using kirari::app::play::pick_menu_language;
  CHECK(pick_menu_language(std::vector<std::string>{"fr_FR.UTF-8"}) == "fre");
  CHECK(pick_menu_language(std::vector<std::string>{"C", "de-DE"}) == "ger");
  CHECK(pick_menu_language(std::vector<std::string>{"pt_BR"}) == "por");
  CHECK(pick_menu_language(std::vector<std::string>{"zh_TW"}) == "chi");
  CHECK(pick_menu_language(std::vector<std::string>{"ja"}) == "jpn");
  CHECK(pick_menu_language(std::vector<std::string>{"tlh", "it"}) == "ita");  // inconnue : la suivante
  CHECK(pick_menu_language(std::vector<std::string>{"uk_UA"}) == "eng");      // hors des menus : l'anglais
  CHECK(pick_menu_language(std::vector<std::string>{}) == "eng");
}

TEST_CASE("langues par défaut : la version originale sous-titrée dans la langue du système",
          "[app][language]") {
  using namespace kirari::app::play;
  using Presets = std::vector<kirari::media::LanguagePreset>;
  set_system_language("fre");
  const Presets original{{"original", "fre"}, {"jpn", "fre"}, {"chi", "fre"}, {"jpn", "eng"}, {"fre", ""}};
  CHECK(default_language_presets() == original);
  CHECK(PlaySettings{}.language_presets == original);
  CHECK(PlaySettings{}.own_language == "fre");
  // Doublée : sa langue sans sous-titres d'abord, puis la version originale.
  CHECK(language_presets_for("fre", LanguageVersion::Dubbed) ==
        Presets{{"fre", ""}, {"original", "fre"}, {"jpn", "fre"}, {"chi", "fre"}, {"jpn", "eng"}});
  set_system_language("jpn");  // japonais : l'audio japonais ne prend pas de sous-titres
  CHECK(default_language_presets() == Presets{{"original", "jpn"}, {"jpn", ""}, {"chi", "jpn"}});
  set_system_language("eng");
  CHECK(default_language_presets() ==
        Presets{{"original", "eng"}, {"jpn", "eng"}, {"chi", "eng"}, {"eng", ""}});
  // Les défauts d'avant le choix simple se reconnaissent ; d'autres préférences, non.
  CHECK(legacy_default_language(Presets{{"jpn", "fre"}, {"fre", ""}}) == "fre");
  CHECK(legacy_default_language(Presets{{"jpn", ""}, {"", ""}}) == "jpn");
  CHECK_FALSE(legacy_default_language(Presets{{"jpn", "eng"}, {"fre", ""}}));
  CHECK(version_from_name("dubbed") == LanguageVersion::Dubbed);
  CHECK_FALSE(version_from_name("vf"));
}

TEST_CASE("langue de l'interface : « system » suit celle du système, l'anglais sans elle (A19-03)",
          "[app][language]") {
  using namespace kirari::app::play;
  // Le défaut reste « system » dans play.toml : il suit le système à chaque lancement, au lieu d'y figer la
  // langue trouvée au premier.
  CHECK(PlaySettings{}.language == "system");
  CHECK(parse_settings("")->language == "system");
  set_system_language("fre");
  CHECK(interface_language(PlaySettings{}.language) == i18n::Language::French);
  CHECK(interface_language("en") == i18n::Language::English);  // un choix gardé l'emporte
  CHECK(parse_settings("[general]\ninterface_language = \"en\"\n")->language == "en");
  CHECK(parse_settings("[general]\ninterface_language = \"system\"\n")->language == "system");
  CHECK(parse_settings(format_settings(PlaySettings{}))->language == "system");
  set_system_language("jpn");  // une langue que l'interface n'a pas : l'anglais
  CHECK(interface_language("system") == i18n::Language::English);
  CHECK(interface_language("fr") == i18n::Language::French);
  set_system_language("eng");
  CHECK(interface_language("system") == i18n::Language::English);
}
