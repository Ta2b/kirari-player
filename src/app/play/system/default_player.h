// Le lecteur par défaut : Kirari s'inscrit auprès du système pour paraître dans « Ouvrir avec » et
// pouvoir devenir le lecteur des vidéos (« kirari --register », Paramètres > Général > Application).
//
//   Linux   : un fichier .desktop dans $XDG_DATA_HOME/applications, ~/.local/share/applications
//             sans la variable (spécification XDG Desktop Entry) ; « Définir par défaut » le
//             donne à xdg-mime pour chaque type vidéo.
//   Windows : les clés du registre de l'utilisateur (HKCU) d'un ProgID, des extensions vidéo et de
//             Capabilities, que Paramètres > Applications par défaut propose. Windows ne laisse
//             aucun programme se choisir lui-même : « Définir par défaut » ouvre cette page.
//   macOS   : rien à écrire, l'Info.plist de Kirari.app déclare les vidéos qu'il ouvre
//             (tools/release/package-macos.sh) ; le Finder fait le reste.
//
// Rien n'est lu de l'environnement : les dossiers de l'utilisateur viennent de SDL, comme ailleurs.
#pragma once

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// Où vit le lecteur.
struct PlayerPlace {
  std::filesystem::path executable;  // kirari ou kirari.exe, chemin absolu
  std::filesystem::path home;        // dossier de l'utilisateur (SDL_GetUserFolder)
  // Données de l'utilisateur, celles de SDL_GetPrefPath (user_data) : sous Linux $XDG_DATA_HOME,
  // ~/.local/share sans la variable. Vide : <home>/.local/share. Sert à l'inscription seulement.
  std::filesystem::path data;
  // Le dossier du lecteur lui-même (SDL_GetPrefPath) : update.toml et updates/ y vivent.
  std::filesystem::path app_data;
};

inline constexpr std::string_view kAppName = "Kirari Player";
// L'identifiant de l'application (app_id Wayland, WM_CLASS X11, nom de l'icône) et celui de sa fiche .desktop
// : le bureau rattache la fenêtre à la fiche par le premier (B19-01).
inline constexpr std::string_view kAppId = "io.github.ta2b.kirari";
inline constexpr std::string_view kDesktopId = "io.github.ta2b.kirari.desktop";
// La fiche cachée d'un lecteur jamais inscrit (B19-11) : GNOME (Mutter) ne lit pas l'icône que la fenêtre
// donne (xdg-toplevel-icon) ; sans fiche dont StartupWMClass ou le nom vaut l'app_id, son dock montre
// l'icône générique et l'app_id brut. Celle-ci le lui dit, sans « Ouvrir avec » ni entrée de menu.
inline constexpr std::string_view kWindowDesktopId = "io.github.ta2b.kirari.window.desktop";
inline constexpr std::string_view kProgId = "Kirari.Video";
inline constexpr std::string_view kRegisteredName = "Kirari";  // HKCU\Software\RegisteredApplications

// Les types vidéo proposés au système : types MIME (Linux) et extensions (Windows).
std::span<const std::string_view> video_mime_types();
std::span<const std::string_view> video_extensions();
// Les mêmes extensions pour la boîte « Ouvrir une vidéo » de SDL (« mkv;webm;… »), valable jusqu'à la sortie.
const char* video_dialog_pattern();

// Le .desktop du lecteur. Refus FieldOutOfRange pour un chemin qu'une ligne ne peut porter (saut
// de ligne, caractère de contrôle, UTF-8 mal formé).
// icon_installed : l'icône du lecteur est sous <données>/icons (sinon l'icône générique d'un lecteur vidéo).
std::expected<std::string, Refusal> desktop_entry(const std::filesystem::path& executable,
                                                  bool icon_installed = false);
// <data>/applications/io.github.ta2b.kirari.desktop ; sans data, sous <home>/.local/share.
std::filesystem::path desktop_file(const PlayerPlace& place);
// La fiche cachée (kWindowDesktopId) : nom, icône et app_id de la fenêtre, NoDisplay, aucun type MIME.
// Mêmes refus que desktop_entry.
std::expected<std::string, Refusal> window_entry(const std::filesystem::path& executable,
                                                 bool icon_installed = false);
// <data>/applications/io.github.ta2b.kirari.window.desktop, à côté de desktop_file.
std::filesystem::path window_desktop_file(const PlayerPlace& place);
// Au lancement, avant la fenêtre (B19-11) : un lecteur jamais inscrit pose sa fiche cachée et son icône,
// pour que le bureau (GNOME) rattache la fenêtre à son nom et à son logo ; un lecteur inscrit retire la
// sienne, la fiche d'inscription suffit. Rend vrai s'il a écrit. Linux seulement ; ailleurs, rien. Comme
// refresh_registration, une fiche qui nomme un autre exécutable présent n'est pas reprise (B19-07).
bool make_window_known(const PlayerPlace& place);
// Le texte de mimeapps.list sans la fiche id dans les listes de types (C36-09) ; une liste vidée retire sa
// ligne, le reste est rendu tel quel.
std::string without_desktop_id(std::string_view mimeapps, std::string_view id);

// Les données de l'utilisateur d'après le dossier de préférences de SDL (<données>/kirari/,
// SDL_GetPrefPath("", "kirari")) ; vide pour un dossier vide.
std::filesystem::path user_data(std::filesystem::path pref);

// Une valeur chaîne (REG_SZ) du registre de l'utilisateur, en UTF-8 : clé sous HKEY_CURRENT_USER,
// nom (vide : la valeur par défaut de la clé), donnée.
struct RegistryValue {
  std::string key;
  std::string name;
  std::string data;
  friend bool operator==(const RegistryValue&, const RegistryValue&) = default;
};
// Ce que l'inscription écrit pour l'exécutable, chemin Windows en UTF-8 (« C:\…\kirari.exe »).
std::vector<RegistryValue> registry_values(std::string_view executable);
// Ce que le retrait efface : les clés du lecteur entières, puis ses valeurs dans les clés partagées
// (extensions, RegisteredApplications), dont le reste ne lui appartient pas.
std::vector<std::string> registry_trees(std::string_view executable);
std::vector<RegistryValue> registry_shared_values();

// Au lancement : un lecteur déjà inscrit dont l'exécutable a bougé (dossier portable déplacé, AppImage
// renommé) se réinscrit à sa nouvelle place, sans rien demander (A19-06). Rend vrai s'il l'a fait ; rien
// n'est écrit pour un lecteur jamais inscrit.
bool refresh_registration(const PlayerPlace& place);
// Inscrit le lecteur ; rend ce qui a été fait et ce qui reste à faire soi-même.
std::expected<std::string, Refusal> register_player(const PlayerPlace& place);
// Retire l'inscription (rien à retirer n'est pas une erreur).
std::expected<std::string, Refusal> unregister_player(const PlayerPlace& place);
// Inscrit le lecteur et en fait celui des vidéos là où le système le permet (Linux : xdg-mime),
// sinon ouvre la page du système qui le fait (Windows) ou dit comment faire (macOS).
std::expected<std::string, Refusal> choose_as_default(const PlayerPlace& place);
// La seconde moitié de choose_as_default, pour qui vient d'inscrire le lecteur (A25-07) : l'assistant ne
// relance pas update-desktop-database (15 s au plus) juste après l'avoir lancé. registered : ce que
// register_player a rendu, repris là où le système ne laisse rien faire de plus.
std::expected<std::string, Refusal> default_once_registered(const std::string& registered);

// La sortie de « xdg-mime query default <type> » désigne-t-elle ce lecteur ?
bool default_handler_is_kirari(std::string_view query_output);
// Windows : le ProgId de UserChoice (FileExts\.mkv\UserChoice) désigne Kirari (A19-05).
bool user_choice_is_kirari(std::string_view prog_id);
// Windows : l'exécutable associé à l'extension par le système (AssocQueryString) est kirari.exe (B34-09). Un
// chemin de n'importe quelle forme, sans entrée de registre ; sa seule partie fichier compte.
bool executable_is_kirari(std::string_view executable);
// Ce lecteur est-il déjà celui des vidéos, pour MKV et MP4 ? Linux : xdg-mime ; Windows : UserChoice ;
// macOS : on ne sait pas (faux). Ne bloque jamais : la première fois, la question part sur un fil à elle et
// la réponse vaut faux jusqu'à ce qu'elle arrive (A19-04).
bool is_default_player(const PlayerPlace& place);

// Windows : kirari.exe n'a pas de console à lui (sous-système fenêtré) ; lancé d'un terminal, il écrit dans
// la console de ce terminal, en UTF-8. Rien ailleurs.
void leave_lone_console();
// La sortie ou les erreurs vont dans un tube ou un fichier : un script lit le lecteur (« kirari --version
// 2>&1 | head »), et une erreur d'options ne doit pas attendre le clic d'une boîte de dialogue.
bool output_captured();

}  // namespace kirari::app::play
