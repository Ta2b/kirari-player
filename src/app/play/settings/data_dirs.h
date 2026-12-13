// Les dossiers des données du lecteur : données lourdes, caches qui se refont seuls, et le rangement au
// lancement de ce qu'une version d'avant a laissé ailleurs.
#pragma once

#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace kirari::app::play {

// Le nom des dossiers du lecteur : un seul niveau, sous le dossier des données du système.
inline constexpr std::string_view kDataName = "kirari";

// Le dossier des réglages : <données>/kirari/ (SDL_GetPrefPath("", "kirari")), un seul niveau. Vide si SDL
// n'en donne pas.
std::filesystem::path prefs_dir();

// Le dossier des données lourdes (P3.15) : moteurs construits, paquets, modèles, téléchargements, caches.
// Sous Windows, %LOCALAPPDATA%\kirari (FOLDERID_LocalAppData), pour que plusieurs Go ne suivent pas un
// profil itinérant ; les réglages restent dans le dossier de SDL_GetPrefPath (Roaming). Ailleurs, le même
// dossier.
std::filesystem::path local_data(const std::filesystem::path& roaming);

// Déplace vers `to` les données lourdes laissées dans `from` par une version d'avant, une à une, quand `to`
// ne les a pas déjà ; `said` reçoit une ligne par entrée déplacée ou refusée. Rend le nombre d'entrées
// déplacées. D'un volume à l'autre, la copie se fait dans « <nom>.migration », renommé une fois entier ; un
// « .migration » laissé par une copie coupée est retiré et la copie recommence (A19-01).
int move_heavy_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said = {});

// B36-08 : le journal (kirari.log et ses parts, les trois séances gardées), crashes/ et bench-clip-v4.mkv
// d'une version d'avant, du dossier des réglages (from, itinérant sous Windows) vers le dossier local (to),
// comme move_heavy_data. Avant l'ouverture du journal : said ne doit pas l'écrire tout de suite.
int move_diagnostics(const std::filesystem::path& from, const std::filesystem::path& to,
                     const std::function<void(const std::string&)>& said = {});

// Le dossier des caches qui se refont seuls (moteurs construits, modèles dérivés, plans, cache des shaders).
// Sous Linux, <xdg_cache>/kirari, sinon <home>/.cache/kirari : les outils de sauvegarde l'excluent, pas
// ~/.local/share (A36-08). xdg_cache : $XDG_CACHE_HOME (C34-13), que main lit comme un fait du système (les
// moteurs construits suivent le disque que l'utilisateur a choisi pour ses caches) ; un chemin
// relatif est ignoré, comme la norme XDG le demande. Ailleurs, et sans dossier personnel : heavy.
std::filesystem::path cache_data(const std::filesystem::path& home, const std::filesystem::path& heavy,
                                 const std::filesystem::path& xdg_cache = {});
// Comme move_heavy_data, pour les seules entrées de cache : de heavy vers le dossier de cache_data.
int move_cache_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said = {});

// P3.70 : les fichiers qu'une version d'avant écrivait par erreur dans le dossier parent des données
// (%APPDATA% sous Windows, ~/.local/share ailleurs), un dossier partagé avec d'autres programmes. Seuls ceux
// que le lecteur reconnaît à leur contenu partent : update.toml (sa clé last_check_unix), updates/ (rien que
// des versions, extract et previous), plans/*.shots, shaders.cache (l'en-tête du cache de libplacebo) et
// engines-relaunched. Rend le nombre d'entrées retirées.
int purge_misplaced(const std::filesystem::path& shared,
                    const std::function<void(const std::string&)>& said = {});

// Le dossier <données>/updates des versions qui se mettaient à jour elles-mêmes (archives préparées, extract,
// copie previous de l'ancienne installation) : la mise à jour est une simple notification, il se retire au
// lancement. Rien ne part s'il contient autre chose que des versions, extract et previous. Rend 1 s'il est
// retiré.
int purge_update_leftovers(const std::filesystem::path& data,
                           const std::function<void(const std::string&)>& said = {});

// Les restes du banc dans le dossier des données (B36-09) : les dossiers « calibration-essais-* » d'une
// calibration tuée, de plus d'un jour (le nom est unique, rien ne les reprend), et les « bench-clip-v*.mkv »
// des versions d'avant (celui d'aujourd'hui, machine_calibration.h, reste). Rend le nombre d'entrées
// retirées.
int purge_bench_leftovers(const std::filesystem::path& data,
                          const std::function<void(const std::string&)>& said = {});

// Les paquets TensorRT téléchargés par les versions d'avant (<données>/backends/tensorrt, souvent plus d'un
// Go) : le module CUDA est livré avec le lecteur (ADR 0018). Le dossier backends part s'il reste vide. Rend 1
// si le paquet est retiré.
int purge_tensorrt_packages(const std::filesystem::path& data,
                            const std::function<void(const std::string&)>& said = {});

// Au lancement, hors essai : purge_update_leftovers, purge_bench_leftovers, puis le cache des moteurs
// TensorRT des versions d'avant, retiré de engines ; said reçoit ce qui part.
void tidy_at_launch(const std::filesystem::path& data, const std::filesystem::path& engines,
                    const std::function<void(const std::string&)>& said = {});

}  // namespace kirari::app::play
