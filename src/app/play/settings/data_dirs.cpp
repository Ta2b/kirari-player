// Les dossiers des données : dossier local, déplacements depuis une version d'avant et purges au
// lancement ; le contrat est dans data_dirs.h.
#include "app/play/settings/data_dirs.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>

#include "app/play/bench/machine_calibration.h"
#include "core/utf8_path.h"

#ifdef _WIN32
#include <shlobj.h>
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Dossier local des données lourdes ---

namespace {

// Ce qui part en local : les moteurs construits (engines), les paquets de moteurs (backends), les modèles
// téléchargés (models) et dérivés (modeles), les téléchargements en cours, les LUT, le cache des plans et
// celui des shaders. Le reste (play.toml, settings.toml, calibration.toml, journal) reste itinérant.
constexpr std::array<std::string_view, 8> kHeavy{"engines",   "backends", "models", "modeles",
                                                 "downloads", "luts",     "plans",  "shaders.cache"};

// Les premiers octets d'un fichier (au plus `count`), vide s'il ne se lit pas.
std::string head_of(const std::filesystem::path& file, std::size_t count) {
  std::ifstream in(file, std::ios::binary);
  std::string text(count, '\0');
  in.read(text.data(), static_cast<std::streamsize>(count));
  text.resize(static_cast<std::size_t>(std::max<std::streamsize>(in.gcount(), 0)));
  return text;
}

// « 1.2.0 », « v0.9.1-rc2 » : un dossier de version des mises à jour.
bool version_name(std::string_view name) {
  if (name.starts_with('v')) name.remove_prefix(1);
  return !name.empty() && std::isdigit(static_cast<unsigned char>(name.front())) != 0 &&
         std::ranges::all_of(name, [](char c) {
           return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' || c == '-';
         });
}

// Le dossier updates/ des versions qui s'appliquaient elles-mêmes : rien que des versions, extract et
// previous. Un parcours qui échoue ne reconnaît rien : rien ne part. signed_by_updater : dans un dossier
// partagé avec d'autres programmes (~/.local/share, %APPDATA%), des noms de version seuls (« 2.1 ») ne
// prouvent rien ; il faut « extract » ou « previous », que seul l'ancien lecteur y rangeait.
bool update_leftovers(const std::filesystem::path& updates, bool signed_by_updater = false) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (!fs::is_directory(updates, error)) return false;
  fs::directory_iterator it(updates, error);
  bool signed_here = false;
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (!it->is_directory(error) || !(name == "extract" || name == "previous" || version_name(name)))
      return false;
    signed_here = signed_here || name == "extract" || name == "previous";
  }
  return !error && (signed_here || !signed_by_updater);
}

}  // namespace

std::filesystem::path local_data(const std::filesystem::path& roaming) {
#ifdef _WIN32
  PWSTR found = nullptr;
  if (SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &found) == S_OK && found) {
    std::filesystem::path local(found);
    CoTaskMemFree(found);
    // Le nom du dossier de SDL (« kirari\ », barre finale comprise).
    std::filesystem::path pref = roaming;
    if (!pref.has_filename()) pref = pref.parent_path();
    local /= pref.filename();
    std::error_code made;
    std::filesystem::create_directories(local, made);
    if (!made) return local;
  } else if (found) {
    CoTaskMemFree(found);
  }
#endif
  return roaming;
}

// --- Dossier des réglages ---

std::filesystem::path prefs_dir() {
  char* pref = SDL_GetPrefPath("", std::string(kDataName).c_str());
  const std::filesystem::path data = pref != nullptr ? core::path_from_utf8(pref) : std::filesystem::path();
  SDL_free(pref);
  return data;
}

// --- Déplacements vers le dossier local et le cache ---

namespace {

// Les entrées que l'on refait sans rien perdre : elles vont dans le dossier des caches.
constexpr std::array<std::string_view, 4> kCaches{"engines", "modeles", "plans", "shaders.cache"};

// Le renommage a échoué parce que la cible est sur un autre volume (EXDEV ; ERROR_NOT_SAME_DEVICE, 17, sous
// Windows, au cas où la bibliothèque ne le traduise pas).
bool cross_volume(const std::error_code& error) {
  if (error == std::errc::cross_device_link) return true;
#ifdef _WIN32
  return error.category() == std::system_category() && error.value() == 17;
#else
  return false;
#endif
}

int move_entries(const std::filesystem::path& from, const std::filesystem::path& to,
                 std::span<const std::string_view> names,
                 const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (from.empty() || to.empty()) return 0;
  std::error_code same;
  if (fs::equivalent(from, to, same)) return 0;
  const auto say = [&](const std::string& line) {
    if (said) said(line);
  };
  int moved = 0;
  for (const std::string_view name : names) {
    const fs::path source = from / name;
    const fs::path target = to / name;
    fs::path staging = target;
    staging += ".migration";
    std::error_code error;
    // Une copie coupée (processus tué, coupure de courant) ne laisse que « .migration » : retirée, la copie
    // recommence (A19-01).
    if (fs::exists(staging, error)) fs::remove_all(staging, error);
    // La cible n'existe qu'entière (renommée une fois copiée) : elle n'est jamais écrasée.
    if (!fs::exists(source, error) || fs::exists(target, error)) continue;
    fs::create_directories(to, error);
    fs::rename(source, target, error);
    if (error) {
      // Seul un autre volume justifie la copie, qui peut peser plusieurs Go de moteurs TensorRT : un
      // renommage refusé pour une autre raison (fichier ouvert sous Windows, droits) se dit et se retente au
      // lancement suivant, au lieu de figer le démarrage sur une copie.
      if (!cross_volume(error)) {
        constexpr std::string_view kBlocked = "{} : non déplacé vers {} ({})";  // i18n-ok : journal
        say(std::format(kBlocked, core::to_utf8(source), core::to_utf8(to), error.message()));
        continue;
      }
      // Un autre volume : copie complète à côté, puis un renommage sur le volume de la cible ; la source ne
      // part qu'après. Une copie refusée est retirée, l'ancien dossier sert encore. C36-06 : annoncée avant
      // (plusieurs Go se copient avant la fenêtre), sa durée dite après.
      constexpr std::string_view kCopying = "{} : renommage refusé ({}), copie vers {}";  // i18n-ok : journal
      say(std::format(kCopying, core::to_utf8(source), error.message(), core::to_utf8(to)));
      const auto copy_from = std::chrono::steady_clock::now();
      error.clear();
      fs::copy(source, staging, fs::copy_options::recursive, error);
      constexpr std::string_view kCopied = "{} : copie en {} s";  // i18n-ok : journal
      say(std::format(
          kCopied, core::to_utf8(source),
          std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - copy_from)
              .count()));
      if (!error) fs::rename(staging, target, error);
      if (error) {
        std::error_code ignored;
        fs::remove_all(staging, ignored);
        constexpr std::string_view kRefused = "{} : non déplacé vers {} ({})";  // i18n-ok : journal
        say(std::format(kRefused, core::to_utf8(source), core::to_utf8(to), error.message()));
        continue;
      }
      fs::remove_all(source, error);  // un reste ne sert plus : la copie complète est lue
    }
    ++moved;
    constexpr std::string_view kMoved = "{} déplacé vers {}";  // i18n-ok : journal
    say(std::format(kMoved, core::to_utf8(source), core::to_utf8(target)));
  }
  return moved;
}

// B36-08 : le journal, ses parts et les séances gardées (main.cpp), les minidumps et la séquence du banc se
// refont ou se jettent : ils ne voyagent pas avec le profil itinérant.
constexpr std::array<std::string_view, 14> kDiagnostics{
    "kirari.log",     "kirari.log.1",   "kirari.log.2",   "kirari.log.3", "kirari.1.log",
    "kirari.1.log.1", "kirari.1.log.2", "kirari.1.log.3", "kirari.2.log", "kirari.2.log.1",
    "kirari.2.log.2", "kirari.2.log.3", "crashes",        kBenchClipName};

}  // namespace

int move_diagnostics(const std::filesystem::path& from, const std::filesystem::path& to,
                     const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kDiagnostics, said);
}

int move_heavy_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kHeavy, said);
}

int move_cache_data(const std::filesystem::path& from, const std::filesystem::path& to,
                    const std::function<void(const std::string&)>& said) {
  return move_entries(from, to, kCaches, said);
}

std::filesystem::path cache_data([[maybe_unused]] const std::filesystem::path& home,
                                 const std::filesystem::path& heavy,
                                 [[maybe_unused]] const std::filesystem::path& xdg_cache) {
#if defined(__linux__)
  if (home.empty()) return heavy;
  if (xdg_cache.is_absolute()) return xdg_cache / kDataName;
  return home / ".cache" / kDataName;
#else
  return heavy;
#endif
}

// --- Purges au lancement ---

int purge_misplaced(const std::filesystem::path& shared,
                    const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (shared.empty()) return 0;
  int removed = 0;
  std::error_code error;
  const auto drop = [&](const fs::path& path) {
    std::error_code gone;
    if (fs::remove_all(path, gone) > 0 && !gone) {
      ++removed;
      if (said)
        said(std::format("{} retiré (d'une version d'avant)", core::to_utf8(path)));  // i18n-ok : journal
    }
  };
  const fs::path state = shared / "update.toml";
  if (fs::is_regular_file(state, error) && fs::file_size(state, error) < 65536 &&
      head_of(state, 65536).contains("last_check_unix"))
    drop(state);
  const fs::path marker = shared / "engines-relaunched";
  if (fs::is_regular_file(marker, error) && fs::file_size(marker, error) <= 64) drop(marker);
  const fs::path cache = shared / "shaders.cache";
  if (fs::is_regular_file(cache, error) && head_of(cache, 8) == "pl_cache") drop(cache);
  const fs::path plans = shared / "plans";
  if (fs::is_directory(plans, error)) {
    // Parcours sans exception (A19-09) : un incrément refusé arrête la boucle.
    fs::directory_iterator it(plans, error);
    for (; !error && it != fs::directory_iterator(); it.increment(error)) {
      std::error_code kind;
      if (it->is_regular_file(kind) && it->path().extension() == ".shots") drop(it->path());
    }
    error.clear();
    if (fs::is_empty(plans, error) && !error) drop(plans);
  }
  if (const fs::path updates = shared / "updates"; update_leftovers(updates, true)) drop(updates);
  return removed;
}

int purge_update_leftovers(const std::filesystem::path& data,
                           const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  const fs::path updates = data / "updates";
  if (!update_leftovers(updates)) return 0;
  std::error_code error;
  const auto count = fs::remove_all(updates, error);
  if (error) {
    if (said) said(std::format("{} : {}", core::to_utf8(updates), error.message()));  // i18n-ok : journal
    return 0;
  }
  if (said && count > 0)
    said(std::format("{} retiré, ancienne mise à jour", core::to_utf8(updates)));  // i18n-ok : journal
  return count > 0 ? 1 : 0;
}

int purge_bench_leftovers(const std::filesystem::path& data,
                          const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  constexpr std::string_view kTrials = "calibration-essais-";
  constexpr std::string_view kClipPrefix = "bench-clip-v";
  int removed = 0;
  std::error_code error;
  const auto now = fs::file_time_type::clock::now();
  fs::directory_iterator it(data, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    std::error_code kind;
    bool stale = false;
    if (name.starts_with(kTrials) && it->is_directory(kind)) {
      const fs::file_time_type written = it->last_write_time(kind);
      stale = !kind && now - written > std::chrono::hours(24);
    } else if (name.starts_with(kClipPrefix) && name.ends_with(".mkv") && it->is_regular_file(kind)) {
      stale = name != kBenchClipName;
    }
    if (!stale) continue;
    std::error_code gone;
    if (fs::remove_all(it->path(), gone) > 0 && !gone) {
      ++removed;
      if (said)
        said(std::format("{} retiré (reste du banc)", core::to_utf8(it->path())));  // i18n-ok : journal
    }
  }
  return removed;
}

int purge_tensorrt_packages(const std::filesystem::path& data,
                            const std::function<void(const std::string&)>& said) {
  namespace fs = std::filesystem;
  if (data.empty()) return 0;
  const fs::path backends = data / "backends";
  const fs::path packages = backends / "tensorrt";
  std::error_code error;
  if (!fs::is_directory(packages, error)) return 0;
  const auto count = fs::remove_all(packages, error);
  if (error) {
    if (said) said(std::format("{} : {}", core::to_utf8(packages), error.message()));  // i18n-ok : journal
    return 0;
  }
  if (fs::is_empty(backends, error) && !error) fs::remove(backends, error);
  if (said && count > 0)
    said(std::format("{} retiré, paquet TensorRT d'une version d'avant",  // i18n-ok : journal
                     core::to_utf8(packages)));
  return count > 0 ? 1 : 0;
}

void tidy_at_launch(const std::filesystem::path& data, const std::filesystem::path& engines,
                    const std::function<void(const std::string&)>& said) {
  purge_update_leftovers(data, said);
  purge_bench_leftovers(data, said);
  if (engines.empty()) return;
  // Le cache des moteurs TensorRT des versions d'avant (« aji-v3-*.engine », leurs voisins, les caches de
  // temps et les dossiers de travail) : plus rien ne le lit (ADR 0018). Le reste de engines (Vulkan) reste.
  namespace fs = std::filesystem;
  int removed = 0;
  std::error_code error;
  fs::directory_iterator it(engines, error);
  for (; !error && it != fs::directory_iterator(); it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (!name.starts_with("aji-v3-") && !name.starts_with("aji-timing-") && !name.starts_with(".aji-build-"))
      continue;
    std::error_code gone;
    if (fs::remove_all(it->path(), gone) > 0 && !gone) ++removed;
  }
  if (said && removed > 0)
    said(std::format("cache des moteurs TensorRT : {} entrée(s) retirée(s)", removed));  // i18n-ok : journal
}

}  // namespace kirari::app::play
