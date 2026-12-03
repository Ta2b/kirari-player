// La mémoire de lecture (resume.tsv) ; le contrat est dans resume.h. Ce fichier ajoute la comparaison des
// chemins selon le système et le verrou entre lecteurs (A13-10).
#include "app/play/session/resume.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <format>
#include <fstream>
#include <istream>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "prepare/key_lock.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace kirari::app::play {
namespace {

struct Entry {
  std::int64_t position_us = 0;
  std::uintmax_t size = 0;
  std::int64_t duration_us = 0;  // 0 : inconnue (ligne d'avant la liste « Reprendre »)
  std::string path;
};

// Le fichier tel qu'il est retenu : chemin absolu sans . ni .., et sa taille.
std::optional<Entry> identify(const std::filesystem::path& file) {
  std::error_code error;
  const std::filesystem::path absolute = std::filesystem::weakly_canonical(file, error);
  if (error) return std::nullopt;
  const std::uintmax_t size = std::filesystem::file_size(absolute, error);
  if (error) return std::nullopt;
  std::string path =
      core::to_utf8(absolute);  // jamais path::string() : un nom japonais sous Windows (A13-11)
  if (path.find_first_of("\t\n\r") != std::string::npos) return std::nullopt;
  return Entry{.size = size, .path = std::move(path)};
}

// Deux chemins retenus désignent-ils le même fichier ? Sous Windows et macOS, sans égard à la casse. Sous
// Windows, la casse de tout Unicode, comme NTFS (« Épisode » et « épisode », A13-12).
bool same_path(std::string_view a, std::string_view b) {
#if defined(_WIN32)
  if (core::iequal(a, b)) return true;
  const std::wstring wa = core::path_from_utf8(a).wstring();
  const std::wstring wb = core::path_from_utf8(b).wstring();
  return CompareStringOrdinal(wa.data(), static_cast<int>(wa.size()), wb.data(), static_cast<int>(wb.size()),
                              TRUE) == CSTR_EQUAL;
#elif defined(__APPLE__)
  return core::iequal(a, b);
#else
  return a == b;
#endif
}

// Le nom du fichier dans un chemin retenu (après le dernier séparateur).
std::string_view file_name(std::string_view path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

template <class T>
bool parse(std::string_view text, T& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// Une ligne : position, taille, durée et chemin, séparés par des tabulations. Le chemin n'en contient
// jamais (identify) : trois tabulations disent une ligne avec sa durée, deux une ligne d'avant elle.
std::optional<Entry> parse_line(std::string_view line) {
  std::vector<std::string_view> fields;
  for (std::size_t at = 0;;) {
    const std::size_t tab = line.find('\t', at);
    fields.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
    if (tab == std::string_view::npos) break;
    at = tab + 1;
  }
  if (fields.size() < 3 || fields.size() > 4 || fields.back().empty()) return std::nullopt;
  Entry e;
  if (!parse(fields[0], e.position_us) || !parse(fields[1], e.size)) return std::nullopt;
  if (fields.size() == 4 && (!parse(fields[2], e.duration_us) || e.duration_us < 0)) return std::nullopt;
  e.path = std::string(fields.back());
  return e;
}

// Les lignes lisibles, de la plus ancienne à la plus récente ; les autres sont ignorées.
std::vector<Entry> parse_entries(std::istream& in) {
  std::vector<Entry> entries;
  std::string line;
  while (std::getline(in, line)) {
    if (auto e = parse_line(line)) entries.push_back(std::move(*e));
  }
  return entries;
}

std::vector<Entry> load(const std::filesystem::path& store) {
  std::ifstream in(store);
  return parse_entries(in);
}

// Avant une réécriture : un fichier qui existe mais ne s'ouvre pas (tenu un instant par un autre
// programme sous Windows) ne doit pas passer pour vide, sinon la réécriture perd toutes les autres
// vidéos. Quelques essais, puis refus.
std::expected<std::vector<Entry>, Refusal> load_for_update(const std::filesystem::path& store) {
  for (int attempt = 0;; ++attempt) {
    std::ifstream in(store);
    if (in.is_open()) return parse_entries(in);
    std::error_code error;
    if (!std::filesystem::exists(store, error) && !error) return std::vector<Entry>{};
    if (attempt == 9) {
      return std::unexpected(Refusal{RefusalCode::FileUnwritable,
                                     std::format("{} : relecture impossible", core::to_utf8(store))});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

// Les lecteurs d'un même processus passent l'un après l'autre sans délai : le verrou de fichier, pris
// par essais toutes les 20 ms, laisserait un lecteur qui réécrit sans cesse affamer l'autre jusqu'au
// délai maximal (A13-10, vu sous Windows où chaque écriture attend le disque).
std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

std::expected<void, Refusal> save(const std::filesystem::path& store, const std::vector<Entry>& entries) {
  // Écrit à côté, sur le disque, puis renommé : une coupure ne laisse jamais un fichier à moitié
  // écrit ni vide.
  std::string text;
  for (const Entry& e : entries)
    text += std::format("{}\t{}\t{}\t{}\n", e.position_us, e.size, e.duration_us, e.path);
  return core::write_text_atomically(store, text);
}

// Relit, change puis réécrit la mémoire sous verrou. A13-10 : deux lecteurs ouverts relisent puis réécrivent
// le même fichier ; sous verrou, chacun relit ce que l'autre vient d'écrire et le garde. Un verrou qui ne
// s'ouvre pas (dossier en lecture seule) n'empêche pas d'écrire : l'écriture reste atomique. Un verrou tenu
// par un autre lecteur au-delà du délai fait refuser : écrire sans lui perdrait la position que l'autre
// écrit. change rend vrai s'il a changé quelque chose à écrire.
template <class Change>
std::expected<void, Refusal> update(const std::filesystem::path& store, Change change) {
  const std::scoped_lock in_process(writers());
  std::filesystem::path lock_file = store;
  lock_file += ".lock";
  const auto lock =
      prepare::KeyLock::acquire(lock_file, {}, prepare::LockWait::Block, std::chrono::seconds(2));
  if (!lock && lock.error().code == RefusalCode::CacheBusy) return std::unexpected(lock.error());
  auto loaded = load_for_update(store);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  if (!change(entries)) return {};
  return save(store, entries);
}

}  // namespace

bool same_video_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code error;
  const std::filesystem::path first = std::filesystem::weakly_canonical(a, error);
  if (error) return false;
  const std::filesystem::path second = std::filesystem::weakly_canonical(b, error);
  if (error) return false;
  return same_path(core::to_utf8(first), core::to_utf8(second));
}

std::optional<std::int64_t> resume_position(const std::filesystem::path& store,
                                            const std::filesystem::path& file) {
  const std::optional<Entry> wanted = identify(file);
  if (!wanted) return std::nullopt;
  const std::vector<Entry> entries = load(store);
  auto found = std::ranges::find_if(entries, [&](const Entry& e) { return same_path(e.path, wanted->path); });
  // Déplacée ou renommée de dossier : le même nom et la même taille (la plus récente).
  if (found == entries.end()) {
    const auto moved = std::ranges::find_if(entries.rbegin(), entries.rend(), [&](const Entry& e) {
      return e.size == wanted->size && same_path(file_name(e.path), file_name(wanted->path));
    });
    if (moved != entries.rend()) found = std::prev(moved.base());
  }
  if (found == entries.end() || found->size != wanted->size || found->position_us < kResumeMinUs)
    return std::nullopt;
  return found->position_us;
}

std::expected<void, Refusal> remember_position(const std::filesystem::path& store,
                                               const std::filesystem::path& file, std::int64_t position_us,
                                               std::int64_t duration_us) {
  std::optional<Entry> entry = identify(file);
  if (!entry) return {};  // fichier disparu, ou chemin qu'une ligne ne sait pas porter
  return update(store, [&](std::vector<Entry>& entries) {
    const std::size_t before = entries.size();
    std::erase_if(entries, [&](const Entry& e) {
      return same_path(e.path, entry->path) ||
             (e.size == entry->size && same_path(file_name(e.path), file_name(entry->path)));  // déplacée
    });
    const std::int64_t tail = std::clamp(duration_us / 10, kResumeTailMinUs, kResumeTailUs);
    const bool near_end = duration_us > 0 && position_us >= duration_us - tail;
    if (near_end || position_us < kResumeMinUs) return entries.size() != before;  // rien à oublier : rien
    entry->position_us = position_us;
    entry->duration_us = std::max<std::int64_t>(duration_us, 0);
    entries.push_back(std::move(*entry));
    if (entries.size() > kResumeEntries)
      entries.erase(entries.begin(), entries.end() - static_cast<std::ptrdiff_t>(kResumeEntries));
    return true;
  });
}

std::vector<RecentVideo> recent_videos(const std::filesystem::path& store, std::size_t count) {
  const std::vector<Entry> entries = load(store);
  std::vector<RecentVideo> recent;
  for (auto e = entries.rbegin(); e != entries.rend() && recent.size() < count; ++e) {
    if (e->position_us < kResumeMinUs) continue;
    recent.push_back({.file = core::path_from_utf8(e->path),
                      .position_us = e->position_us,
                      .duration_us = e->duration_us});
  }
  return recent;
}

std::expected<void, Refusal> forget_video(const std::filesystem::path& store,
                                          const std::filesystem::path& file) {
  const std::string wanted = core::to_utf8(file);
  return update(store, [&](std::vector<Entry>& entries) {
    return std::erase_if(entries, [&](const Entry& e) { return same_path(e.path, wanted); }) > 0;
  });
}

std::expected<void, Refusal> forget_all_videos(const std::filesystem::path& store) {
  return update(store, [](std::vector<Entry>& entries) {
    const bool had = !entries.empty();
    entries.clear();
    return had;
  });
}

}  // namespace kirari::app::play
