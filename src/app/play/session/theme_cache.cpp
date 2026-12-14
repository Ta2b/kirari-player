// Mémoire des génériques trouvés (theme_cache.h) : un fichier texte réécrit d'un coup
// (write_text_atomically).
#include "app/play/session/theme_cache.h"

#include <array>
#include <charconv>
#include <expected>
#include <format>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

struct Entry {
  std::uintmax_t size = 0;
  EpisodeThemes themes;
  bool finished = true;  // faux : une recherche encore en cours, ses manques notés -2 (kPending)
  std::string path;
};

// Un générique pas encore cherché (recherche interrompue), à distinguer de -1, cherché sans rien trouver. Une
// version d'avant lit -2 comme -1.
constexpr std::int64_t kPending = -2;

std::optional<Entry> identify(const std::filesystem::path& file) {
  std::error_code error;
  const std::filesystem::path absolute = std::filesystem::weakly_canonical(file, error);
  if (error) return std::nullopt;
  const std::uintmax_t size = std::filesystem::file_size(absolute, error);
  if (error) return std::nullopt;
  std::string path = core::to_utf8(absolute);
  if (path.find_first_of("\t\n\r") != std::string::npos) return std::nullopt;
  return Entry{.size = size, .path = std::move(path)};
}

template <class T>
bool parse(std::string_view text, T& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

std::optional<ThemeRange> range_of(std::int64_t start, std::int64_t end) {
  if (start < 0 || end <= start) return std::nullopt;
  return ThemeRange{.start_us = start, .end_us = end};
}

// Une ligne : taille, début et fin de l'opening, de l'ending, chemin ; séparés par des tabulations.
std::optional<Entry> parse_line(std::string_view line) {
  std::vector<std::string_view> fields;
  for (std::size_t at = 0;;) {
    const std::size_t tab = line.find('\t', at);
    fields.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
    if (tab == std::string_view::npos) break;
    at = tab + 1;
  }
  if (fields.size() != 6 || fields[5].empty()) return std::nullopt;
  Entry e;
  std::array<std::int64_t, 4> at{};
  if (!parse(fields[0], e.size)) return std::nullopt;
  for (std::size_t i = 0; i < at.size(); ++i)
    if (!parse(fields[i + 1], at[i])) return std::nullopt;
  e.themes = EpisodeThemes{.opening = range_of(at[0], at[1]), .ending = range_of(at[2], at[3])};
  e.finished = at[0] != kPending && at[2] != kPending;
  e.path = std::string(fields[5]);
  return e;
}

// Absent : aucune entrée. Présent mais illisible (tenu par un autre programme sous Windows, trop de fichiers
// ouverts, droits) : refusé, sinon la réécriture qui suit perdrait toutes les autres entrées (comme
// resume.cpp, load_for_update).
std::expected<std::vector<Entry>, Refusal> load(const std::filesystem::path& store) {
  auto text = core::read_text_file_if_present(store);
  if (!text) return std::unexpected(std::move(text.error()));
  std::vector<Entry> entries;
  std::istringstream in(text->value_or(std::string()));
  std::string line;
  while (std::getline(in, line))
    if (auto e = parse_line(line)) entries.push_back(std::move(*e));
  return entries;
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace

std::optional<CachedThemes> cached_search(const std::filesystem::path& store,
                                          const std::filesystem::path& file) {
  const auto wanted = identify(file);
  if (!wanted) return std::nullopt;
  const std::scoped_lock lock(writers());
  const auto entries = load(store);
  if (!entries) return std::nullopt;
  for (const Entry& e : *entries)
    if (e.path == wanted->path && e.size == wanted->size)
      return CachedThemes{.themes = e.themes, .finished = e.finished};
  return std::nullopt;
}

std::optional<EpisodeThemes> cached_themes(const std::filesystem::path& store,
                                           const std::filesystem::path& file) {
  const auto found = cached_search(store, file);
  return found ? std::optional<EpisodeThemes>(found->themes) : std::nullopt;
}

std::expected<void, Refusal> remember_themes(const std::filesystem::path& store,
                                             const std::filesystem::path& file, const EpisodeThemes& themes,
                                             bool finished) {
  auto entry = identify(file);
  if (!entry) return refuse(RefusalCode::FileUnreadable, "vidéo introuvable : génériques non gardés");
  entry->themes = themes;
  entry->finished = finished;
  const std::scoped_lock lock(writers());
  auto loaded = load(store);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  std::erase_if(entries, [&](const Entry& e) { return e.path == entry->path; });
  entries.push_back(std::move(*entry));
  if (entries.size() > kThemeEntries)
    entries.erase(entries.begin(), entries.begin() + static_cast<long>(entries.size() - kThemeEntries));
  std::string text;
  for (const Entry& e : entries) {
    const std::int64_t none = e.finished ? -1 : kPending;
    const auto field = [none](const std::optional<ThemeRange>& range, bool end) {
      return range ? (end ? range->end_us : range->start_us) : none;
    };
    text += std::format("{}\t{}\t{}\t{}\t{}\t{}\n", e.size, field(e.themes.opening, false),
                        field(e.themes.opening, true), field(e.themes.ending, false),
                        field(e.themes.ending, true), e.path);
  }
  return core::write_text_atomically(store, text);
}

std::expected<void, Refusal> remember_neighbour_themes(const std::filesystem::path& store,
                                                       const std::filesystem::path& neighbour,
                                                       const EpisodeThemes& themes) {
  if (!themes.opening || !themes.ending) return {};
  return remember_themes(store, neighbour, themes);
}

}  // namespace kirari::app::play
