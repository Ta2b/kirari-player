// La série confirmée pour un dossier (series_folders.h) : un fichier texte réécrit d'un coup.
#include "app/play/session/series_folders.h"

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
  FolderSeries series;
  std::string path;
};

std::optional<std::string> folder_key(const std::filesystem::path& folder) {
  std::error_code error;
  const std::filesystem::path absolute = std::filesystem::weakly_canonical(folder, error);
  if (error) return std::nullopt;
  std::string path = core::to_utf8(absolute);
  if (path.empty() || path.find_first_of("\t\n\r") != std::string::npos) return std::nullopt;
  return path;
}

bool parse(std::string_view text, int& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// suivi, AniList, MyAnimeList, épisodes, titre, chemin ; séparés par des tabulations.
std::optional<Entry> parse_line(std::string_view line) {
  std::vector<std::string_view> fields;
  for (std::size_t at = 0;;) {
    const std::size_t tab = line.find('\t', at);
    fields.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
    if (tab == std::string_view::npos) break;
    at = tab + 1;
  }
  if (fields.size() != 6 || fields[5].empty() || (fields[0] != "0" && fields[0] != "1")) return std::nullopt;
  Entry e;
  int mal = -1;
  if (!parse(fields[1], e.series.anilist_id) || !parse(fields[2], mal) ||
      !parse(fields[3], e.series.episodes))
    return std::nullopt;
  e.series.track = fields[0] == "1";
  if (mal > 0) e.series.mal_id = mal;
  e.series.title = std::string(fields[4]);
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

std::string one_line(std::string text) {
  for (char& c : text)
    if (c == '\t' || c == '\n' || c == '\r') c = ' ';
  return text;
}

}  // namespace

std::optional<FolderSeries> folder_series(const std::filesystem::path& store,
                                          const std::filesystem::path& folder) {
  const auto key = folder_key(folder);
  if (!key) return std::nullopt;
  const std::scoped_lock lock(writers());
  const auto entries = load(store);
  if (!entries) return std::nullopt;
  for (const Entry& e : *entries)
    if (e.path == *key) return e.series;
  return std::nullopt;
}

std::expected<void, Refusal> remember_folder_series(const std::filesystem::path& store,
                                                    const std::filesystem::path& folder,
                                                    const FolderSeries& series) {
  const auto key = folder_key(folder);
  if (!key) return refuse(RefusalCode::FileUnreadable, "dossier introuvable : série non retenue");
  const std::scoped_lock lock(writers());
  auto loaded = load(store);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  std::vector<Entry> entries = std::move(*loaded);
  std::erase_if(entries, [&](const Entry& e) { return e.path == *key; });
  entries.push_back({.series = series, .path = *key});
  if (entries.size() > kFolderEntries)
    entries.erase(entries.begin(), entries.begin() + static_cast<long>(entries.size() - kFolderEntries));
  std::string text;
  for (const Entry& e : entries)
    text += std::format("{}\t{}\t{}\t{}\t{}\t{}\n", e.series.track ? 1 : 0, e.series.anilist_id,
                        e.series.mal_id.value_or(-1), e.series.episodes, one_line(e.series.title), e.path);
  return core::write_text_atomically(store, text);
}

}  // namespace kirari::app::play
