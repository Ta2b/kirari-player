// Les petits fichiers de la session, une entrée par ligne et des champs séparés par des tabulations :
// la reprise (resume.tsv), les génériques trouvés, la série des dossiers, les comptes des listes. Leur
// lecture, leurs champs et la borne de leurs entrées sont écrits une fois : un correctif de l'un vaut pour
// tous (la purge A09-11 n'était arrivée que sur un chemin). Chacun garde son format et son écriture.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/charconv.h"
#include "core/types.h"

namespace kirari::app::play::tsv {

// Les lignes d'un texte, sans leur fin (« \n » ou « \r\n », un fichier repassé par un éditeur Windows).
std::vector<std::string_view> lines(std::string_view text);

// Les champs d'une ligne ; une ligne sans tabulation en a un.
std::vector<std::string_view> fields(std::string_view line);

// Un texte libre (titre, nom d'utilisateur) tenu sur un champ : tabulations et fins de ligne deviennent des
// espaces.
std::string one_line(std::string_view text);

// Un entier qui occupe tout le champ.
template <class T>
bool number(std::string_view text, T& value) {
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

// Le chemin absolu d'un fichier ou d'un dossier tel qu'un champ le garde : sans . ni .., en UTF-8 (jamais
// path::string(), un nom japonais sous Windows, A13-11). Rien s'il ne se résout pas ou s'il contient une
// tabulation ou une fin de ligne, qu'une ligne ne sait pas porter.
std::optional<std::string> path_field(const std::filesystem::path& path);

// Pourquoi on lit : chercher une entrée, ou relire avant de réécrire tout le fichier.
enum class ReadFor : bool { Lookup, Rewrite };

// Le texte du fichier ; vide s'il n'existe pas. Présent mais illisible : refusé. Avant une réécriture,
// quelques essais d'abord : un fichier tenu un instant par un autre programme sous Windows ne doit pas passer
// pour vide, sinon la réécriture perd toutes les autres entrées.
std::expected<std::string, Refusal> read_text(const std::filesystem::path& store, ReadFor why);

// Les entrées lisibles du fichier, de la plus ancienne à la plus récente ; parse rend un std::optional
// d'entrée, et une ligne qu'il refuse est ignorée.
template <class Parse>
auto read_entries(const std::filesystem::path& store, ReadFor why, Parse parse)
    -> std::expected<std::vector<typename decltype(parse(std::string_view()))::value_type>, Refusal> {
  using Entry = typename decltype(parse(std::string_view()))::value_type;
  auto text = read_text(store, why);
  if (!text) return std::unexpected(std::move(text.error()));
  std::vector<Entry> entries;
  for (const std::string_view line : lines(*text))
    if (auto entry = parse(line)) entries.push_back(std::move(*entry));
  return entries;
}

// Ne garde que les cap entrées les plus récentes (les dernières).
template <class Entry>
void keep_last(std::vector<Entry>& entries, std::size_t cap) {
  if (entries.size() > cap) entries.erase(entries.begin(), entries.end() - static_cast<std::ptrdiff_t>(cap));
}

}  // namespace kirari::app::play::tsv
