// La série et l'épisode lus dans un nom de fichier (episode_name.h).
#include "app/play/session/episode_name.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <format>
#include <utility>
#include <vector>

#include "core/text.h"
#include "onnx/utf8.h"

namespace kirari::app::play {
namespace {

// --- Mots du nom ---

bool digit(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

// Le nom sans ses groupes entre crochets, parenthèses ou accolades (groupe, qualité, somme de contrôle),
// « _ » et « . » lus comme des espaces, découpé aux espaces.
std::vector<std::string> words_of(std::string_view stem) {
  std::vector<std::string> words;
  std::string word;
  int depth = 0;
  const auto cut = [&] {
    if (!word.empty()) words.push_back(std::exchange(word, {}));
  };
  for (const char c : stem) {
    if (c == '[' || c == '(' || c == '{') {
      cut();
      ++depth;
    } else if (c == ']' || c == ')' || c == '}') {
      depth = std::max(0, depth - 1);
    } else if (depth == 0) {
      if (c == ' ' || c == '_' || c == '.')
        cut();
      else
        word.push_back(c);
    }
  }
  cut();
  return words;
}

// Le nombre qui commence en `from` de word et va jusqu'au bout, une version « v2 » permise ; rien sinon.
std::optional<int> number_in(std::string_view word, std::size_t from = 0) {
  std::string_view digits = word.substr(std::min(from, word.size()));
  if (const std::size_t v = digits.find_first_of("vV"); v != std::string_view::npos && v > 0 &&
                                                        v + 1 < digits.size() &&
                                                        std::ranges::all_of(digits.substr(v + 1), digit))
    digits = digits.substr(0, v);
  if (digits.empty() || digits.size() > 4 || !std::ranges::all_of(digits, digit)) return std::nullopt;
  int value = 0;
  std::from_chars(digits.data(), digits.data() + digits.size(), value);
  return value;
}

std::string upper(std::string_view word) {
  std::string out(word);
  std::ranges::transform(out, out.begin(), core::ascii_upper);
  return out;
}

// --- Numéro d'épisode ---

struct Found {
  std::size_t at = 0;  // le premier mot qui n'est plus le titre
  int season = 0;
  int episode = 0;
};

// « S02E05 », « E05 », « EP05 », « Episode 5 ».
std::optional<Found> marked_episode(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string w = upper(words[i]);
    if (w.size() > 3 && w[0] == 'S' && digit(w[1])) {
      const std::size_t e = w.find('E');
      if (e != std::string::npos && e > 1) {
        const auto season = number_in(std::string_view(w).substr(0, e), 1);
        const auto episode = number_in(w, e + 1);
        if (season && episode) return Found{i, *season, *episode};
      }
    }
    for (const std::string_view tag : {"EPISODE", "EP", "E"}) {
      if (!w.starts_with(tag)) continue;
      if (w.size() > tag.size()) {
        if (const auto episode = number_in(w, tag.size())) return Found{i, 0, *episode};
      } else if (i + 1 < words.size() && tag != "E") {
        if (const auto episode = number_in(words[i + 1])) return Found{i, 0, *episode};
      }
    }
  }
  return std::nullopt;
}

// Un nombre seul : celui qui suit « - » (« Titre - 05 »), sinon le dernier qui n'est pas une année.
std::optional<Found> bare_episode(const std::vector<std::string>& words) {
  std::optional<Found> last;
  for (std::size_t i = 1; i < words.size(); ++i) {
    const auto episode = number_in(words[i]);
    if (!episode) continue;
    const bool year = words[i].size() == 4 && (words[i].starts_with("19") || words[i].starts_with("20"));
    if (words[i - 1] == "-") return Found{i, 0, *episode};
    if (!year) last = Found{i, 0, *episode};
  }
  if (!last && !words.empty())
    if (const auto episode = number_in(words[0])) last = Found{0, 0, *episode};
  return last;
}

// Le titre : les mots avant le numéro, sans « - » ni « S2 » au bout (la saison est gardée à part).
std::string title_of(const std::vector<std::string>& words, std::size_t end, int& season) {
  while (end > 0) {
    const std::string w = upper(words[end - 1]);
    if (w == "-") {
      --end;
    } else if (const auto number = w.size() >= 2 && w[0] == 'S' ? number_in(w, 1) : std::nullopt;
               number && season == 0) {
      season = *number;
      --end;
    } else {
      break;
    }
  }
  std::string title;
  for (std::size_t i = 0; i < end; ++i) {
    if (words[i] == "-" && (i == 0 || i + 1 == end)) continue;
    if (!title.empty()) title.push_back(' ');
    title += words[i];
  }
  return title;
}

// Un film : pas de numéro d'épisode, mais une année après au moins un mot de titre ; le titre s'arrête là.
std::optional<EpisodeName> film_name(const std::vector<std::string>& words) {
  for (std::size_t i = 1; i < words.size(); ++i) {
    const bool year = words[i].size() == 4 && (words[i].starts_with("19") || words[i].starts_with("20")) &&
                      std::ranges::all_of(words[i], digit);
    if (!year) continue;
    int season = 0;
    std::string title = title_of(words, i, season);
    if (title.empty()) return std::nullopt;
    return EpisodeName{.title = std::move(title), .season = season, .episode = 1, .film = true};
  }
  return std::nullopt;
}

}  // namespace

std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder) {
  const std::vector<std::string> words = words_of(stem);
  std::optional<Found> found = marked_episode(words);
  if (!found) found = bare_episode(words);
  if (!found) return film_name(words);
  if (found->episode < 1) return std::nullopt;
  EpisodeName name{.season = found->season, .episode = found->episode};
  name.title = title_of(words, found->at, name.season);
  if (name.title.empty()) {
    const std::vector<std::string> folder_words = words_of(folder);
    name.title = title_of(folder_words, folder_words.size(), name.season);
  }
  if (name.title.empty()) return std::nullopt;
  return name;
}

std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file) {
  return episode_name(onnx::utf8_path(file.stem()), onnx::utf8_path(file.parent_path().filename()));
}

bool same_series(const std::filesystem::path& a, const std::filesystem::path& b) {
  const std::optional<EpisodeName> first = file_episode_name(a);
  const std::optional<EpisodeName> second = file_episode_name(b);
  if (!first || !second || first->season != second->season || first->title.empty()) return false;
  return std::ranges::equal(first->title, second->title, [](char x, char y) {
    return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
  });
}

std::string series_search(const EpisodeName& name) {
  return name.season > 1 ? std::format("{} Season {}", name.title, name.season) : name.title;
}

}  // namespace kirari::app::play
