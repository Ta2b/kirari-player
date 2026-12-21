// The series and the episode read in a file name (episode_name.h).
#include "app/play/session/episode_name.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <format>
#include <utility>
#include <vector>

#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// --- Words of the name ---

bool digit(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

// A "." that joins rather than separates: between two digits ("DDP5.1", "12.5"), or after a single letter
// before a digit ("H.264"). Read as a space, it would leave a bare number taken for the episode.
bool joining_dot(std::string_view stem, std::size_t at, const std::string& word) {
  if (word.empty() || at + 1 >= stem.size() || !digit(stem[at + 1])) return false;
  if (word.size() == 1 && std::isalpha(static_cast<unsigned char>(word[0])) != 0) return true;
  if (!digit(word.back())) return false;
  // Digits up to the next separator: "2025.1080p" is a year then a quality.
  std::size_t end = at + 1;
  while (end < stem.size() && digit(stem[end])) ++end;
  return end == stem.size() || std::string_view(" _.-[({").contains(stem[end]);
}

// The name without its groups in brackets, parentheses or braces (group, quality, checksum), "_" and "." read
// as spaces (joining_dot apart), split at the spaces.
std::vector<std::string> words_of(std::string_view stem) {
  std::vector<std::string> words;
  std::string word;
  int depth = 0;
  // The en and em dashes of release names ("Frieren – 05") separate like "-".
  const auto cut = [&] {
    if (word == "\xE2\x80\x93" || word == "\xE2\x80\x94") word = "-";
    if (!word.empty()) words.push_back(std::exchange(word, {}));
  };
  for (std::size_t at = 0; at < stem.size(); ++at) {
    const char c = stem[at];
    if (c == '[' || c == '(' || c == '{') {
      cut();
      ++depth;
    } else if (c == ']' || c == ')' || c == '}') {
      depth = std::max(0, depth - 1);
    } else if (depth == 0) {
      if (c == ' ' || c == '_' || (c == '.' && !joining_dot(stem, at, word)))
        cut();
      else
        word.push_back(c);
    }
  }
  cut();
  return words;
}

// The number that starts at `from` in word and goes to the end, a "v2" version allowed, a half episode
// ("12.5") read as its whole part, its decimals in thousandths in part (500); nothing otherwise, nor for a
// channel layout ("5.1", "2.0").
std::optional<int> number_in(std::string_view word, std::size_t from = 0, int* part = nullptr) {
  std::string_view digits = word.substr(std::min(from, word.size()));
  int thousandths = 0;
  if (const std::size_t dot = digits.find('.'); dot != std::string_view::npos) {
    if (dot == 1 && digits.size() == 3) return std::nullopt;
    if (dot == 0 || dot + 1 == digits.size() || !std::ranges::all_of(digits.substr(dot + 1), digit))
      return std::nullopt;
    int scale = 100;
    for (const char d : digits.substr(dot + 1, 3)) {
      thousandths += (d - '0') * scale;
      scale /= 10;
    }
    digits = digits.substr(0, dot);
  }
  if (const std::size_t v = digits.find_first_of("vV"); v != std::string_view::npos && v > 0 &&
                                                        v + 1 < digits.size() &&
                                                        std::ranges::all_of(digits.substr(v + 1), digit))
    digits = digits.substr(0, v);
  if (digits.empty() || digits.size() > 4 || !std::ranges::all_of(digits, digit)) return std::nullopt;
  int value = 0;
  std::from_chars(digits.data(), digits.data() + digits.size(), value);
  if (part != nullptr) *part = thousandths;
  return value;
}

std::string upper(std::string_view word) {
  std::string out(word);
  std::ranges::transform(out, out.begin(), core::ascii_upper);
  return out;
}

// --- Episode number ---

struct Found {
  std::size_t at = 0;  // the first word that is no longer the title
  int season = 0;
  int episode = 0;
  int part = 0;  // "12.5": 500
};

// "S02E05", "E05", "EP05", "Episode 5".
std::optional<Found> marked_episode(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string w = upper(words[i]);
    if (w.size() > 3 && w[0] == 'S' && digit(w[1])) {
      const std::size_t e = w.find('E');
      if (e != std::string::npos && e > 1) {
        int part = 0;
        const auto season = number_in(std::string_view(w).substr(0, e), 1);
        const auto episode = number_in(w, e + 1, &part);
        if (season && episode) return Found{i, *season, *episode, part};
      }
    }
    for (const std::string_view tag : {"EPISODE", "EP", "E"}) {
      if (!w.starts_with(tag)) continue;
      int part = 0;
      if (w.size() > tag.size()) {
        if (const auto episode = number_in(w, tag.size(), &part)) return Found{i, 0, *episode, part};
      } else if (i + 1 < words.size() && tag != "E") {
        if (const auto episode = number_in(words[i + 1], 0, &part)) return Found{i, 0, *episode, part};
      }
    }
  }
  return std::nullopt;
}

bool year_word(const std::string& word) {
  return word.size() == 4 && (word.starts_with("19") || word.starts_with("20"));
}

// A number alone: the one after "-" ("Title - 05"), otherwise the last one that is not a year.
std::optional<Found> bare_episode(const std::vector<std::string>& words) {
  std::optional<Found> last;
  for (std::size_t i = 1; i < words.size(); ++i) {
    int part = 0;
    const auto episode = number_in(words[i], 0, &part);
    if (!episode) continue;
    if (year_word(words[i])) continue;  // after "-" too: "Re:Zero - 2016 Special - 03"
    if (words[i - 1] == "-") return Found{i, 0, *episode, part};
    last = Found{i, 0, *episode, part};
  }
  // The name alone a number: an episode ("05"), not a year ("2012", "1917": a film).
  int part = 0;
  if (!last && !words.empty() && !year_word(words[0]))
    if (const auto episode = number_in(words[0], 0, &part)) last = Found{0, 0, *episode, part};
  return last;
}

// The title: the words before the number, without "-" or "S2" at the end (the season is kept apart).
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

// A film: no episode number, but a year after at least one title word; the title stops there.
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

// The name and, for an episode, the decimals of its number (part, in thousandths).
std::optional<EpisodeName> read_name(std::string_view stem, std::string_view folder, int& part) {
  const std::vector<std::string> words = words_of(stem);
  std::optional<Found> found = marked_episode(words);
  if (!found) found = bare_episode(words);
  if (!found) return film_name(words);
  if (found->episode < 1) return std::nullopt;
  part = found->part;
  EpisodeName name{.season = found->season, .episode = found->episode};
  name.title = title_of(words, found->at, name.season);
  if (name.title.empty()) {
    const std::vector<std::string> folder_words = words_of(folder);
    name.title = title_of(folder_words, folder_words.size(), name.season);
  }
  if (name.title.empty()) return std::nullopt;
  return name;
}

}  // namespace

std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder) {
  int part = 0;
  return read_name(stem, folder, part);
}

std::optional<EpisodePlace> episode_place(std::string_view stem, std::string_view folder) {
  int part = 0;
  const std::optional<EpisodeName> name = read_name(stem, folder, part);
  if (!name || name->film) return std::nullopt;
  return EpisodePlace{.series = core::ascii_lower(name->title),
                      .season = std::max(name->season, 1),
                      .episode = name->episode,
                      .part = part};
}

std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file) {
  return episode_name(core::to_utf8(file.stem()), core::to_utf8(file.parent_path().filename()));
}

bool same_series(const std::filesystem::path& a, const std::filesystem::path& b) {
  const std::optional<EpisodeName> first = file_episode_name(a);
  const std::optional<EpisodeName> second = file_episode_name(b);
  if (!first || !second || first->season != second->season || first->title.empty()) return false;
  return core::iequal(first->title, second->title);
}

std::string series_search(const EpisodeName& name) {
  return name.season > 1 ? std::format("{} Season {}", name.title, name.season) : name.title;
}

}  // namespace kirari::app::play
