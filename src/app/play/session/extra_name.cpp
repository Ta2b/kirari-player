// The names that are not an episode of their series (extra_name.h).
#include "app/play/session/extra_name.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "app/play/session/episode_name.h"
#include "core/text.h"

namespace kirari::app::play {
namespace {

bool digit(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

// The words of a name (letters and digits), in uppercase; a "-" between two spaces is one too.
std::vector<std::string> words_of(std::string_view name) {
  std::vector<std::string> words;
  std::string word;
  for (std::size_t i = 0; i < name.size(); ++i) {
    if (std::isalnum(static_cast<unsigned char>(name[i])) != 0) {
      word.push_back(core::ascii_upper(name[i]));
      continue;
    }
    if (!word.empty()) words.push_back(std::exchange(word, {}));
    const bool alone = i > 0 && i + 1 < name.size() && (name[i - 1] == ' ' || name[i - 1] == '_') &&
                       (name[i + 1] == ' ' || name[i + 1] == '_');
    if (name[i] == '-' && alone) words.emplace_back("-");
  }
  if (!word.empty()) words.push_back(word);
  return words;
}

bool pure_number(const std::string& word) {
  return !word.empty() && std::ranges::all_of(word, digit);
}

// An episode number: a number alone that is neither a year ("(2008)"), nor the rank of a volume or a disc
// ("Vol 1 Menu", "BD 2 Menu").
bool episode_number(const std::vector<std::string>& words, std::size_t i) {
  const std::string& word = words[i];
  if (!pure_number(word)) return false;
  if (word.size() == 4 && (word.starts_with("19") || word.starts_with("20"))) return false;
  if (i == 0) return true;
  const std::string& before = words[i - 1];
  return before != "VOL" && before != "VOLUME" && before != "DISC" && before != "DISK" && before != "BD" &&
         before != "DVD";
}

// One of these words, alone or stuck to its number ("CM01", "PV2", "Menu01": words_of keeps letters and
// digits together).
bool tagged(std::string_view word, std::span<const std::string_view> tags) {
  return std::ranges::any_of(tags, [&](std::string_view tag) {
    return word.starts_with(tag) && std::ranges::all_of(word.substr(tag.size()), digit);
  });
}

bool extra_word(std::string_view word) {
  static constexpr std::array<std::string_view, 6> kExtras{"PV",      "CM",     "MENU",
                                                           "TRAILER", "TEASER", "PREVIEW"};
  return tagged(word, kExtras);
}

// "Clean Opening", "Textless ED2".
bool textless_theme(std::span<const std::string> words) {
  static constexpr std::array<std::string_view, 4> kThemes{"OPENING", "ENDING", "OP", "ED"};
  return words.size() > 1 && (words[0] == "CLEAN" || words[0] == "TEXTLESS") && tagged(words[1], kThemes);
}

// "OP01", "ED2", or "- Extra 1": the number apart counts right after "-" only ("Fate Extra 05").
bool numbered_extra(std::span<const std::string> words, std::size_t i) {
  static constexpr std::array<std::string_view, 3> kNumbered{"OP", "ED", "EXTRA"};
  if (!tagged(words[i], kNumbered)) return false;
  if (!std::ranges::contains(kNumbered, words[i])) return true;
  return (i == 0 || words[i - 1] == "-") && i + 1 < words.size() && pure_number(words[i + 1]);
}

// A bracket of the name whose words are these.
template <class Match>
bool has_bracket(std::string_view stem, Match match) {
  for (std::size_t open = stem.find('['); open != std::string_view::npos; open = stem.find('[', open + 1))
    if (match(words_of(stem.substr(open + 1, stem.find(']', open) - open - 1)))) return true;
  return false;
}

// The extra's word alone in a bracket ("[Menu]", "[PV01]"): not a word of the title, wherever the number is.
bool bracketed_extra(const std::vector<std::string>& words) {
  return words.size() == 1 && extra_word(words[0]);
}

// "[OVA]", "[SP2]", "[Special 1]", "[OP]".
bool bracketed_special(const std::vector<std::string>& words) {
  static constexpr auto kSpecials =
      std::to_array<std::string_view>({"OVA", "OAD", "ONA", "SP", "SPECIAL", "SPECIALS", "EXTRA", "EXTRAS",
                                       "BONUS", "OP", "ED", "OPENING", "ENDING"});
  return !words.empty() && tagged(words[0], kSpecials) &&
         (words.size() == 1 || (words.size() == 2 && pure_number(words[1])));
}

}  // namespace

bool extra(std::string_view stem) {
  if (has_bracket(stem, bracketed_extra)) return true;
  const std::vector<std::string> words = words_of(stem);
  bool numbered = false;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string& w = words[i];
    if (w.starts_with("NCOP") || w.starts_with("NCED") || w == "CREDITLESS") return true;
    if (!numbered &&
        (extra_word(w) || textless_theme(std::span(words).subspan(i)) || numbered_extra(words, i)))
      return true;
    // After an episode's mark, the title starts one word further: "Ep01 Preview" is the preview of episode 1.
    const bool marked = i > 0 && !pure_number(words[i - 1]) && numbers_episode(words[i - 1]);
    numbered = numbered || marked || episode_number(words, i);
  }
  return false;
}

bool extra_after_year(std::string_view rest) {
  return extra(rest) || has_bracket(rest, bracketed_special);
}

}  // namespace kirari::app::play
