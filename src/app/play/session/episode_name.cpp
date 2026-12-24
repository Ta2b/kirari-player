// The series and the episode read in a file name (episode_name.h).
#include "app/play/session/episode_name.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <format>
#include <utility>
#include <vector>

#include "app/play/session/extra_name.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// --- Words of the name ---

// What stands before the number of "第05話", the counter of Japanese and Chinese names.
constexpr std::string_view kCounterBefore = "第";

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

// The full-width forms of Japanese and Chinese names in ASCII: digits, brackets, space and "#".
std::string ascii_forms(std::string_view stem) {
  struct Form {
    std::string_view wide;
    char ascii;
  };
  static constexpr std::array kForms = {Form{"　", ' '}, Form{"【", '['}, Form{"】", ']'}, Form{"［", '['},
                                        Form{"］", ']'}, Form{"（", '('}, Form{"）", ')'}, Form{"＃", '#'}};
  std::string out;
  out.reserve(stem.size());
  for (std::size_t at = 0; at < stem.size();) {
    const std::string_view three = stem.substr(at, 3);
    if (three >= "０" && three <= "９" && three.size() == 3) {
      out.push_back(static_cast<char>('0' + (three[2] - std::string_view("０")[2])));
      at += 3;
      continue;
    }
    std::size_t form = 0;
    while (form < kForms.size() && kForms.at(form).wide != three) ++form;
    const bool wide = form < kForms.size();
    out.push_back(wide ? kForms.at(form).ascii : stem[at]);
    at += wide ? three.size() : 1;
  }
  return out;
}

// A group in brackets, parentheses or braces, and the number of words before it.
struct Group {
  char open = '[';
  std::string text;
  std::size_t before = 0;
};

struct NameParts {
  std::vector<std::string> words;
  std::vector<Group> groups;
};

// The word cut out of the name, empty if it says nothing. The en and em dashes of release names ("Frieren –
// 05") separate like "-"; "★10月新番★", the season's banner of Chinese groups, is not a word of the title.
std::string clean_word(std::string word) {
  if (word == "\xE2\x80\x93" || word == "\xE2\x80\x94") return "-";
  if (word.size() > 6 && word.starts_with("★") && word.ends_with("★")) return {};
  return word;
}

// "Title第05話": the counter is a word of its own.
bool counter_starts(std::string_view stem, std::size_t at) {
  const std::string_view rest = stem.substr(at);
  return rest.size() > kCounterBefore.size() && rest.starts_with(kCounterBefore) &&
         digit(rest[kCounterBefore.size()]);
}

// "03. Title", the name's first word: read as "03 - Title".
bool ranks_title(std::string_view stem, std::size_t at, std::string_view word) {
  return stem.substr(at).starts_with(". ") && !word.empty() && std::ranges::all_of(word, digit);
}

// "1 of 12" at the end of the words so far: one word, so that nothing takes the total for the episode.
void join_total(std::vector<std::string>& words) {
  const auto number = [](std::string_view word) {
    return !word.empty() && word.size() <= 4 && std::ranges::all_of(word, digit);
  };
  if (words.size() < 3) return;
  const std::size_t of = words.size() - 2;
  if (!core::iequal(words[of], "of") || !number(words[of - 1]) || !number(words[of + 1])) return;
  words[of - 1] += std::format(" {} {}", words[of], words[of + 1]);
  words.resize(of);
}

std::string upper(std::string_view word) {
  std::string out(word);
  std::ranges::transform(out, out.begin(), core::ascii_upper);
  return out;
}

// The same, without the accent of "É" and "é", composed or not (macOS): "ÉPISODE" is "EPISODE".
std::string upper_plain(std::string_view word) {
  std::string out = upper(word);
  for (const std::string_view accented : {"\xC3\x89", "\xC3\xA9", "E\xCC\x81"})
    for (std::size_t at = out.find(accented); at != std::string::npos; at = out.find(accented, at + 1))
      out.replace(at, accented.size(), "E");
  return out;
}

// A word of the release, after the title and the number.
bool release_word(std::string_view word) {
  const std::string w = upper(word);
  if (std::ranges::any_of(w, digit) && !std::ranges::all_of(w, digit)) return true;  // "1080P", "X264"
  return std::ranges::contains(
      std::to_array<std::string_view>({"VOSTFR", "SUBFRENCH", "VOSTA",  "VO",      "VF",  "MULTI",  "RAW",
                                       "BD",     "BDRIP",     "BLURAY", "BLU-RAY", "DVD", "DVDRIP", "WEB",
                                       "WEBRIP", "WEB-DL",    "HDTV",   "TV",      "END", "FIN",    "FINAL"}),
      w);
}

// --- Numbers ---

struct Number {
  int value = 0;
  int part = 0;            // "12.5": 500
  int last = 0;            // the last episode of "01-02", value for a single one
  std::size_t digits = 0;  // as written
  // "05", which numbers an episode: a title's number is never written so ("009" and "00" are titles).
  bool padded = false;
  std::optional<NumberPair> pair = std::nullopt;  // "1-05": value and last are its two numbers
};

// "05A", "05b": the letter of an episode in several files; 0 without one. Two digits at least: "3D" is a
// word.
int part_letter(std::string_view word) {
  if (word.size() < 3 || word.size() > 4 || !std::ranges::all_of(word.substr(0, word.size() - 1), digit))
    return 0;
  const char letter = core::ascii_upper(word.back());
  return letter >= 'A' && letter <= 'C' ? letter - 'A' + 1 : 0;
}

// The number that fills word, a "v2" version allowed, a half episode ("12.5") read as its whole part, its
// decimals in thousandths, and a part ("05B") as the next of these; nothing otherwise, nor for a channel
// layout ("5.1", "2.0").
std::optional<Number> number_in(std::string_view word) {
  std::string_view digits = word;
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
  if (const int part = part_letter(digits); part > 0 && thousandths == 0) {
    thousandths = part;
    digits.remove_suffix(1);
  }
  if (digits.empty() || digits.size() > 4 || !std::ranges::all_of(digits, digit)) return std::nullopt;
  int value = 0;
  std::from_chars(digits.data(), digits.data() + digits.size(), value);
  return Number{.value = value,
                .part = thousandths,
                .last = value,
                .digits = digits.size(),
                .padded = digits.size() == 2 && digits[0] == '0' && value > 0};
}

// "1 of 12" (join_total, the only word with a space): the first number, which only an episode is written as.
std::optional<Number> out_of_total(std::string_view word) {
  const std::size_t of = word.find(' ');
  if (of == std::string_view::npos) return std::nullopt;
  std::optional<Number> number = number_in(word.substr(0, of));
  if (number) number->padded = true;
  return number;
}

// Without the marks repeated in front of the last episode of a range: "E02", "EP02", "S01E02".
std::string_view without_marks(std::string_view text) {
  if (text.starts_with('S')) {
    const std::size_t e = text.find('E');
    if (e != std::string_view::npos && std::ranges::all_of(text.substr(1, e - 1), digit))
      text.remove_prefix(e);
  }
  if (text.starts_with('E')) text.remove_prefix(1);
  if (text.starts_with('P')) text.remove_prefix(1);
  return text;
}

// An episode, or the range of a file that holds several ("01-02", "01E02", "01-S01E02"), in upper case. What
// follows "-" without going up is the release group after a mark ("S01E05-GRP"), a title otherwise ("22-7").
std::optional<Number> episodes_in(std::string_view text, bool marked) {
  constexpr std::string_view kJoins = "-~+&E";
  std::size_t join = text.find_first_of(kJoins);
  std::optional<Number> number = number_in(text.substr(0, join));
  while (number && join != std::string_view::npos) {
    text = without_marks(text.substr(text[join] == 'E' ? join : join + 1));
    join = text.find_first_of(kJoins);
    const std::optional<Number> next = number_in(text.substr(0, join));
    if (!next || next->value <= number->last) return marked ? number : std::nullopt;
    number->last = next->value;
  }
  return number;
}

// The likeliest meaning of "first-second" by itself.
PairMeaning meaning_alone(const Number& first, const Number& second) {
  if (first.value == second.value && first.value >= 10) return PairMeaning::OfTotal;  // "24-24"
  if (second.value <= first.value) return PairMeaning::SeasonEpisode;
  // "1-05" and "1-12", but "01-12", and "9-10" in a series that writes no zero.
  const bool widens = first.digits == 1 && second.digits > 1 && !(first.value == 9 && second.value == 10);
  return widens ? PairMeaning::SeasonEpisode : PairMeaning::Range;
}

// "1-05", "01-02", "05-24", whatever they mean. "22-7" is a title, "4-3" the shape of the picture.
std::optional<Number> joined_numbers(std::string_view text) {
  const std::size_t dash = text.find('-');
  if (dash == std::string_view::npos) return std::nullopt;
  const std::string_view after = text.substr(dash + 1);
  const std::optional<Number> first = number_in(text.substr(0, dash));
  const std::optional<Number> second = number_in(after);
  if (!first || !second || first->part != 0) return std::nullopt;
  if (second->value <= first->value && second->digits == 1 && (first->digits > 1 || text == "4-3"))
    return std::nullopt;
  return Number{.value = first->value,
                .last = second->value,
                .digits = first->digits,
                .padded = true,
                .pair = NumberPair{.first = first->value,
                                   .second = second->value,
                                   .part = second->part,
                                   .season = std::nullopt,
                                   .alone = meaning_alone(*first, *second),
                                   .spelled = first->digits == 1 && second->digits > 1 && after[0] == '0'}};
}

// --- Name cut into words and groups ---

// "1080p", "720i": the height of the picture.
bool picture_height(std::string_view word) {
  const std::string_view lines = word.substr(0, word.find_first_of("pPiI"));
  return lines.size() + 1 == word.size() && lines.size() >= 3 && lines.size() <= 4 &&
         std::ranges::all_of(lines, digit);
}

// "10b", the depth of the picture or of the sound, and not the second part of the tenth episode: a height
// comes before it, or another number when it is written in lower case. After "-" or "Episode", it is the
// episode.
bool bit_depth(const NameParts& before, std::string_view word) {
  constexpr auto kDepths = std::to_array<std::string_view>({"10b", "12b", "16b", "24b"});
  if (!std::ranges::contains(kDepths, core::ascii_lower(word))) return false;
  const std::string last = before.words.empty() ? std::string() : upper_plain(before.words.back());
  const bool follows = before.groups.empty() || before.groups.back().before < before.words.size();
  if (follows && (last == "-" || last == "EP" || last == "EPISODE")) return false;
  const auto tells = [&](std::string_view text, bool numbers) {
    return picture_height(text) || (numbers && word.back() == 'b' && number_in(text));
  };
  for (const std::string& one : before.words)
    if (tells(one, true)) return true;
  for (const Group& group : before.groups) {
    if (&group == &before.groups.front() && group.before == 0) continue;  // the release group
    // A title in brackets can hold a number: "[Group][Mob Psycho 100][10b]".
    for (const std::string_view one : core::split(group.text, ' '))
      if (tells(one, group.before > 0)) return true;
  }
  return false;
}

// The groups of a name (release group, quality, checksum) apart from its words, "_" and "." read as spaces
// (joining_dot apart), split at the spaces.
NameParts parts_of(std::string_view name) {
  const std::string stem = ascii_forms(name);
  NameParts parts;
  std::string word;
  int depth = 0;
  std::size_t opened = 0;
  const auto cut = [&] {
    if (std::string clean = clean_word(std::exchange(word, {})); !clean.empty() && !bit_depth(parts, clean))
      parts.words.push_back(std::move(clean));
    join_total(parts.words);
  };
  const auto close = [&](std::size_t at) {
    std::string text = stem.substr(opened + 1, at - opened - 1);
    if (!bit_depth(parts, text))
      parts.groups.push_back({.open = stem[opened], .text = std::move(text), .before = parts.words.size()});
  };
  for (std::size_t at = 0; at < stem.size(); ++at) {
    const char c = stem[at];
    if (c == '[' || c == '(' || c == '{') {
      cut();
      if (depth++ == 0) opened = at;
    } else if (c == ']' || c == ')' || c == '}') {
      if (depth == 1) close(at);
      depth = std::max(0, depth - 1);
    } else if (depth == 0) {
      const bool ranked = parts.words.empty() && ranks_title(stem, at, word);
      if (counter_starts(stem, at)) cut();
      if (c == ' ' || c == '_' || (c == '.' && !joining_dot(stem, at, word)))
        cut();
      else
        word.push_back(c);
      if (ranked) parts.words.emplace_back("-");
    }
  }
  cut();
  return parts;
}

// --- Episode number ---

struct Found {
  std::size_t at = 0;  // the first word that is no longer the title
  std::optional<int> season = std::nullopt;
  Number number;
  bool special = false;  // "SP01", numbered apart from the series
  // The bracket that holds the number, when the title is in one too.
  std::optional<std::size_t> group = std::nullopt;
};

// "S02E05", "S02EP05", "S02-E05", "2x05".
std::optional<Found> season_and_episode(std::string_view w) {
  const bool written_s = w.size() > 3 && w[0] == 'S' && digit(w[1]);
  const std::size_t split = w.find(written_s ? 'E' : 'X');
  if (split == std::string_view::npos || split == 0) return std::nullopt;
  const std::string_view before = written_s ? core::trim(w.substr(1, split - 1), "-") : w.substr(0, split);
  const std::string_view after = written_s ? without_marks(w.substr(split)) : w.substr(split + 1);
  // "1280x720" is a size, "3x3 Eyes" a title.
  if (!written_s && (before.size() > 2 || after.size() < 2 || !digit(after[1]))) return std::nullopt;
  const std::optional<Number> season = number_in(before);
  const std::optional<Number> episode = episodes_in(after, true);
  if (!season || !episode) return std::nullopt;
  return Found{.season = season->value, .number = *episode};
}

// "第05話", its counter in Japanese or in Chinese.
std::optional<Number> counted_number(std::string_view w) {
  if (!w.starts_with(kCounterBefore)) return std::nullopt;
  w.remove_prefix(kCounterBefore.size());
  for (const std::string_view counter : {"話", "话", "集", "回"})
    if (const std::size_t end = w.find(counter); end != std::string_view::npos)
      return episodes_in(w.substr(0, end), false);
  return std::nullopt;
}

// "S02E05", "E05", "EP05", "Episode 5", "Épisode 5", "第05話".
std::optional<Found> marked_episode(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string w = upper_plain(words[i]);
    if (std::optional<Found> found = season_and_episode(w)) {
      found->at = i;
      return found;
    }
    if (const auto number = counted_number(w)) return Found{.at = i, .number = *number};
    for (const std::string_view tag : {"EPISODE", "EP", "E"}) {
      if (!w.starts_with(tag)) continue;
      std::optional<Number> number;
      if (w.size() > tag.size()) {
        number = episodes_in(std::string_view(w).substr(tag.size()), tag != "E");
      } else if (i + 1 < words.size() && tag != "E") {
        number = out_of_total(words[i + 1]);
        if (!number) number = episodes_in(upper(words[i + 1]), true);
      }
      if (number) return Found{.at = i, .number = *number};
    }
  }
  return std::nullopt;
}

bool year(int number) {
  return number >= 1900 && number < 2100;
}

// A number alone in its word, a special ("SP01") included; a year is not one, after "-" either: "Re:Zero -
// 2016 Special - 03".
std::optional<Found> lone_number(std::string_view word, std::size_t at) {
  const std::string w = upper(word);
  const bool special = w.starts_with("SP");
  std::optional<Number> number = special ? std::nullopt : joined_numbers(w);
  if (!number) number = episodes_in(std::string_view(w).substr(special ? 2 : 0), false);
  if (!number || year(number->value)) return std::nullopt;
  return Found{
      .at = at, .season = special ? std::optional(0) : std::nullopt, .number = *number, .special = special};
}

// "5-1" after the codec of the sound ("AAC 5-1", "DTS-HD MA 7-1"): its channels.
bool sound_channels(const std::vector<std::string>& words, std::size_t at) {
  const std::string& w = words[at];
  if (at == 0 || w.size() != 3 || !digit(w[0]) || w[1] != '-' || !digit(w[2])) return false;
  constexpr auto kCodecs = std::to_array<std::string_view>(
      {"AAC", "AC3", "AC-3", "EAC3", "E-AC3", "E-AC-3", "DD", "DD+", "DDP", "DTS", "DTS-HD", "MA", "TRUEHD",
       "FLAC", "OPUS", "PCM", "LPCM", "VORBIS", "MP3"});
  return std::ranges::contains(kCodecs, upper(words[at - 1]));
}

// The number of a word of the name: alone, or "1 of 12".
std::optional<Found> word_number(const std::vector<std::string>& words, std::size_t at) {
  if (sound_channels(words, at)) return std::nullopt;
  if (const auto counted = out_of_total(words[at])) return Found{.at = at, .number = *counted};
  return lone_number(words[at], at);
}

// Words that are not the release's follow: "The 7 Blades".
bool title_goes_on(const std::vector<std::string>& words, std::size_t at) {
  return at + 1 < words.size() && words[at + 1] != "-" && !release_word(words[at + 1]);
}

// The number that an episode title follows: right before "-" ("03 - The 7 Blades", "Naruto 03 - Room 10"), or
// "03" at the head of the name. The last one, as the title of the series comes first ("Zom 100 - Bucket List
// 05 -
// ..."), or the first padded one.
std::optional<Found> before_title(const std::vector<std::string>& words) {
  std::optional<Found> last;
  for (std::size_t i = 0; i + 1 < words.size(); ++i) {
    std::optional<Found> found = word_number(words, i);
    if (!found || found->special || found->number.value == 0) continue;
    if (words[i + 1] == "-" && found->number.padded) return found;
    if (words[i + 1] != "-" && (i > 0 || !found->number.padded)) continue;
    found->number.padded = false;  // "07 Ghost 05": without "-", the head can be the title of the series
    last = found;
  }
  return last;
}

// The number right after "-": "Title - 05".
std::optional<Found> after_dash(const std::vector<std::string>& words) {
  for (std::size_t i = 1; i < words.size(); ++i)
    if (words[i - 1] == "-")
      if (auto found = word_number(words, i)) return found;
  return std::nullopt;
}

// What a number beside the one of the episode says of the picture: a height, or the codec H.264 or H.265.
bool picture_number(int number) {
  constexpr std::array kPictureNumbers = {264, 265, 480, 576, 720, 1080, 2160};
  return std::ranges::contains(kPictureNumbers, number);
}

// Which number of a name without a mark is the episode: the likeliest one, or another that only the other
// names of the folder can prefer (episodes.cpp): the one that could be the picture's, the one an episode
// title follows.
enum class NumberChoice : std::uint8_t { Likeliest, Picture, BeforeTitle };

// The last number of the name, or the number the name starts with when there is no other. "Show 05 1080 x264"
// is episode 5, but "One Piece 1080" is a number too.
std::optional<Found> last_number(const std::vector<std::string>& words, NumberChoice choice) {
  std::optional<Found> picture;
  for (std::size_t i = words.size(); i-- > 0;) {
    const std::optional<Found> found = word_number(words, i);
    if (!found || found->special) continue;
    if (found->number.value == 0 && found->number.digits == 1 && !found->number.pair && !found->number.padded)
      continue;  // "Steins;Gate 0"
    if (i + 1 < words.size() && core::iequal(words[i + 1], "fps")) continue;
    if (found->number.pair || choice == NumberChoice::Picture || !picture_number(found->number.value))
      return found;
    if (!picture) picture = found;
  }
  return picture;
}

// The number alone in a bracket: "[05v2]", "[01-02]", "[第05話]", "[12 END]", "[13(OVA)]".
std::optional<Found> group_number(const Group& group) {
  if (group.open != '[') return std::nullopt;
  std::string text = upper(core::trim(std::string_view(group.text).substr(0, group.text.find('('))));
  for (const std::string_view end : {"END", "FIN", "完"})
    if (text.ends_with(end)) text.resize(core::trim(text.substr(0, text.size() - end.size()), " _").size());
  if (const auto counted = counted_number(text)) return Found{.at = group.before, .number = *counted};
  return lone_number(text, group.before);
}

// The number alone in the first bracket that can hold it after the title: "Mob Psycho 100 [01][1080p]", or
// "[Group][Title][01][1080p]". written: the last number of the words. Beside it, "[1080]" is a height and
// "[264]" a codec; beside one that only an episode is written as ("Title 05"), "[10]" is a bit depth or a
// total, unless it is written so too ("Title 02 [05]").
std::optional<Found> bracketed_episode(const NameParts& parts, const std::optional<Found>& written,
                                       NumberChoice choice) {
  const bool all_brackets = parts.words.empty();
  // "07 Ghost [10]": at the head of the name, "07" can be the title's.
  const bool episode_written =
      written && written->number.padded && (written->at > 0 || parts.words.size() == 1);
  for (std::size_t i = all_brackets ? 1 : 0; i < parts.groups.size(); ++i) {
    if (!all_brackets && parts.groups[i].before == 0) continue;
    std::optional<Found> found = group_number(parts.groups[i]);
    if (!found) continue;
    if (written && choice != NumberChoice::Picture && picture_number(found->number.value)) continue;
    if (episode_written && !found->number.padded) continue;
    if (all_brackets) {
      // "[Group][86][05]": the first of the two is the title.
      if (const auto next =
              i == 1 && parts.groups.size() > 2 ? group_number(parts.groups[2]) : std::nullopt) {
        found = next;
        i = 2;
      }
      found->group = i;
    }
    return found;
  }
  return std::nullopt;
}

// "Title #05".
std::optional<Found> hash_number(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i)
    if (words[i].starts_with('#'))
      if (auto found = lone_number(std::string_view(words[i]).substr(1), i)) return found;
  return std::nullopt;
}

// "Jupiter Jazz Part 1 of 2": a part of the episode, whose title comes before; but "Area 88 - Part 1 of 3".
bool part_of_title(const std::vector<std::string>& words, std::size_t at) {
  return at > 1 && words[at - 2] != "-" && out_of_total(words[at]);
}

// "Show 02 of 12 The War Part 1": the title of the episode follows, with its own numbers.
std::optional<Found> counted_episode(const std::vector<std::string>& words) {
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::optional<Number> number = out_of_total(words[i]);
    if (!number) continue;
    const std::string before = i > 0 ? upper(words[i - 1]) : std::string();
    if (before != "PART" && before != "PARTIE") return Found{.at = i, .number = *number};
  }
  return std::nullopt;
}

// Of the number an episode title follows and the last one of the name, without anything else to tell.
Found before_or_last(const std::vector<std::string>& words, const Found& before, const Found& last) {
  // "Zom 100 - Bucket List of the Dead 11", but "13 - The 7 Blades" and "13 - The Last Battle Part 2".
  const std::string counted = last.at > 0 ? upper(words[last.at - 1]) : std::string();
  const bool part = counted == "PART" || counted == "PARTIE";
  if (part && part_of_title(words, last.at)) return before;
  const bool closes_name = !title_goes_on(words, last.at) && !part;
  return last.number.padded || closes_name ? last : before;
}

// The number of a name without a mark. The title of the series and the title of the episode can hold one too:
// what surrounds the number decides, then the way it is written.
std::optional<Found> bare_episode(const NameParts& parts, NumberChoice choice) {
  const std::vector<std::string>& words = parts.words;
  const std::optional<Found> before = before_title(words);
  const bool before_first = before && choice == NumberChoice::BeforeTitle;
  if (const std::optional<Found> after = after_dash(words)) {
    // "03 - 7 Blades", but "Mob Psycho 100 - 05" and "86 - 12 VOSTFR".
    const bool opens_title =
        before && before->at + 2 == after->at && !after->number.padded && title_goes_on(words, after->at);
    return opens_title && (before->number.padded || before_first) ? before : after;
  }
  if (before_first) return before;
  std::optional<Found> last = last_number(words, choice);
  if (const auto counted = counted_episode(words); last && counted && counted->at < last->at) last = counted;
  if (auto bracketed = bracketed_episode(parts, last, choice)) return bracketed;
  if (auto hash = hash_number(words)) return hash;
  if (!before || before->number.padded || !last) return before ? before : last;
  return before_or_last(words, *before, *last);
}

// --- Title, season and year ---

// The title: the words before the number, without "-" or "S2" at the end (the season is kept apart).
std::string title_of(const std::vector<std::string>& words, std::size_t end, std::optional<int>& season) {
  while (end > 0) {
    const std::string w = upper(words[end - 1]);
    if (w == "-") {
      --end;
    } else if (const auto number =
                   w.size() >= 2 && w[0] == 'S' ? number_in(std::string_view(w).substr(1)) : std::nullopt;
               number && !season) {
      season = number->value;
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

// The season alone in a group: "(S2)", "(Season 2)", "(Saison 2)", "(2nd Season)".
std::optional<int> season_group(std::string_view text) {
  const std::string w = upper(core::trim(text));
  std::string_view digits = w;
  for (const std::string_view word : {"SEASON ", "SAISON ", "S"})
    if (digits.starts_with(word)) {
      digits.remove_prefix(word.size());
      break;
    }
  if (digits.size() == w.size()) {
    if (!digits.ends_with(" SEASON") || digits.size() < 10) return std::nullopt;
    digits.remove_suffix(9);  // "ND SEASON"
  }
  if (digits.size() > 2) return std::nullopt;
  const std::optional<Number> number = number_in(digits);
  return number ? std::optional(number->value) : std::nullopt;
}

// The year alone in a group: "(2019)"; 0 otherwise.
int year_group(std::string_view text) {
  const std::optional<Number> number = number_in(text);
  return number && year(number->value) ? number->value : 0;
}

// The title in brackets, between the release group and the number: "[Group][Title][05]", "[Title][05]".
std::string bracketed_title(const std::vector<Group>& groups, std::size_t number) {
  std::string title;
  for (std::size_t i = number > 1 ? 1 : 0; i < number; ++i) {
    if (season_group(groups[i].text)) continue;
    std::string text = groups[i].text;
    std::ranges::replace(text, '_', ' ');
    if (!title.empty()) title.push_back(' ');
    title += core::trim(text);
  }
  return title;
}

// The film whose title is the words before end.
std::optional<EpisodeName> film_until(const std::vector<std::string>& words, std::size_t end, int year) {
  std::optional<int> season;
  std::string title = title_of(words, end, season);
  if (title.empty()) return std::nullopt;
  return EpisodeName{
      .title = std::move(title), .season = season.value_or(0), .episode = 1, .film = true, .year = year};
}

// The name from this word and this group on, without the release group at its end ("x264-CM8").
std::string rest_of(const NameParts& parts, std::size_t word, std::size_t group) {
  std::string rest;
  while (word < parts.words.size() || group < parts.groups.size()) {
    if (group < parts.groups.size() && parts.groups[group].before <= word) {
      rest += std::format(" [{}]", parts.groups[group++].text);
      continue;
    }
    const std::string& one = parts.words[word++];
    const std::size_t dash =
        word == parts.words.size() && one.size() > 1 ? one.rfind('-') : std::string::npos;
    rest += std::format(" {}", std::string_view(one).substr(0, dash));
  }
  return rest;
}

// A film: no episode number, but a year after at least one title word; the title stops there. It can be the
// year of a series: no extra may follow. In parentheses, only the words of a release may, not "Special Talk".
std::optional<EpisodeName> film_name(const NameParts& parts) {
  const std::vector<std::string>& words = parts.words;
  for (std::size_t g = 0; g < parts.groups.size(); ++g) {
    const std::size_t next = parts.groups[g].before;
    const int written = year_group(parts.groups[g].text);
    if (written == 0 || next == 0) continue;
    if (next < words.size() && (!release_word(words[next]) || digit(words[next].back()))) continue;
    if (extra_after_year(rest_of(parts, next, g + 1))) return std::nullopt;
    return film_until(words, next, written);
  }
  for (std::size_t i = 1; i < words.size(); ++i) {
    const std::optional<Number> number = number_in(words[i]);
    if (!number || words[i].size() != 4 || !year(number->value)) continue;
    const auto after = std::ranges::find_if(parts.groups, [&](const Group& one) { return one.before > i; });
    if (extra_after_year(rest_of(parts, i + 1, static_cast<std::size_t>(after - parts.groups.begin()))))
      return std::nullopt;
    return film_until(words, i, number->value);
  }
  return std::nullopt;
}

struct Reading {
  std::string title;
  std::optional<int> season;
  int year = 0;  // "(2019)", which tells a series from its first version; 0 without one
  Number number;
};

// What joined numbers name, read with this meaning.
struct PairNumbers {
  std::optional<int> season;
  int episode = 0;
  int part = 0;
  int last = 0;
};

std::optional<PairNumbers> numbers_of(const NumberPair& pair, PairMeaning meaning) {
  if (meaning == PairMeaning::SeasonEpisode) {
    if (pair.season && *pair.season != pair.first) return std::nullopt;
    return PairNumbers{.season = pair.first, .episode = pair.second, .part = pair.part, .last = pair.second};
  }
  if (pair.second < pair.first || (meaning == PairMeaning::Range && pair.second == pair.first))
    return std::nullopt;
  return PairNumbers{.season = pair.season,
                     .episode = pair.first,
                     .last = meaning == PairMeaning::Range ? pair.second : pair.first};
}

// The word before "Season" that already says which one: "Final Season", "2nd Season", "2e Saison", "S2
// Season".
bool names_season(std::string_view word) {
  const std::string w = core::ascii_lower(word);
  constexpr auto kRanks = std::to_array<std::string_view>(
      {"final", "last", "first", "second", "third", "fourth", "fifth", "ultime",
       // i18n-ok: words of the file names
       "première", "deuxième", "troisième", "quatrième", "dernière"});
  if (std::ranges::contains(kRanks, w)) return true;
  if (w.size() > 1 && w[0] == 's' && std::ranges::all_of(std::string_view(w).substr(1), digit)) return true;
  const std::size_t end = std::min(w.find_first_not_of("0123456789"), w.size());
  constexpr auto kOrdinals =  // i18n-ok: likewise
      std::to_array<std::string_view>({"st", "nd", "rd", "th", "e", "ère", "ème", "eme"});
  return end > 0 && std::ranges::contains(kOrdinals, std::string_view(w).substr(end));
}

// "Title Season 1-05": the word before joined numbers says what they are, unless the season is named already.
bool season_word(const std::vector<std::string>& words, const Found& found) {
  if (!found.number.pair || found.group || found.at == 0) return false;
  const std::string before = upper(words[found.at - 1]);
  if (before != "SEASON" && before != "SAISON") return false;
  return found.at < 2 || !names_season(words[found.at - 2]);
}

std::optional<Found> find_episode(const NameParts& parts, NumberChoice choice = NumberChoice::Likeliest) {
  const std::optional<Found> marked = marked_episode(parts.words);
  return marked ? marked : bare_episode(parts, choice);
}

// "Season 1", "S01", "Saison 2", "Specials" (season 0): a folder that only says the season, as media
// libraries lay a series out.
std::optional<int> season_folder(const NameParts& folder) {
  std::string name;
  for (const std::string& word : folder.words) name += (name.empty() ? "" : " ") + word;
  const std::string plain = upper_plain(name);
  if (plain == "SPECIALS" || plain == "SPECIAL" || plain == "SPECIAUX") return 0;
  return season_group(name);
}

// The title from the folder (naming_folder), and the season if it says it; no title when neither folder has
// one.
void read_folder(std::string_view folder, Reading& reading) {
  const std::size_t slash = folder.rfind('/');
  NameParts parts = parts_of(slash == std::string_view::npos ? folder : folder.substr(slash + 1));
  if (const std::optional<int> season = season_folder(parts)) {
    if (!reading.season) reading.season = season;
    parts = parts_of(slash == std::string_view::npos ? std::string_view() : folder.substr(0, slash));
    if (season_folder(parts)) return;
  }
  reading.title = title_of(parts.words, parts.words.size(), reading.season);
  for (const Group& group : parts.groups)
    if (const int written = year_group(group.text); written > 0 && group.before > 0) reading.year = written;
}

// The year the folder writes after the same title: "Hunter x Hunter (2011)/Hunter x Hunter - 01".
int folder_year(std::string_view folder, std::string_view title) {
  Reading reading;
  read_folder(folder, reading);
  return core::iequal(reading.title, title) ? reading.year : 0;
}

std::optional<Reading> read_episode(const NameParts& parts, const Found& found, std::string_view folder) {
  Reading reading;
  reading.season = found.season;
  reading.number = found.number;
  const bool spelled = season_word(parts.words, found);
  reading.title = found.group ? bracketed_title(parts.groups, *found.group)
                              : title_of(parts.words, found.at - (spelled ? 1 : 0), reading.season);
  for (const Group& group : parts.groups) {
    if (&group == &parts.groups.front() && group.before == 0) continue;  // the release group
    if (!reading.season) reading.season = season_group(group.text);
    if (const int written = year_group(group.text); written > 0) reading.year = written;
  }
  if (reading.title.empty())
    read_folder(folder, reading);
  else if (reading.year == 0)
    reading.year = folder_year(folder, reading.title);
  if (reading.title.empty()) return std::nullopt;
  if (std::optional<NumberPair>& pair = reading.number.pair) {
    pair->season = reading.season;
    if (spelled) {
      pair->alone = PairMeaning::SeasonEpisode;
      pair->spelled = true;
    }
    std::optional<PairNumbers> numbers = numbers_of(*pair, pair->alone);
    if (!numbers && !pair->spelled) numbers = numbers_of(*pair, PairMeaning::OfTotal);  // "S1 02-02"
    if (!numbers) return std::nullopt;
    reading.season = numbers->season;
    reading.number.value = numbers->episode;
    reading.number.part = numbers->part;
    reading.number.last = numbers->last;
  }
  return reading;
}

std::optional<EpisodePlace> place_of(const NameParts& parts, const std::optional<Found>& found,
                                     std::string_view folder) {
  const std::optional<Reading> read = found ? read_episode(parts, *found, folder) : std::nullopt;
  if (!read) return std::nullopt;
  return EpisodePlace{.series = core::ascii_lower(read->title),
                      .year = read->year,
                      .season = read->season.value_or(1),
                      .episode = read->number.value,
                      .part = read->number.part,
                      .last = read->number.last,
                      .pair = read->number.pair};
}

}  // namespace

std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder) {
  const NameParts parts = parts_of(stem);
  const std::optional<Found> found = find_episode(parts);
  if (!found) return film_name(parts);
  std::optional<Reading> read = read_episode(parts, *found, folder);
  if (!read || read->number.value < 1 || read->number.last > read->number.value || found->special)
    return std::nullopt;
  // "Golgo 13-05": more likely a number of the title than a season.
  if (const auto& pair = read->number.pair; pair && !pair->spelled && read->season.value_or(0) >= 10)
    return std::nullopt;
  return EpisodeName{.title = std::move(read->title),
                     .season = read->season.value_or(0),
                     .episode = read->number.value,
                     .special = read->season == 0,
                     .year = read->year};
}

bool numbers_episode(std::string_view word) {
  if (marked_episode({std::string(word)})) return true;
  const std::optional<Number> number = number_in(word);
  return number && !year(number->value);
}

std::optional<EpisodePlace> episode_place(std::string_view stem, std::string_view folder) {
  const NameParts parts = parts_of(stem);
  return place_of(parts, find_episode(parts), folder);
}

std::optional<EpisodePlace> place_by_picture_number(std::string_view stem, std::string_view folder) {
  const NameParts parts = parts_of(stem);
  std::optional<EpisodePlace> place = place_of(parts, find_episode(parts, NumberChoice::Picture), folder);
  return place && picture_number(place->episode) ? place : std::nullopt;
}

std::optional<EpisodePlace> place_before_title(std::string_view stem, std::string_view folder) {
  const NameParts parts = parts_of(stem);
  const std::optional<Found> likeliest = find_episode(parts);
  const std::optional<Found> before = find_episode(parts, NumberChoice::BeforeTitle);
  if (!likeliest || !before || before->at == likeliest->at) return std::nullopt;
  return place_of(parts, before, folder);
}

std::optional<EpisodePlace> read_as(EpisodePlace place, PairMeaning meaning) {
  if (!place.pair) return place;
  const std::optional<PairNumbers> numbers = numbers_of(*place.pair, meaning);
  if (!numbers) return std::nullopt;
  place.season = numbers->season.value_or(1);
  place.episode = numbers->episode;
  place.part = numbers->part;
  place.last = numbers->last;
  return place;
}

std::string naming_folder(const std::filesystem::path& dir) {
  return std::format("{}/{}", core::to_utf8(dir.parent_path().filename()), core::to_utf8(dir.filename()));
}

std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file) {
  return episode_name(core::to_utf8(file.stem()), naming_folder(file.parent_path()));
}

bool same_series(const EpisodeName& a, const EpisodeName& b) {
  const bool version = a.year == b.year || a.year == 0 || b.year == 0;
  return version && a.season == b.season && core::iequal(a.title, b.title);
}

bool same_series(const std::filesystem::path& a, const std::filesystem::path& b) {
  const std::optional<EpisodeName> first = file_episode_name(a);
  const std::optional<EpisodeName> second = file_episode_name(b);
  return first && second && first->film == second->film && !first->title.empty() &&
         same_series(*first, *second);
}

std::optional<std::filesystem::path> theme_neighbour(const std::filesystem::path& file,
                                                     const std::optional<std::filesystem::path>& next,
                                                     const std::optional<std::filesystem::path>& previous) {
  for (const auto* sibling : {&next, &previous})
    if (*sibling && same_series(file, **sibling)) return *sibling;
  return std::nullopt;
}

std::string series_search(const EpisodeName& name) {
  return name.season > 1 ? std::format("{} Season {}", name.title, name.season) : name.title;
}

}  // namespace kirari::app::play
