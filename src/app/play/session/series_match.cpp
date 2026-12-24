// The candidate a file name means (series_match.h).
#include "app/play/session/series_match.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/session/latin_letters.h"
#include "core/charconv.h"
#include "core/text.h"
#include "core/utf8.h"

namespace kirari::app::play {
namespace {

// --- Words of a title ---

// How the other characters are read; the first range that holds one counts.
struct Reading {
  char32_t first;
  char32_t last;
  std::string_view read;
};
constexpr auto kReadings = std::to_array<Reading>({
    {0xBD, 0xBD, "1/2"},  // "Ranma ½"
    {0xD7, 0xD7, "x"},    // "SPY×FAMILY"
    {0x100, 0x101, "a"},  // the long vowels of a romanization
    {0x112, 0x113, "e"},
    {0x12A, 0x12B, "i"},
    {0x14C, 0x14D, "o"},
    {0x16A, 0x16B, "u"},
    {0x2010, 0x2015, " - "},  // dashes
    {0x2018, 0x2019, ""},     // "Journey’s"
    {0x223C, 0x223C, "~"},    // wave dashes
    {0x301C, 0x301C, "~"},
    {0x2200, 0x2200, "∀"},  // letters among the signs: "∀ Gundam"
    {0x3005, 0x3005, "々"},
    {0x2000, 0x2BFF, " "},  // signs
    {0x3000, 0x303F, " "},
    {0x30FB, 0x30FB, " "},  // the dot between two foreign words
});

// A character as titles are compared: lower case, without accent, width nor typography. "-" and "~" cut a
// subtitle, as ":" does.
std::string plain_character(char32_t c, std::string_view written) {
  if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;  // full width
  if (c < 0x80) return {core::ascii_lower(static_cast<char>(c))};
  if (c >= 0x2160 && c <= 0x2168)
    return std::format(" {}", core::roman_numeral(static_cast<int>(c - 0x215F)));
  for (const Reading& range : kReadings)
    if (c >= range.first && c <= range.last) return std::string(range.read);
  return std::string(latin_letter(c).value_or(written));
}

std::string plain_text(std::string_view title) {
  std::string out;
  for (std::size_t i = 0; i < title.size();) {
    const std::size_t length = core::utf8_sequence_length(title, i);
    if (length > 0)
      out += plain_character(core::utf8_code_point(title.substr(i, length)), title.substr(i, length));
    i += std::max<std::size_t>(length, 1);
  }
  return out;
}

struct Word {
  std::string text;
  bool subtitle = false;  // the first of a subtitle: after ":", " - " or "~"
};

// The words of a title; groups: those in parentheses too.
std::vector<Word> words_of(std::string_view title, bool groups) {
  const std::string text = plain_text(title);
  std::vector<Word> words;
  std::string word;
  bool cut = false;
  bool inside = false;
  const auto close = [&] {
    if (word.empty()) return;
    words.push_back(
        {.text = std::exchange(word, {}), .subtitle = std::exchange(cut, false) && !words.empty()});
  };
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '(' || c == ')') inside = !groups && c == '(';
    const bool letter =
        (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || static_cast<unsigned char>(c) >= 0x80;
    if (letter && !inside) word.push_back(c);
    if (letter || c == '\'') continue;
    close();
    const bool spaced = i == 0 || i + 1 == text.size() || text[i - 1] == ' ' || text[i + 1] == ' ';
    if (c == ':' || c == '~' || (c == '-' && spaced)) cut = true;
  }
  close();
  return words;
}

// The words as one text, the spellings of a romanization made one: "wo" or "o", "ou" or "o". Without "and",
// which a name writes for the "&" of a title or leaves out.
std::string key_of(std::span<const Word> words) {
  std::string key;
  for (const Word& word : words)
    if (word.text != "and") key += word.text == "wo" ? "o" : word.text;
  for (const std::string_view vowels : {"ou", "oo", "uu"})
    for (std::size_t at = key.find(vowels); at != std::string::npos; at = key.find(vowels, at))
      key.erase(at + 1, 1);
  return key;
}

// --- The season and the year a title says ---

struct Season {
  int number = 0;  // 0: not said
  std::size_t at = 0;
  std::size_t words = 0;
  // Otherwise a digit alone at the end, which can be the title's: "Oshi no Ko 2", but "Kaijuu 8".
  bool sure = true;
  bool range = false;  // the end of "2-3", which can count something else: the stages of a race
};

bool season_word(const Word& word) {
  return word.text == "season" || word.text == "saison";
}

// "2nd", "3rd".
std::optional<int> ordinal(std::string_view word) {
  constexpr std::array<std::string_view, 4> kEnds{"st", "nd", "rd", "th"};
  if (word.size() < 3 || !std::ranges::contains(kEnds, word.substr(word.size() - 2))) return std::nullopt;
  return core::parse_int(word.substr(0, word.size() - 2));
}

// "Hunter x Hunter OVA 2", "Kaiju No. 8": the digit counts something else than the seasons.
bool counts_otherwise(std::string_view word) {
  constexpr std::array<std::string_view, 7> kCounted{"part", "cour", "ova", "movie", "special", "no", "vol"};
  return std::ranges::contains(kCounted, word);
}

// The title ends with a range of digits, "2-3", that "Seasons" does not say to be one of seasons.
bool closes_range(std::span<const Word> words) {
  const std::size_t count = words.size();
  if (count < 2 || words[count - 2].text.size() != 1 || words[count - 1].text.size() != 1) return false;
  const char from = words[count - 2].text[0];
  return from >= '0' && from < words[count - 1].text[0] && (count < 3 || words[count - 3].text != "seasons");
}

Season season_of(std::span<const Word> words) {
  for (std::size_t i = 1; i < words.size(); ++i) {
    const std::string_view word = words[i].text;
    const bool last = i + 1 == words.size();
    if (!last && season_word(words[i]))
      if (const auto n = core::parse_int(words[i + 1].text)) return {.number = *n, .at = i, .words = 2};
    if (!last && season_word(words[i + 1]))
      if (const auto n = ordinal(word)) return {.number = *n, .at = i, .words = 2};
    if (word.size() > 1 && word.size() < 4 && word.starts_with('s'))
      if (const auto n = core::parse_int(word.substr(1))) return {.number = *n, .at = i, .words = 1};
    for (int n = 2; n < 10; ++n)
      if (word.size() > 1 && word == core::roman_numeral(n)) return {.number = n, .at = i, .words = 1};
    if (last && word.size() == 1 && word[0] >= '2' && word[0] <= '9' &&
        !counts_otherwise(words[i - 1].text)) {
      // "ภาค" is a season, in the language where alone AniList often says one.
      const std::size_t before = i > 1 && words[i - 1].text.starts_with("ภาค") ? 1 : 0;
      return {.number = word[0] - '0',
              .at = i - before,
              .words = 1 + before,
              .sure = false,
              .range = closes_range(words)};
    }
  }
  return {};
}

// "Part 2", "Cour 2": the episodes after those of the series.
bool later_part(std::span<const Word> words) {
  for (std::size_t i = 0; i + 1 < words.size(); ++i)
    if (words[i].text == "part" || words[i].text == "cour")
      if (const auto n = core::parse_int(words[i + 1].text); n && *n > 1) return true;
  return false;
}

// A year alone at the end: "Dororo 2019".
int closing_year(std::span<const Word> words) {
  if (words.size() < 2 || words.back().text.size() != 4) return 0;
  const int year = core::parse_int(words.back().text).value_or(0);
  return year >= 1950 && year < 2100 ? year : 0;
}

// --- The name against a candidate ---

// What of a title is the name's, the surest first.
enum class Likeness : std::uint8_t {
  Whole,
  WithoutGroups,  // "Fruits Basket (2019)"
  AroundSeason,   // "Solo Leveling Season 2 -Arise from the Shadow-", but "Solo Leveling: Arise from the
                  // Shadow"
  BeforeSeason,   // "Fruits Basket: 2nd Season"
  Head,           // "Frieren: Beyond Journey's End"
};

struct TitleRead {
  std::string whole;
  std::vector<Word> words;  // without those in parentheses
  Season season;
};

TitleRead read_title(std::string_view title) {
  TitleRead read{.whole = key_of(words_of(title, true)), .words = words_of(title, false)};
  read.season = season_of(read.words);
  return read;
}

std::optional<Likeness> likeness(const TitleRead& title, const std::string& key) {
  const std::span<const Word> words = title.words;
  if (title.whole == key) return Likeness::Whole;
  if (key_of(words) == key) return Likeness::WithoutGroups;
  const Season& season = title.season;
  const std::size_t end = season.number > 0 ? season.at : words.size();
  if (season.number > 0) {
    const std::span<const Word> after = words.subspan(end + season.words);
    if (key_of(words.first(end)) == key) return after.empty() ? Likeness::BeforeSeason : Likeness::Head;
    std::vector<Word> around(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(end));
    around.insert(around.end(), after.begin(), after.end());
    if (!after.empty() && key_of(around) == key) return Likeness::AroundSeason;
  }
  for (std::size_t i = 1; i < end; ++i)
    if (words[i].subtitle && key_of(words.first(i)) == key) return Likeness::Head;
  return std::nullopt;
}

// A way of reading the name.
struct Wanted {
  std::string key;
  int season = 0;  // 0 and 1 are the first one
  int year = 0;
  bool season_guessed = false;  // "Overlord 2": worth something only for a series that says this season
};

std::vector<Wanted> readings(const EpisodeName& name) {
  const std::vector<Word> words = words_of(name.title, true);
  std::vector<Wanted> out{{.key = key_of(words), .season = name.season, .year = name.year}};
  const std::span<const Word> all = words;
  if (const int year = closing_year(all); year > 0 && name.year == 0)
    out.push_back({.key = key_of(all.first(all.size() - 1)), .season = name.season, .year = year});
  if (const Season season = season_of(all); season.number > 1 && name.season <= 1)
    out.push_back({.key = key_of(all.first(season.at)),
                   .season = season.number,
                   .year = name.year,
                   .season_guessed = true});
  return out;
}

// A candidate and its titles read, the synonyms last.
struct Candidate {
  const SeriesCandidate* from = nullptr;
  std::vector<TitleRead> titles;
};

std::vector<Candidate> read_candidates(std::span<const SeriesCandidate> candidates) {
  std::vector<Candidate> out;
  for (const SeriesCandidate& one : candidates) {
    if (one.adult) continue;
    Candidate read{.from = &one, .titles = {}};
    for (const std::vector<std::string>* list : {&one.titles, &one.synonyms})
      for (const std::string& title : *list) read.titles.push_back(read_title(title));
    out.push_back(std::move(read));
  }
  return out;
}

enum class SeasonFit : std::uint8_t {
  Found,    // said right after the name, or the name says none
  Likely,   // said of a longer title: "Code Geass: Hangyaku no Lelouch 2nd Season" for "Code Geass"
  Missing,  // the right title, of an unknown season
};

// How well a candidate answers a reading: the smaller, the better.
struct Fit {
  SeasonFit season = SeasonFit::Found;
  int years = 0;
  Likeness likeness = Likeness::Head;
  bool later_part = false;
  bool synonym = false;
  // Of a title the name only begins:
  bool extra = false;  // one episode, for a numbered name: "Demon Slayer - 01"
  int since = 0;       // the year, when the name says neither one nor a season
  auto operator<=>(const Fit&) const = default;
};

bool exact(Likeness likeness) {
  return likeness <= Likeness::WithoutGroups;
}

// How far the candidate is from the year of the name, which is the one of the series' first season; nothing
// for another version. One year of play: databases do not date a winter series alike.
std::optional<int> years_apart(const AniListSeries& series, const Wanted& wanted) {
  if (wanted.year == 0) return 0;
  if (series.year == 0) return 1;
  const int years = series.year - wanted.year;
  if (wanted.season > 1 ? years < 0 : std::abs(years) > 1) return std::nullopt;
  return std::abs(years);
}

// One of the titles is the name, whole.
bool named(std::span<const TitleRead> titles, const std::string& key) {
  return std::ranges::any_of(
      titles, [&](const TitleRead& title) { return title.whole == key || key_of(title.words) == key; });
}

std::span<const TitleRead> own_titles(const Candidate& candidate) {
  return std::span(candidate.titles).first(candidate.from->titles.size());
}

// A title of both begins with the same word.
bool same_franchise(const Candidate& one, const Candidate& other) {
  const auto first = [](const TitleRead& title) {
    return title.words.empty() ? std::string_view() : std::string_view(title.words.front().text);
  };
  return std::ranges::any_of(own_titles(one), [&](const TitleRead& title) {
    return !first(title).empty() && std::ranges::contains(own_titles(other), first(title), first);
  });
}

// Without the series that have the name among their synonyms only, when it begins the title of another
// franchise: "Demon Slayer" is a synonym of "Onigiri" and begins "Demon Slayer: Kimetsu no Yaiba". Within a
// franchise the synonym can be the right one: "Higurashi: When They Cry", which begins the titles of the
// sequels only. The year of the name, when it says one, tells them apart.
std::vector<Candidate> without_borrowers(std::vector<Candidate> candidates, const EpisodeName& name,
                                         const Wanted& wanted) {
  if (wanted.year > 0) return candidates;
  const auto titled = [&](const Candidate& one) {
    return std::ranges::any_of(own_titles(one), [&](const TitleRead& title) {
      return title.season.number <= 1 && likeness(title, wanted.key);
    });
  };
  std::vector<Candidate> owners;
  std::ranges::copy_if(candidates, std::back_inserter(owners), [&](const Candidate& one) {
    const AniListSeries& series = one.from->series;
    // A film does not take a numbered name from a series.
    return titled(one) && episodes_agree(series, name, wanted.season) && (name.film || series.episodes != 1);
  });
  std::erase_if(candidates, [&](const Candidate& one) {
    return !titled(one) && named(one.titles, wanted.key) &&
           std::ranges::any_of(owners, [&](const Candidate& owner) { return !same_franchise(one, owner); });
  });
  return candidates;
}

// All the titles of the series whose title is the name, whole; empty when there is none. A season said of a
// longer title is then the one of another series: "Tokyo Ghoul:re 2" for "Tokyo Ghoul", "Pretty Guardian
// Sailor Moon Crystal: Seasons 1-2" for "Sailor Moon", but not "Re:ZERO -Starting Life in Another World-
// Season 2" for "Re:Zero", whose title is that one too. Said only of titles that have nothing of these, it
// can be the right one, in a language the series has no title in.
std::vector<std::string> titles_of(std::span<const Candidate> candidates, const std::string& key) {
  std::vector<std::string> out;
  for (const Candidate& one : candidates) {
    if (!named(one.titles, key)) continue;
    out.push_back(key);
    for (const TitleRead& title : one.titles)
      if (std::string read = key_of(title.words); !read.empty()) out.push_back(std::move(read));
  }
  return out;
}

SeasonFit season_fit(std::span<const TitleRead> titles, const Wanted& wanted,
                     const std::vector<std::string>& own) {
  if (wanted.season <= 1) return SeasonFit::Found;
  // The series of that name may hold one of its titles inside a longer one; a remake or a spin-off that does
  // is another series.
  const bool itself = named(titles, wanted.key);
  bool said = false;
  bool another = false;
  for (const TitleRead& title : titles) {
    if (title.season.number != wanted.season) continue;
    const std::string of = key_of(std::span(title.words).first(title.season.at));
    if (of == wanted.key || std::ranges::contains(own, of)) return SeasonFit::Found;
    said = said || !title.season.range;
    another = another || std::ranges::any_of(own, [&](const std::string& o) {
                return itself ? of.starts_with(o) : of.contains(o);
              });
  }
  return said && !another ? SeasonFit::Likely : SeasonFit::Missing;
}

// Without the season or the year of the name, only the very title tells the series: "Digimon Tamers" is one
// of several named "Digimon". So it does for a film in episodes that AniList does not call one ("The
// Animatrix"): "Attack on Titan OVA" is not "Attack on Titan (2013) [Interview]".
bool needs_very_title(const AniListSeries& series, const EpisodeName& name, const Wanted& wanted,
                      SeasonFit season) {
  return season == SeasonFit::Missing || (wanted.year > 0 && series.year == 0) ||
         (name.film && series.episodes > 1 && series.format != "MOVIE");
}

// A film, a special or an OVA of one episode, which AniList can put before its series ("Honzuki no
// Gekokujou"). Not a series it puts first: the first stage of "Steel Ball Run" is one of one episode.
bool is_extra(const AniListSeries& series, bool first) {
  return series.episodes == 1 && !(first && (series.format == "ONA" || series.format.starts_with("TV")));
}

// Several series can have a title the name begins, and nothing in it tells them apart. Without a season nor a
// year, it is the first of them: "Code Geass" is "Code Geass: Lelouch of the Rebellion" (2006), whatever
// AniList puts first ("Code Geass: Rozé of the Recapture", 2024).
void rank_heads(Fit& one, const AniListSeries& series, const EpisodeName& name, const Wanted& wanted,
                bool first) {
  if (one.likeness != Likeness::Head || name.film) return;
  one.extra = is_extra(series, first);
  if (wanted.season <= 1 && wanted.year == 0)
    one.since = series.year > 0 ? series.year : std::numeric_limits<int>::max();
}

// first: AniList puts the candidate before the others.
std::optional<Fit> fit(const Candidate& candidate, const EpisodeName& name, const Wanted& wanted,
                       const std::vector<std::string>& own, bool first) {
  const AniListSeries& series = candidate.from->series;
  const std::vector<TitleRead>& titles = candidate.titles;
  const std::optional<int> years = years_apart(series, wanted);
  if (!years || wanted.key.empty() || !episodes_agree(series, name, wanted.season)) return std::nullopt;
  const bool later = wanted.season > 1;
  const SeasonFit season = season_fit(titles, wanted, own);
  const bool found = later && season != SeasonFit::Missing;
  // Its titles say another season, and none the first one.
  const bool opening = std::ranges::contains(titles, 1, [](const TitleRead& t) { return t.season.number; });
  const bool other = !found && !opening && std::ranges::any_of(titles, [](const TitleRead& t) {
    return t.season.number > 1 && t.season.sure;
  });
  const bool exact_only = needs_very_title(series, name, wanted, season);
  std::optional<Fit> best;
  for (std::size_t i = 0; i < titles.size(); ++i) {
    const std::optional<Likeness> like = likeness(titles[i], wanted.key);
    if (!like || (exact_only && !exact(*like))) continue;
    const bool synonym = i >= candidate.from->titles.size();
    const bool whole = *like <= Likeness::AroundSeason;
    // "Overlord II", "The Final Season" asked for as such: the title of the file says the season itself.
    const bool named = !later && whole && (!synonym || titles[i].season.number > 0);
    if (!found && !named && (other || (!whole && titles[i].season.number > 1))) continue;
    Fit one{.season = season,
            .years = *years,
            .likeness = *like,
            .later_part = later_part(titles[i].words),
            .synonym = synonym};
    rank_heads(one, series, name, wanted, first);
    if (!best || one < *best) best = one;
  }
  return best;
}

// The name is the first words of the title of a first season.
bool begins(const TitleRead& title, const std::string& key) {
  if (title.season.number > 1) return false;
  std::vector<Word> words;
  return std::ranges::any_of(title.words, [&](const Word& word) {
    words.push_back(word);
    return key_of(words) == key;
  });
}

// "Captain Harlock" begins "Captain Harlock: Arcadia of my Youth - Endless Orbit SSX", and is the short name
// of "Captain Harlock Space Pirate", where nothing cuts it. For a name that says neither a season nor a year,
// that series is the right one when AniList puts it first, and what a subtitle gives is its sequel, or a
// special of one episode: "Tales of Zestiria: Doushi no Yoake" for "Tales of Zestiria the X".
bool short_name_of(const Candidate& first, const Candidate& chosen, const EpisodeName& name,
                   const Wanted& wanted) {
  const AniListSeries& series = first.from->series;
  const AniListSeries& other = chosen.from->series;
  if (name.film || wanted.season > 1 || wanted.year > 0) return false;
  if (series.episodes == 1 || series.format == "SPECIAL") return false;
  if (other.episodes != 1 && (series.year == 0 || series.year >= other.year)) return false;
  return episodes_agree(series, name, wanted.season) &&
         std::ranges::any_of(own_titles(first),
                             [&](const TitleRead& title) { return begins(title, wanted.key); });
}

}  // namespace

bool episodes_agree(const AniListSeries& series, const EpisodeName& name, int season) {
  if (series.episodes == 0) return true;  // not known
  if (name.film)
    return can_be_film(series.episodes) && !(series.episodes > 1 && series.format.starts_with("TV"));
  return series.episodes > 1 || (name.episode == 1 && season <= 1);
}

std::optional<SeriesMatch> match_series(const EpisodeName& name,
                                        std::span<const SeriesCandidate> candidates) {
  const std::vector<Candidate> all = read_candidates(candidates);
  for (const Wanted& wanted : readings(name)) {
    const std::vector<Candidate> read = without_borrowers(all, name, wanted);
    const std::vector<std::string> own = titles_of(read, wanted.key);
    const Candidate* chosen = nullptr;
    std::optional<Fit> best;
    for (const Candidate& candidate : read) {
      const std::optional<Fit> one = fit(candidate, name, wanted, own, &candidate == &read.front());
      if (!one || (wanted.season_guessed && one->season != SeasonFit::Found) || (best && *best <= *one))
        continue;
      best = one;
      chosen = &candidate;
    }
    if (!chosen || !best) continue;
    if (best->likeness == Likeness::Head && short_name_of(read.front(), *chosen, name, wanted))
      chosen = &read.front();
    const AniListSeries& series = chosen->from->series;
    return SeriesMatch{.series = series,
                       .season_found = best->season != SeasonFit::Missing,
                       .sure = best->season != SeasonFit::Likely && (wanted.year == 0 || series.year != 0)};
  }
  return std::nullopt;
}

std::string story_title(std::string_view title) {
  const std::vector<Word> words = words_of(title, false);
  const Season season = season_of(words);
  std::size_t end = season.number > 0 ? season.at : words.size();
  for (std::size_t i = 1; i < end; ++i) {
    const bool rank = season_word(words[i]);               // "Second Season", "Final Season"
    const bool ordered = words[i].text.starts_with("第");  // "第二季", "第2期"
    if (words[i].subtitle || ordered ||
        later_part(std::span(words).subspan(i, std::min<std::size_t>(2, end - i))))
      end = i;
    else if (rank && i > 1)
      end = i - 1;
  }
  std::string out;
  for (std::size_t i = 0; i < end; ++i) {
    const std::string word = key_of(std::span(words).subspan(i, 1));
    if (!out.empty() && !word.empty()) out.push_back(' ');
    out += word;
  }
  return out;
}

}  // namespace kirari::app::play
