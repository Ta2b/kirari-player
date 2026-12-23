// The neighbouring episode in the folder; the contract is in episodes.h. This file adds the reading of names:
// episode number, extras (NCOP, PV, menu) and version ("01v2").
#include "app/play/session/episodes.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "app/play/session/episode_name.h"
#include "app/play/session/folder_scan.h"
#include "app/play/system/default_player.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Words of the name: number, extra, version ---

namespace {

bool digit(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

char folded(char c) {
  return core::ascii_lower(c);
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

// The extra's word alone in a bracket ("[Menu]", "[PV01]"): not a word of the title, wherever the number is.
bool bracketed_extra(std::string_view stem) {
  for (std::size_t open = stem.find('['); open != std::string_view::npos; open = stem.find('[', open + 1)) {
    const std::vector<std::string> words = words_of(stem.substr(open + 1, stem.find(']', open) - open - 1));
    if (words.size() == 1 && extra_word(words[0])) return true;
  }
  return false;
}

// An extra and not an episode: textless theme (NCOP, NCED), trailer, commercial, menu. NCOP, NCED and
// CREDITLESS say so everywhere. The other words are also title words ("Soma - 05 - The Menu"): they only
// count if no episode number precedes them.
bool extra(std::string_view stem) {
  if (bracketed_extra(stem)) return true;
  const std::vector<std::string> words = words_of(stem);
  bool numbered = false;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string& w = words[i];
    if (w.starts_with("NCOP") || w.starts_with("NCED") || w == "CREDITLESS") return true;
    if (!numbered &&
        (extra_word(w) || textless_theme(std::span(words).subspan(i)) || numbered_extra(words, i)))
      return true;
    numbered = numbered || episode_number(words, i);
  }
  return false;
}

// The trailing groups of a release name ("[1080p][A1B2C3D4]", "(BD 1080p)") after the episode number: they
// change from one version to the next (the CRC always does) and are left out of the key. Kept when no number
// comes before them, or when one of them is the number itself ("Show 2 [05][1080p]").
std::string without_trailing_groups(std::string key) {
  std::size_t end = key.size();
  bool number_group = false;
  while (true) {
    while (end > 0 && key[end - 1] == ' ') --end;
    if (end == 0 || (key[end - 1] != ']' && key[end - 1] != ')')) break;
    const char open = key[end - 1] == ']' ? '[' : '(';
    const std::size_t from = key.rfind(open, end - 1);
    if (from == std::string::npos) break;
    const std::string_view inside(key.data() + from + 1, end - from - 2);
    number_group = number_group || (!inside.empty() && std::ranges::all_of(inside, digit));
    end = from;
  }
  if (end == key.size() || number_group || end == 0 || !digit(key[end - 1])) return key;
  key.resize(end);
  return key;
}

// The name without its version ("01v2" gives "01") and the version (1 without a mark): two versions of the
// same episode are not played one after the other.
std::pair<std::string, int> without_version(std::string_view stem) {
  constexpr int kMaxVersion = 9999;  // whatever its number of digits
  std::string key;
  int version = 1;
  for (std::size_t i = 0; i < stem.size(); ++i) {
    const bool after_digit = i > 0 && digit(stem[i - 1]);
    if (after_digit && folded(stem[i]) == 'v' && i + 1 < stem.size() && digit(stem[i + 1])) {
      std::size_t end = i + 1;
      int value = 0;
      while (end < stem.size() && digit(stem[end]))
        value = std::min((value * 10) + (stem[end++] - '0'), kMaxVersion);
      if (end == stem.size() || std::isalnum(static_cast<unsigned char>(stem[end])) == 0) {
        version = value;
        i = end - 1;
        continue;
      }
    }
    key.push_back(stem[i]);
  }
  return {without_trailing_groups(std::move(key)), version};
}

}  // namespace

// --- Natural order ---

namespace {

// The digit that starts at `i` (ASCII, or full width U+FF10 to U+FF19 of Japanese names, EF BC 90..99 in
// UTF-8) and its length in bytes, or -1.
int digit_at(std::string_view s, std::size_t i, std::size_t& length) {
  if (digit(s[i])) {
    length = 1;
    return s[i] - '0';
  }
  if (i + 2 < s.size() && static_cast<unsigned char>(s[i]) == 0xEF &&
      static_cast<unsigned char>(s[i + 1]) == 0xBC) {
    const auto third = static_cast<unsigned char>(s[i + 2]);
    if (third >= 0x90 && third <= 0x99) {
      length = 3;
      return third - 0x90;
    }
  }
  return -1;
}

// The digits that start at `i`, without leading zeros; `i` moves past them.
std::string number_at(std::string_view s, std::size_t& i) {
  std::string value;
  std::size_t length = 0;
  for (int d = digit_at(s, i, length); d >= 0; d = i < s.size() ? digit_at(s, i, length) : -1) {
    if (!value.empty() || d != 0) value.push_back(static_cast<char>('0' + d));  // leading zeros do not count
    i += length;
  }
  return value;
}

}  // namespace

int natural_compare(std::string_view a, std::string_view b) {
  std::size_t i = 0;
  std::size_t j = 0;
  std::size_t length = 0;
  // A full-width digit stands where the ASCII one does before another character too: at the place of its
  // first byte, "1" < "２" < "(3)" < "1" would go round.
  const auto key = [](int digit, char c) { return digit >= 0 ? static_cast<char>('0' + digit) : folded(c); };
  while (i < a.size() && j < b.size()) {
    const int digit_a = digit_at(a, i, length);
    const int digit_b = digit_at(b, j, length);
    if (digit_a >= 0 && digit_b >= 0) {
      const std::string na = number_at(a, i);
      const std::string nb = number_at(b, j);
      if (na.size() != nb.size()) return na.size() < nb.size() ? -1 : 1;
      if (const int order = na.compare(nb); order != 0) return order < 0 ? -1 : 1;
      continue;
    }
    const char key_a = key(digit_a, a[i]);
    const char key_b = key(digit_b, b[j]);
    if (key_a != key_b) return key_a < key_b ? -1 : 1;
    ++i;
    ++j;
  }
  if (i < a.size()) return 1;
  if (j < b.size()) return -1;
  return 0;
}

// --- Neighbouring episode ---

namespace {

struct Video {
  std::filesystem::path path;
  std::string key;  // the name without extension or version: "12" before "12.5"
  int version = 1;
  // The episode read in the name (episode_name.h): a folder that mixes release groups ("[A] Show - 01",
  // "[B] Show - 02", "Show S01E03") follows the episodes, not the groups' names.
  std::optional<EpisodePlace> place;
  std::optional<EpisodePlace> by_picture;  // the same, by a number like a height or a codec ("Conan 2 264")
  std::optional<EpisodePlace> by_title;  // the same, by the number before the episode's title ("12 - Jazz 1")
  std::string group;  // "[A]": the release group, preferred among the copies of the next episode
};

// The release group in brackets at the head of the name, in lower case; empty without one.
std::string group_of(std::string_view stem) {
  if (!stem.starts_with('[')) return {};
  const std::size_t end = stem.find(']');
  return end == std::string_view::npos ? std::string() : core::ascii_lower(stem.substr(0, end + 1));
}

// What plays one after the other: the episodes, the specials of season 0 and the extras are three lists, and
// nothing goes from one to another by itself.
enum class Shelf : std::uint8_t { Episodes, Specials, Extras };

Shelf shelf_of(std::string_view stem, const std::optional<EpisodePlace>& place) {
  if (extra(stem)) return Shelf::Extras;
  return place && place->season == 0 ? Shelf::Specials : Shelf::Episodes;
}

// The order of the folder: by series, season, episode when the name reads, by natural name otherwise (a
// title read sorts among the names). A total order, whatever the mix: each field compares on its own.
bool before(const Video& a, const Video& b) {
  const std::string_view series_a = a.place ? std::string_view(a.place->series) : std::string_view(a.key);
  const std::string_view series_b = b.place ? std::string_view(b.place->series) : std::string_view(b.key);
  if (const int order = natural_compare(series_a, series_b); order != 0) return order < 0;
  const auto rank = [](const Video& v) {
    return v.place
               ? std::tuple(v.place->year, v.place->season, v.place->episode, v.place->part, v.place->last)
               : std::tuple(0, 0, 0, 0, 0);
  };
  if (rank(a) != rank(b)) return rank(a) < rank(b);
  if (const int order = natural_compare(a.key, b.key); order != 0) return order < 0;
  return a.version > b.version;  // the highest version first
}

// Two copies of one episode (another version, another group), or a file that holds the other's episode
// ("01-02" and "02"): neither is the other's neighbour.
bool same_episode(const Video& a, const Video& b) {
  if (!a.place || !b.place) return a.key == b.key;
  const EpisodePlace& p = *a.place;
  const EpisodePlace& q = *b.place;
  if (p.series != q.series || p.year != q.year || p.season != q.season) return false;
  const auto first = [](const EpisodePlace& place) { return std::pair(place.episode, place.part); };
  const auto last = [&](const EpisodePlace& place) {
    return place.last > place.episode ? std::pair(place.last, 0) : first(place);
  };
  return first(p) <= last(q) && first(q) <= last(p);
}

// The year of a series that only some names of the folder write ("Show (2019) - 01", "Show - 02"): theirs
// too, unless the folder holds two versions of the series.
void share_years(std::vector<Video>& videos) {
  std::map<std::string, int, std::less<>> years;  // 0: two of them
  for (const Video& video : videos) {
    if (!video.place || video.place->year == 0) continue;
    const auto [year, first] = years.try_emplace(video.place->series, video.place->year);
    if (!first && year->second != video.place->year) year->second = 0;
  }
  for (Video& video : videos) {
    if (!video.place || video.place->year != 0) continue;
    if (const auto year = years.find(video.place->series); year != years.end())
      video.place->year = year->second;
  }
}

// "Conan 2 264" beside "Conan 2 263": the number that could be the codec is the episode, since the folder
// holds the series that the name then gives. Beside "Show 106 720", "Show 105 720" stays episode 105.
void share_picture_numbers(std::vector<Video>& videos) {
  std::set<std::pair<std::string, int>> series;
  for (const Video& video : videos)
    if (video.place) series.emplace(video.place->series, video.place->season);
  for (Video& video : videos)
    if (video.by_picture && series.contains({video.by_picture->series, video.by_picture->season}))
      video.place = video.by_picture;
}

// "12 - Jupiter Jazz 1" beside "11 - Toys in the Attic" and "13 - Jupiter Jazz 2": the numbers before the
// titles follow each other, they are the episodes. The same one before several numbers is the title's: "86 -
// Eighty Six 10", "86 - Eighty Six 11".
void share_title_numbers(std::vector<Video>& videos) {
  struct Series {
    std::set<int> held;                        // the episodes read without a doubt
    std::map<int, EpisodePlace> before_title;  // and the others, with what the name alone says
    bool distinct = true;
  };
  std::map<std::pair<std::string, int>, Series> all;
  for (const Video& video : videos) {
    if (!video.place) continue;
    const EpisodePlace& place = video.by_title ? *video.by_title : *video.place;
    Series& series = all[{place.series, place.season}];
    if (!video.by_title) {
      series.held.insert(place.episode);
      continue;
    }
    const auto [other, first] = series.before_title.try_emplace(place.episode, *video.place);
    series.distinct = series.distinct && (first || other->second == *video.place);
  }
  for (Video& video : videos) {
    if (!video.place || !video.by_title) continue;
    const Series& series = all[{video.by_title->series, video.by_title->season}];
    const auto known = [&](int episode) {
      return series.held.contains(episode) || series.before_title.contains(episode);
    };
    const int episode = video.by_title->episode;
    if (series.distinct && !series.held.contains(episode) && (known(episode - 1) || known(episode + 1)))
      video.place = video.by_title;
  }
}

// What the joined numbers of one series mean, from all of them. The files of several episodes never share
// one: "01-02" then "01-03" are a season and its episodes, unless all end on the same number, the total.
PairMeaning meaning_of(const std::set<NumberPair>& pairs) {
  if (std::ranges::any_of(pairs, &NumberPair::spelled)) return PairMeaning::SeasonEpisode;
  int covered = -1;
  const bool apart = std::ranges::all_of(pairs, [&](const NumberPair& pair) {
    const bool after = pair.first > covered && pair.second > pair.first;
    covered = pair.second;
    return after;
  });
  if (apart) return PairMeaning::Range;
  const bool same_end = std::ranges::all_of(
      pairs, [&](const NumberPair& pair) { return pair.second == pairs.begin()->second && pair.part == 0; });
  return same_end ? PairMeaning::OfTotal : PairMeaning::SeasonEpisode;
}

// The joined numbers ("1-05") read again in the light of the folder, series by series, a season written
// beside them apart. A name alone in its series keeps its own reading.
void share_pairs(std::vector<Video>& videos) {
  struct Series {
    std::set<NumberPair> pairs;
    std::vector<std::optional<EpisodePlace>*> places;
  };
  std::map<std::pair<std::string, std::optional<int>>, Series> all;
  for (Video& video : videos) {
    if (!video.place || !video.place->pair) continue;
    Series& series = all[{video.place->series, video.place->pair->season}];
    series.pairs.insert(*video.place->pair);
    series.places.push_back(&video.place);
  }
  for (const auto& [name, series] : all) {
    if (series.pairs.size() < 2) continue;
    const PairMeaning meaning = meaning_of(series.pairs);
    for (std::optional<EpisodePlace>* place : series.places)
      if (*place) *place = read_as(**place, meaning);
  }
}

// The videos of one shelf of the folder, in the folder's order; nothing past the scan cap or if the folder
// does not read.
std::optional<std::vector<Video>> folder_videos(const std::filesystem::path& dir, Shelf shelf) {
  const std::string folder = naming_folder(dir);
  std::vector<Video> videos;
  std::error_code error;
  std::size_t scanned = 0;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    // Cap on reading a folder (network share), the extension before any stat. A cut walk would sort a partial
    // list and name a wrong neighbour: no neighbour instead.
    if (++scanned > kMaxScannedEntries) return std::nullopt;
    std::string extension = core::to_utf8(it->path().extension());
    std::ranges::transform(extension, extension.begin(), folded);
    if (std::ranges::find(video_extensions(), extension) == video_extensions().end()) continue;
    // "._Show - 02.mkv": the AppleDouble metadata a Mac leaves on a removable drive, not a video.
    if (core::to_utf8(it->path().filename()).starts_with("._")) continue;
    if (!it->is_regular_file(error)) continue;  // a broken link is not a file: skipped
    const std::string stem = core::to_utf8(it->path().stem());
    std::optional<EpisodePlace> place = episode_place(stem, folder);
    if (shelf_of(stem, place) != shelf) continue;
    auto [key, version] = without_version(stem);
    const bool episodes = shelf != Shelf::Extras;
    videos.push_back({.path = it->path(),
                      .key = std::move(key),
                      .version = version,
                      .place = episodes ? std::move(place) : std::nullopt,
                      .by_picture = episodes ? place_by_picture_number(stem, folder) : std::nullopt,
                      .by_title = episodes ? place_before_title(stem, folder) : std::nullopt,
                      .group = group_of(stem)});
  }
  if (error) return std::nullopt;
  share_picture_numbers(videos);
  share_title_numbers(videos);
  share_pairs(videos);
  share_years(videos);
  std::ranges::sort(videos, before);
  return videos;
}

// Among the readable copies of one episode, the one of the current release group, otherwise
// the first (the highest version).
std::optional<std::filesystem::path> pick(std::span<const Video> copies, const std::string& group) {
  std::optional<std::filesystem::path> chosen;
  for (const Video& copy : copies) {
    if (!std::ifstream(copy.path, std::ios::binary).good()) continue;
    if (copy.group == group) return copy.path;
    if (!chosen) chosen = copy.path;
  }
  return chosen;
}

// The neighbouring episode of videos[here] (another copy of this one is not one).
std::optional<std::filesystem::path> neighbour(std::span<const Video> videos, std::size_t here,
                                               int direction) {
  const Video& current = videos[here];
  if (direction > 0) {
    std::size_t first = here;
    while (first < videos.size() && same_episode(videos[first], current)) ++first;
    while (first < videos.size()) {
      std::size_t last = first;
      while (last < videos.size() && same_episode(videos[last], videos[first])) ++last;
      if (auto chosen = pick(videos.subspan(first, last - first), current.group)) return chosen;
      first = last;
    }
    return std::nullopt;
  }
  std::size_t last = here;
  while (last > 0 && same_episode(videos[last - 1], current)) --last;
  while (last > 0) {
    std::size_t first = last - 1;
    while (first > 0 && same_episode(videos[first - 1], videos[last - 1])) --first;
    if (auto chosen = pick(videos.subspan(first, last - first), current.group)) return chosen;
    last = first;
  }
  return std::nullopt;
}

// The shelf a video stands on, and its place there.
struct Place {
  std::vector<Video> videos;
  std::size_t here = 0;
};

std::optional<Place> place_of(const std::filesystem::path& current) {
  std::filesystem::path dir = current.parent_path();
  if (dir.empty()) dir = ".";
  const std::string stem = core::to_utf8(current.stem());
  const Shelf shelf = shelf_of(stem, episode_place(stem, naming_folder(dir)));
  std::optional<std::vector<Video>> videos = folder_videos(dir, shelf);
  if (!videos) return std::nullopt;
  auto here =
      std::ranges::find_if(*videos, [&](const Video& v) { return v.path.filename() == current.filename(); });
  // Opened under another case ("show - 01.mkv" for "Show - 01.mkv", which NTFS treats as the same): the same
  // file.
  if (here == videos->end()) {
    here = std::ranges::find_if(*videos, [&](const Video& v) {
      std::error_code same;
      return std::filesystem::equivalent(v.path, current, same);
    });
  }
  if (here == videos->end()) return std::nullopt;
  const auto index = static_cast<std::size_t>(here - videos->begin());
  return Place{.videos = std::move(*videos), .here = index};
}

}  // namespace

std::optional<std::filesystem::path> sibling_episode(const std::filesystem::path& current, int direction) {
  const std::optional<Place> place = place_of(current);
  return place ? neighbour(place->videos, place->here, direction) : std::nullopt;
}

EpisodesBeside episodes_beside(const std::filesystem::path& current) {
  const std::optional<Place> place = place_of(current);
  if (!place) return {};
  return {.previous = neighbour(place->videos, place->here, -1),
          .next = neighbour(place->videos, place->here, 1)};
}

// --- File being downloaded ---

GrowingFile GrowingFile::of(const std::filesystem::path& file) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  return GrowingFile{error ? 0 : size};
}

bool GrowingFile::grew(const std::filesystem::path& file, std::chrono::milliseconds wait) const {
  if (size == 0) return false;
  if (of(file).size > size) return true;
  std::error_code error;
  const auto written = std::filesystem::last_write_time(file, error);
  // A date in the future (exFAT written in another time zone, a NAS whose clock runs ahead) says nothing of a
  // download in progress: only a write of the last ten seconds is waited for.
  const auto age = std::filesystem::file_time_type::clock::now() - written;
  if (error || age < std::chrono::seconds(0) || age > std::chrono::seconds(10)) return false;
  const auto until = std::chrono::steady_clock::now() + wait;
  while (std::chrono::steady_clock::now() < until) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (of(file).size > size) return true;
  }
  return false;
}

}  // namespace kirari::app::play
