// The neighbouring episode in the folder; the contract is in episodes.h. The names are read by episode_name.h
// and extra_name.h; this file adds their version ("01v2").
#include "app/play/session/episodes.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <ranges>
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
#include "app/play/session/extra_name.h"
#include "app/play/session/folder_scan.h"
#include "app/play/session/series_match.h"
#include "app/play/system/default_player.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Version of the name ---

namespace {

bool digit(char c) {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

char folded(char c) {
  return core::ascii_lower(c);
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

// What plays one after the other: the episodes, the specials of season 0 and the extras are three lists, and
// nothing goes from one to another by itself.
enum class Shelf : std::uint8_t { Episodes, Specials, Extras };

struct Video {
  std::filesystem::path path;
  Shelf shelf = Shelf::Episodes;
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

Shelf shelf_of(std::string_view stem, const std::optional<EpisodePlace>& place) {
  if (extra(stem)) return Shelf::Extras;
  return place && place->season == 0 ? Shelf::Specials : Shelf::Episodes;
}

// The video as its name alone says it. folder: naming_folder.
Video video_named(const std::filesystem::path& path, const std::string& folder) {
  const std::string stem = core::to_utf8(path.stem());
  std::optional<EpisodePlace> place = episode_place(stem, folder);
  const Shelf shelf = shelf_of(stem, place);
  const bool episodes = shelf != Shelf::Extras;
  auto [key, version] = without_version(stem);
  return {.path = path,
          .shelf = shelf,
          .key = std::move(key),
          .version = version,
          .place = episodes ? std::move(place) : std::nullopt,
          .by_picture = episodes ? place_by_picture_number(stem, folder) : std::nullopt,
          .by_title = episodes ? place_before_title(stem, folder) : std::nullopt,
          .group = group_of(stem)};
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

// Whether a number starts the name: "[Group] 12 - Jupiter Jazz 1", but not "Show 2 - Phantom Bullet 01",
// where it is more likely the season's.
bool leads_name(const Video& video) {
  const std::size_t at = video.key.find_first_not_of(' ', video.group.size());
  return at != std::string::npos && digit(video.key[at]);
}

// "12 - Jupiter Jazz 1" beside "11 - Toys in the Attic" and "13 - Jupiter Jazz 2": the numbers before the
// titles follow each other, they are the episodes. The same one before several numbers is the title's: "86 -
// Eighty Six 10", "86 - Eighty Six 11". The neighbours may be missing (a few episodes opened together, or
// kept in the folder): at the head of the names, several numbers are enough.
void share_title_numbers(std::vector<Video>& videos) {
  struct Series {
    using Number = std::pair<int, int>;           // with its part: "12.5" is not episode 12
    std::set<Number> held;                        // the episodes read without a doubt
    std::map<Number, EpisodePlace> before_title;  // and the others, with what the name alone says
    bool distinct = true;
  };
  std::map<std::pair<std::string, int>, Series> all;
  for (const Video& video : videos) {
    if (!video.place) continue;
    const EpisodePlace& place = video.by_title ? *video.by_title : *video.place;
    Series& series = all[{place.series, place.season}];
    if (!video.by_title) {
      series.held.emplace(place.episode, place.part);
      continue;
    }
    const auto [other, first] = series.before_title.try_emplace({place.episode, place.part}, *video.place);
    series.distinct = series.distinct && (first || other->second == *video.place);
  }
  for (Video& video : videos) {
    if (!video.place || !video.by_title) continue;
    const Series& series = all[{video.by_title->series, video.by_title->season}];
    const auto known = [&](int episode) {
      const auto it = [episode](const auto& number) { return number.first == episode; };
      return std::ranges::any_of(series.held, it) ||
             std::ranges::any_of(std::views::keys(series.before_title), it);
    };
    const int episode = video.by_title->episode;
    if (series.distinct && !series.held.contains({episode, video.by_title->part}) &&
        (known(episode - 1) || known(episode + 1) ||
         (leads_name(video) && !all.contains({video.place->series, video.place->season}) &&
          series.held.size() + series.before_title.size() > 1)))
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

// The places the names say together.
void share_places(std::vector<Video>& videos) {
  share_picture_numbers(videos);
  share_title_numbers(videos);
  share_pairs(videos);
  share_years(videos);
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
    if (Video video = video_named(it->path(), folder); video.shelf == shelf)
      videos.push_back(std::move(video));
  }
  if (error) return std::nullopt;
  share_places(videos);
  std::ranges::sort(videos, before);
  return videos;
}

// Among the readable copies of one episode, the one of the current release group, otherwise
// the first (the highest version).
const Video* pick(std::span<const Video> copies, const std::string& group) {
  const Video* chosen = nullptr;
  for (const Video& copy : copies) {
    if (!std::ifstream(copy.path, std::ios::binary).good()) continue;
    if (copy.group == group) return &copy;
    if (chosen == nullptr) chosen = &copy;
  }
  return chosen;
}

// The neighbouring episode of videos[here] (another copy of this one is not one), null at the end.
const Video* neighbour(std::span<const Video> videos, std::size_t here, int direction) {
  const Video& current = videos[here];
  if (direction > 0) {
    std::size_t first = here;
    while (first < videos.size() && same_episode(videos[first], current)) ++first;
    while (first < videos.size()) {
      std::size_t last = first;
      while (last < videos.size() && same_episode(videos[last], videos[first])) ++last;
      if (const Video* chosen = pick(videos.subspan(first, last - first), current.group)) return chosen;
      first = last;
    }
    return nullptr;
  }
  std::size_t last = here;
  while (last > 0 && same_episode(videos[last - 1], current)) --last;
  while (last > 0) {
    std::size_t first = last - 1;
    while (first > 0 && same_episode(videos[first - 1], videos[last - 1])) --first;
    if (const Video* chosen = pick(videos.subspan(first, last - first), current.group)) return chosen;
    last = first;
  }
  return nullptr;
}

std::optional<std::filesystem::path> path_of(const Video* video) {
  return video != nullptr ? std::optional(video->path) : std::nullopt;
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

// --- End of a series ---

// The title of the story a video belongs to; one without an episode number gives its whole name.
std::string story_of(const Video& video) {
  if (video.place) return story_title(video.place->series);
  std::string_view name = video.key;
  if (const std::size_t end = name.find(']'); name.starts_with('[') && end != std::string_view::npos)
    name.remove_prefix(end + 1);  // not the size of the group, which keeps the version: "[Show_01v2]"
  return story_title(name.substr(0, name.find_first_of("([")));
}

// A number in a title counts something else than its story: the date of a recording, a volume, or the episode
// when a later number was read as such ("Show 01 1080p 10 bit").
std::string without_digits(std::string_view title) {
  std::string out;
  for (const char c : title)
    if (!digit(c) && !(c == ' ' && (out.empty() || out.back() == ' '))) out.push_back(c);
  if (out.ends_with(' ')) out.pop_back();
  return out;
}

// Whether a title is this one, or goes on after it: "K" does not begin "Kanon". Japanese writes no space:
// "ドラゴンボール" begins "ドラゴンボール超" and "ドラゴンボールZ". Nor does a sign: "Gintama°".
bool begins(std::string_view title, std::string_view head) {
  // The first of the three bytes of a kana or an ideogram.
  const auto wide = [](char c) { return static_cast<unsigned char>(c) >= 0xE3; };
  // The first of the two of a sign from U+0080 to U+00BF.
  const auto sign = [](char c) { return static_cast<unsigned char>(c) == 0xC2; };
  if (head.empty() || !title.starts_with(head)) return false;
  if (title.size() == head.size()) return true;
  const char after = title[head.size()];
  return after == ' ' || wide(after) || sign(after) || (head.size() >= 3 && wide(head[head.size() - 3]));
}

// "Dan Da Dan" and "Dandadan".
bool same_letters(std::string_view a, std::string_view b) {
  const auto letters = std::views::filter([](char c) { return c != ' '; });
  return std::ranges::equal(a | letters, b | letters);
}

// Two versions of one title, each from its first episode: "Show (1999) - 62", "Show (2011) - 01". The years
// of the films, the seasons or the episodes of one series go up with their numbers.
bool another_version(const EpisodePlace& here, const EpisodePlace& next) {
  return here.series == next.series && here.year != 0 && next.year != 0 && here.year != next.year &&
         std::pair(next.season, next.episode) < std::pair(here.season, here.episode);
}

// EpisodesBeside::goes_on, for the videos `here` and `next` of the folder `dir`.
bool same_story(std::span<const Video> videos, const Video& here, const Video& next,
                const std::filesystem::path& dir) {
  if (!here.place && !next.place) return true;
  if (here.place && next.place && another_version(*here.place, *next.place)) return false;
  std::string a = without_digits(story_of(here));
  std::string b = without_digits(story_of(next));
  if (a.empty() != b.empty()) {  // "86" and "91 Days"
    a = story_of(here);
    b = story_of(next);
  }
  if (a.empty() || b.empty() || begins(a, b) || begins(b, a) || same_letters(a, b)) return true;
  // Two arcs of one series, each under its title: the folder has that name, or holds the series too.
  const auto begins_both = [&](std::string_view series) {
    const std::string head = without_digits(story_title(series));
    return begins(a, head) && begins(b, head);
  };
  const std::optional<EpisodePlace> named = episode_place("01", naming_folder(dir));
  if (named && begins_both(named->series)) return true;
  std::string_view read;  // the episodes of a series follow each other
  return std::ranges::any_of(videos, [&](const Video& video) {
    if (!video.place || video.place->series == read) return false;
    read = video.place->series;
    return begins_both(read);
  });
}

// The first video after `here` among these ones of its folder.
const Video* next_among(const Place& place, std::span<const std::filesystem::path> together) {
  const Video& here = place.videos[place.here];
  const auto opened = [&](const Video& video) {
    return std::ranges::contains(together, video.path.filename(), &std::filesystem::path::filename);
  };
  // Reached by going back before the first of them, one opened alone included: none follows yet.
  if (std::ranges::none_of(std::span(place.videos).first(place.here + 1), opened)) return nullptr;
  for (const Video& video : std::span(place.videos).subspan(place.here + 1))
    if (opened(video) && !same_episode(video, here) && pick(std::span(&video, 1), {}) != nullptr)
      return &video;
  return nullptr;
}

}  // namespace

std::filesystem::path first_to_play(std::span<const std::filesystem::path> videos) {
  const std::string folder = naming_folder(videos.front().parent_path());
  std::vector<Video> shelf;
  for (const std::filesystem::path& path : videos) {
    Video video = video_named(path, folder);
    if (!shelf.empty() && video.shelf > shelf.front().shelf) continue;
    if (!shelf.empty() && video.shelf < shelf.front().shelf) shelf.clear();
    shelf.push_back(std::move(video));
  }
  share_places(shelf);
  const auto name = [](const Video& video) { return core::to_utf8(video.path.filename()); };
  return std::ranges::min_element(shelf,
                                  [&](const Video& a, const Video& b) {
                                    return before(a, b) ||
                                           (!before(b, a) && natural_compare(name(a), name(b)) < 0);
                                  })
      ->path;
}

EpisodesBeside episodes_beside(const std::filesystem::path& current,
                               std::span<const std::filesystem::path> together) {
  const std::optional<Place> place = place_of(current);
  if (!place) return {};
  const Video* next = neighbour(place->videos, place->here, 1);
  bool goes_on =
      next != nullptr && same_story(place->videos, place->videos[place->here], *next, current.parent_path());
  if (!goes_on) {
    if (const Video* chosen = next_among(*place, together)) {
      next = chosen;
      goes_on = true;
    }
  }
  return {.previous = path_of(neighbour(place->videos, place->here, -1)),
          .next = path_of(next),
          .goes_on = goes_on};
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
