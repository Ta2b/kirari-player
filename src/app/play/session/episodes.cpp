// The neighbouring episode in the folder; the contract is in episodes.h. This file adds the reading of names:
// episode number, extras (NCOP, PV, menu) and version ("01v2").
#include "app/play/session/episodes.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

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

// The words of a name (letters and digits), in uppercase.
std::vector<std::string> words_of(std::string_view name) {
  std::vector<std::string> words;
  std::string word;
  for (const char c : name) {
    if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
      word.push_back(core::ascii_upper(c));
    } else if (!word.empty()) {
      words.push_back(std::exchange(word, {}));
    }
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

// An extra and not an episode: textless theme (NCOP, NCED), trailer, commercial, menu. NCOP, NCED and
// CREDITLESS say so everywhere. The other words are also title words ("Soma - 05 - The Menu"): they only
// count if no episode number precedes them. The extra's word, alone or stuck to its number ("CM01", "PV2",
// "Menu01": words_of keeps letters and digits together).
bool extra_word(std::string_view w) {
  for (const std::string_view tag : {"PV", "CM", "MENU", "TRAILER", "TEASER", "PREVIEW"}) {
    if (w.starts_with(tag) && std::ranges::all_of(w.substr(tag.size()), digit)) return true;
  }
  return false;
}

bool extra(std::string_view stem) {
  const std::vector<std::string> words = words_of(stem);
  bool numbered = false;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string& w = words[i];
    if (w.starts_with("NCOP") || w.starts_with("NCED") || w == "CREDITLESS") return true;
    if (!numbered && extra_word(w)) return true;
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
  std::string key;
  int version = 1;
  for (std::size_t i = 0; i < stem.size(); ++i) {
    const bool after_digit = i > 0 && digit(stem[i - 1]);
    if (after_digit && folded(stem[i]) == 'v' && i + 1 < stem.size() && digit(stem[i + 1])) {
      std::size_t end = i + 1;
      int value = 0;
      while (end < stem.size() && digit(stem[end])) value = (value * 10) + (stem[end++] - '0');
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
  while (i < a.size() && j < b.size()) {
    if (digit_at(a, i, length) >= 0 && digit_at(b, j, length) >= 0) {
      const std::string na = number_at(a, i);
      const std::string nb = number_at(b, j);
      if (na.size() != nb.size()) return na.size() < nb.size() ? -1 : 1;
      if (const int order = na.compare(nb); order != 0) return order < 0 ? -1 : 1;
      continue;
    }
    if (folded(a[i]) != folded(b[j])) return folded(a[i]) < folded(b[j]) ? -1 : 1;
    ++i;
    ++j;
  }
  if (i < a.size()) return 1;
  if (j < b.size()) return -1;
  return 0;
}

// --- Neighbouring episode ---

std::optional<std::filesystem::path> sibling_episode(const std::filesystem::path& current, int direction) {
  std::error_code error;
  std::filesystem::path dir = current.parent_path();
  if (dir.empty()) dir = ".";
  // Extras stay out of the list, unless one is being played: we then go from one extra to the other.
  const bool among_extras = extra(core::to_utf8(current.stem()));
  struct Video {
    std::filesystem::path path;
    std::string key;  // the name without extension or version: "12" before "12.5"
    int version = 1;
  };
  std::vector<Video> videos;
  std::size_t scanned = 0;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    // Cap on reading a folder (network share), the extension before any stat. A cut walk would sort a partial
    // list and name a wrong neighbour: no neighbour instead.
    if (++scanned > kMaxScannedEntries) return std::nullopt;
    std::string extension = core::to_utf8(it->path().extension());
    std::ranges::transform(extension, extension.begin(), folded);
    if (std::ranges::find(video_extensions(), extension) == video_extensions().end()) continue;
    if (!it->is_regular_file(error)) continue;  // a broken link is not a file: skipped
    const std::string stem = core::to_utf8(it->path().stem());
    if (extra(stem) != among_extras) continue;
    auto [key, version] = without_version(stem);
    videos.push_back({it->path(), std::move(key), version});
  }
  if (error) return std::nullopt;
  std::ranges::sort(videos, [](const Video& a, const Video& b) {
    const int order = natural_compare(a.key, b.key);
    return order != 0 ? order < 0 : a.version > b.version;  // the highest version first
  });
  auto here =
      std::ranges::find_if(videos, [&](const Video& v) { return v.path.filename() == current.filename(); });
  // Opened under another case ("show - 01.mkv" for "Show - 01.mkv", which NTFS treats as the same): the same
  // file.
  if (here == videos.end()) {
    here = std::ranges::find_if(videos, [&](const Video& v) {
      std::error_code same;
      return std::filesystem::equivalent(v.path, current, same);
    });
  }
  if (here == videos.end()) return std::nullopt;
  // The neighbour whose name differs (another version of the same episode is not one) and that is readable.
  const auto readable = [](const Video& v) { return std::ifstream(v.path, std::ios::binary).good(); };
  if (direction > 0) {
    for (auto it = here + 1; it != videos.end(); ++it)
      if (it->key != here->key && readable(*it)) return it->path;  // the highest version comes first
    return std::nullopt;
  }
  for (auto it = here; it != videos.begin();) {
    --it;
    if (it->key == here->key) continue;
    // The highest version of this episode: the first of its group.
    auto first = it;
    while (first != videos.begin() && (first - 1)->key == it->key) --first;
    if (readable(*first)) return first->path;
    it = first;
  }
  return std::nullopt;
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
