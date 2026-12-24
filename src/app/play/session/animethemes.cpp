// The opening and the ending found through AnimeThemes (animethemes.h).
#include "app/play/session/animethemes.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <format>
#include <limits>
#include <optional>
#include <system_error>
#include <unordered_set>

#include "app/play/session/anilist.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/updater.h"
#include "app/play/system/web_query.h"
#include "core/charconv.h"
#include "core/log.h"

namespace kirari::app::play {

// --- Questions and answers ---

namespace {

constexpr std::string_view kAudioHost = "https://a.animethemes.moe/";
constexpr std::string_view kGraphql = "https://graphql.animethemes.moe/";
// A series often has dozens of themes and videos: the answer exceeds AniSkip's 64 KB.
constexpr std::size_t kAnswerBytes = std::size_t{1} << 20;
// A theme's episodes ("1-12, 14"), copied for each of its links: an answer that is one long list and
// thousands of links would take gigabytes.
constexpr std::size_t kEpisodesBytes = 512;

int number_at(std::string_view text, std::size_t& i) {
  while (i < text.size() && text[i] == ' ') ++i;
  int value = 0;
  const auto [end, ec] = core::from_chars(text.data() + i, text.data() + text.size(), value);
  if (ec != std::errc{}) return -1;
  i = static_cast<std::size_t>(end - text.data());
  return value;
}

}  // namespace

std::string animethemes_query(int mal_id) {
  // The GraphQL API, the website's: the REST API (api.animethemes.moe) answers 503 to every question.
  return std::format(
      R"({{"query":"{{ findAnimeByExternalSite(site: MAL, id: [{}]) {{ animethemes {{ type )"
      R"(animethemeentries {{ episodes videos {{ nodes {{ audio {{ link }} }} }} }} }} }} }}"}})",
      mal_id);
}

std::vector<ThemeAudio> animethemes_audio(std::string_view answer) {
  // Reading in document order: a theme "type", then the "episodes" of each of its entries, then the "link" of
  // their audios. The video links (v.animethemes.moe) are set aside.
  // Each key's next place is kept and searched again only once passed: a key absent from a 1 MiB answer is
  // not searched to its end at each occurrence of the others, which made the reading quadratic.
  std::vector<ThemeAudio> out;
  std::unordered_set<std::string> seen;
  std::optional<bool> opening;
  std::optional<std::string> episodes{""};  // nothing: beyond kEpisodesBytes, its links are set aside
  constexpr std::array<std::string_view, 3> kKeys{"\"type\"", "\"episodes\"", "\"link\""};
  std::array<std::size_t, kKeys.size()> places{};
  for (std::size_t k = 0; k < kKeys.size(); ++k) places[k] = answer.find(kKeys[k]);
  for (std::size_t from = 0; from < answer.size();) {
    for (std::size_t k = 0; k < kKeys.size(); ++k)
      if (places[k] != std::string_view::npos && places[k] < from) places[k] = answer.find(kKeys[k], from);
    const std::size_t first = static_cast<std::size_t>(std::ranges::min_element(places) - places.begin());
    const std::size_t next = places[first];
    const std::string_view key = kKeys[first];
    if (next == std::string_view::npos) break;
    from = next + key.size();
    // A string value that happens to read "type" ("episodes":"type") is not a key: skipped, not read as one.
    const std::size_t colon = answer.find_first_not_of(" \t\r\n", from);
    if (colon == std::string_view::npos || answer[colon] != ':') continue;
    const std::string_view rest = answer.substr(next);
    if (key == "\"type\"") {
      const auto type = json_string(rest, "type");
      // Another kind (an insert song, "IN") is neither: its links are not kept under the previous theme's.
      opening = type == "OP" || type == "ED" ? std::optional<bool>(*type == "OP") : std::nullopt;
    } else if (key == "\"episodes\"") {
      const std::string_view list = json_string(rest, "episodes").value_or("");
      episodes = list.size() <= kEpisodesBytes ? std::optional<std::string>(list) : std::nullopt;
    } else if (const auto raw = json_string(rest, "link"); raw && opening && episodes) {
      // JSON escapes the "/": "https:\/\/a.animethemes.moe\/…".
      std::string link(*raw);
      for (std::size_t at = link.find("\\/"); at != std::string::npos; at = link.find("\\/", at))
        link.erase(at, 1);
      // Printable ASCII only: the address goes on curl's command line (curl_command_url).
      if (!link.starts_with(kAudioHost) || !curl_command_url(link)) continue;
      // A set beside the list: a search of the list for each link was quadratic too.
      if (seen.insert(std::format("{}\n{}\n{}", *opening ? 'O' : 'E', *episodes, link)).second)
        out.push_back(ThemeAudio{*opening, *episodes, std::move(link)});
    }
  }
  return out;
}

bool covers_episode(std::string_view episodes, int episode) {
  if (episodes.find_first_not_of(' ') == std::string_view::npos) return true;
  std::size_t i = 0;
  while (i < episodes.size()) {
    const int first = number_at(episodes, i);
    if (first < 0) return false;
    int last = first;
    while (i < episodes.size() && episodes[i] == ' ') ++i;
    if (i < episodes.size() && episodes[i] == '-') {
      ++i;
      std::size_t probe = i;
      const int end = number_at(episodes, probe);
      last = end < 0 ? std::numeric_limits<int>::max() : end;  // "13-": up to the end
      if (end >= 0) i = probe;
    }
    if (episode >= first && episode <= last) return true;
    while (i < episodes.size() && (episodes[i] == ' ' || episodes[i] == ',')) ++i;
  }
  return false;
}

std::vector<ThemeAudio> themes_for(const std::vector<ThemeAudio>& themes, bool opening, int episode) {
  std::vector<ThemeAudio> out;
  for (const ThemeAudio& theme : themes) {
    if (theme.opening != opening || !covers_episode(theme.episodes, episode)) continue;
    if (std::ranges::contains(out, theme.link, &ThemeAudio::link)) continue;
    out.push_back(theme);
    if (out.size() == kThemesTried) break;
  }
  return out;
}

HeardThemes hear_themes(const std::vector<ThemeAudio>& themes, int episode, MissingThemes wanted,
                        const ThemeListener& listen) {
  HeardThemes heard;
  for (const bool opening : {true, false}) {
    if (!(opening ? wanted.opening : wanted.ending)) continue;
    std::optional<ThemeRange> range;
    std::optional<Refusal> refused;
    for (const ThemeAudio& theme : themes_for(themes, opening, episode)) {
      auto found = listen(theme);
      if (!found) refused = std::move(found.error());
      if (found) range = *found;
      if (range) break;
    }
    (opening ? heard.themes.opening : heard.themes.ending) = range;
    if (range || !refused) continue;
    (opening ? heard.left.opening : heard.left.ending) = true;
    heard.refused = std::move(refused);
  }
  return heard;
}

// --- Network ---

namespace {

// A theme's audio, downloaded into work, read then deleted on every path (a cut download leaves no partial
// file), and found in the sound of the episode. A missing file or one that does not read is not in it.
std::expected<std::optional<ThemeRange>, Refusal> listen_to(const ThemeAudio& theme, const EpisodeAudio& mine,
                                                            const std::filesystem::path& work,
                                                            const std::stop_token& stop) {
  if (stop.stop_requested()) return std::nullopt;
  const auto failed = [&](const Refusal& why) {
    log_channel("app")->info("AnimeThemes: {} ({})", why.detail, theme.link);
  };
  std::error_code error;
  std::filesystem::create_directories(work, error);
  const std::filesystem::path file = work / (theme.opening ? "opening.ogg" : "ending.ogg");
  if (auto got = fetch_https_up_to(theme.link, file, kThemeAudioBytes, 60, stop); !got) {
    std::filesystem::remove(file, error);
    failed(got.error());
    if (!unknown_answer(got.error())) return std::unexpected(got.error());
    return std::nullopt;
  }
  const auto print = read_theme_audio(file, stop);
  std::filesystem::remove(file, error);
  if (!print) {
    failed(print.error());
    return std::nullopt;
  }
  const EpisodeThemes matched = find_theme(mine, *print, theme.opening, stop);
  return theme.opening ? matched.opening : matched.ending;
}

}  // namespace

HeardThemes ask_animethemes(int mal_id, int episode, MissingThemes wanted, const EpisodeAudio& mine,
                            const std::filesystem::path& work, const std::stop_token& stop) {
  constexpr int kAskSeconds = 15;
  const std::string query = animethemes_query(mal_id);
  auto answer = query_https(kGraphql, query, kAskSeconds, stop, kAnswerBytes);
  if (!answer) {
    if (unknown_answer(answer.error())) return {};
    return {.left = wanted, .refused = std::move(answer.error())};
  }
  return hear_themes(animethemes_audio(*answer), episode, wanted,
                     [&](const ThemeAudio& theme) { return listen_to(theme, mine, work, stop); });
}

}  // namespace kirari::app::play
