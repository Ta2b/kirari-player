// L'opening et l'ending retrouvés grâce à AnimeThemes (animethemes.h).
#include "app/play/session/animethemes.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <limits>
#include <system_error>

#include "app/play/session/anilist.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/updater.h"
#include "app/play/system/web_query.h"
#include "core/charconv.h"
#include "core/log.h"

namespace kirari::app::play {

// --- Questions et réponses ---

namespace {

constexpr std::string_view kAudioHost = "https://a.animethemes.moe/";
constexpr std::string_view kGraphql = "https://graphql.animethemes.moe/";
// Une série a souvent des dizaines de génériques et de vidéos : la réponse dépasse les 64 Ko d'AniSkip.
constexpr std::size_t kAnswerBytes = std::size_t{1} << 20;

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
  // L'API GraphQL, celle du site : l'API REST (api.animethemes.moe) répond 503 à toute question.
  return std::format(
      R"({{"query":"{{ findAnimeByExternalSite(site: MAL, id: [{}]) {{ animethemes {{ type )"
      R"(animethemeentries {{ episodes videos {{ nodes {{ audio {{ link }} }} }} }} }} }} }}"}})",
      mal_id);
}

std::vector<ThemeAudio> animethemes_audio(std::string_view answer) {
  // Lecture dans l'ordre du document : un « type » de générique, puis les « episodes » de chacune de ses
  // entrées, puis les « link » de leurs audios. Les liens de vidéo (v.animethemes.moe) sont écartés.
  std::vector<ThemeAudio> out;
  std::optional<bool> opening;
  std::string episodes;
  for (std::size_t from = 0; from < answer.size();) {
    std::size_t next = std::string_view::npos;
    std::string_view key;
    for (const std::string_view k : {"\"type\"", "\"episodes\"", "\"link\""}) {
      const std::size_t at = answer.find(k, from);
      if (at < next) {
        next = at;
        key = k;
      }
    }
    if (next == std::string_view::npos) break;
    from = next + key.size();
    const std::string_view rest = answer.substr(next);
    if (key == "\"type\"") {
      const auto type = json_string(rest, "type");
      if (type == "OP" || type == "ED") opening = *type == "OP";
    } else if (key == "\"episodes\"") {
      episodes = std::string(json_string(rest, "episodes").value_or(""));
    } else if (const auto raw = json_string(rest, "link"); raw && opening) {
      // JSON échappe les « / » : « https:\/\/a.animethemes.moe\/… ».
      std::string link(*raw);
      for (std::size_t at = link.find("\\/"); at != std::string::npos; at = link.find("\\/", at))
        link.erase(at, 1);
      if (!link.starts_with(kAudioHost)) continue;
      const ThemeAudio audio{*opening, episodes, std::move(link)};
      if (std::ranges::find(out, audio) == out.end()) out.push_back(audio);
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
      last = end < 0 ? std::numeric_limits<int>::max() : end;  // « 13- » : jusqu'à la fin
      if (end >= 0) i = probe;
    }
    if (episode >= first && episode <= last) return true;
    while (i < episodes.size() && (episodes[i] == ' ' || episodes[i] == ',')) ++i;
  }
  return false;
}

const ThemeAudio* theme_for(const std::vector<ThemeAudio>& themes, bool opening, int episode) {
  for (const ThemeAudio& theme : themes)
    if (theme.opening == opening && covers_episode(theme.episodes, episode)) return &theme;
  return nullptr;
}

// --- Réseau ---

namespace {

// L'audio d'un générique, téléchargé dans work, lu puis effacé.
std::expected<audio::Fingerprint, Refusal> theme_fingerprint(const ThemeAudio& theme,
                                                             const std::filesystem::path& work,
                                                             const std::stop_token& stop) {
  std::error_code error;
  std::filesystem::create_directories(work, error);
  const std::filesystem::path file = work / (theme.opening ? "opening.ogg" : "ending.ogg");
  auto got = fetch_https_up_to(theme.link, file, kThemeAudioBytes, 60, stop);
  if (!got) return std::unexpected(got.error());
  auto print = read_theme_audio(file, stop);
  std::filesystem::remove(file, error);
  return print;
}

}  // namespace

std::expected<EpisodeThemes, Refusal> ask_animethemes(int mal_id, int episode, const EpisodeAudio& mine,
                                                      const MiddleReader& middle,
                                                      const std::filesystem::path& work,
                                                      const std::stop_token& stop) {
  constexpr int kAskSeconds = 15;
  const std::string query = animethemes_query(mal_id);
  auto answer = query_https(kGraphql, query, kAskSeconds, stop, kAnswerBytes);
  if (!answer) {
    if (unknown_answer(answer.error())) return EpisodeThemes{};
    return std::unexpected(answer.error());
  }
  const std::vector<ThemeAudio> themes = animethemes_audio(*answer);
  EpisodeThemes found;
  for (const bool opening : {true, false}) {
    const ThemeAudio* theme = theme_for(themes, opening, episode);
    if (theme == nullptr) continue;
    auto print = theme_fingerprint(*theme, work, stop);
    if (!print) {
      log_channel("app")->info("AnimeThemes : {} ({})", print.error().detail, theme->link);
      continue;
    }
    const EpisodeThemes matched = find_theme(mine, *print, opening, stop);
    std::optional<ThemeRange> range = opening ? matched.opening : matched.ending;
    if (!range && middle) {
      if (const audio::Fingerprint* inside = middle())
        range = find_in(*inside, episode_middle_us(mine), *print, stop);
    }
    (opening ? found.opening : found.ending) = range;
  }
  return found;
}

}  // namespace kirari::app::play
