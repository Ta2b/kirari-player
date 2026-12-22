// A series requested from AniList (anilist.h).
#include "app/play/session/anilist.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"
#include "media/tag_text.h"

namespace kirari::app::play {

namespace {

// A series' fields, the same for a search and for the list of candidates.
constexpr std::string_view kFields = "id idMal title{userPreferred} seasonYear episodes";
constexpr int kAskSeconds = 10;

int whole(std::string_view object, std::string_view key) {
  const auto value = json_number(object, key);
  return value && *value >= 1.0 && *value <= 1e9 ? static_cast<int>(*value) : 0;
}

std::expected<std::string, Refusal> ask(const std::string& body, const WebQueries& web,
                                        const std::stop_token& stop) {
  return web.open("https://graphql.anilist.co", body, kAskSeconds, stop);
}

}  // namespace

std::string anilist_request(std::string_view search) {
  return std::format(
      R"({{"query":"query($s:String){{Media(search:$s,type:ANIME){{{}}}}}","variables":{{"s":{}}}}})",
      kFields, json_quoted(search));
}

std::optional<AniListSeries> anilist_series(std::string_view answer) {
  // Shown on the card, kept in series.tsv and sent to Discord: cleaned like a file's tags (no control
  // character, no bidirectional mark, bounded length).
  const auto raw = json_text(answer, "userPreferred");
  std::string title = raw ? media::clean_tag_text(*raw) : std::string();
  if (title.find_first_not_of(' ') == std::string::npos) return std::nullopt;
  AniListSeries series{.title = std::move(title),
                       .id = whole(answer, "id"),
                       .year = whole(answer, "seasonYear"),
                       .episodes = whole(answer, "episodes")};
  if (const int mal = whole(answer, "idMal"); mal > 0) series.mal_id = mal;
  return series;
}

std::string anilist_candidates_request(std::string_view search) {
  return std::format(
      R"({{"query":"query($s:String){{Page(perPage:{}){{media(search:$s,type:ANIME){{{}}}}}}}","variables":{{"s":{}}}}})",
      kCandidates, kFields, json_quoted(search));
}

std::vector<AniListSeries> anilist_candidates(std::string_view answer) {
  // Each series of the list is the object that contains its "idMal" key.
  std::vector<AniListSeries> out;
  for (std::size_t at = answer.find("\"idMal\""); at != std::string_view::npos && out.size() < kCandidates;
       at = answer.find("\"idMal\"", at + 1)) {
    if (auto series = anilist_series(json_enclosing_object(answer, at)); series && series->id > 0)
      out.push_back(std::move(*series));
  }
  return out;
}

std::expected<std::vector<AniListSeries>, Refusal> ask_candidates(std::string_view search,
                                                                  const WebQueries& web,
                                                                  const std::stop_token& stop) {
  auto found = ask(anilist_candidates_request(search), web, stop);
  if (!found) {
    if (unknown_answer(found.error())) return std::vector<AniListSeries>();
    return std::unexpected(found.error());
  }
  return anilist_candidates(*found);
}

bool unknown_answer(const Refusal& refusal) {
  return refusal.code == RefusalCode::TrackUnavailable;
}

std::expected<std::optional<AniListSeries>, Refusal> ask_series(std::string_view search,
                                                                const std::stop_token& stop) {
  auto found = ask(anilist_request(search), system_queries(), stop);
  if (!found) {
    if (unknown_answer(found.error())) return std::optional<AniListSeries>();
    return std::unexpected(found.error());
  }
  return anilist_series(*found);
}

}  // namespace kirari::app::play
