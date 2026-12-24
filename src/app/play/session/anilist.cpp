// A series requested from AniList (anilist.h).
#include "app/play/session/anilist.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"
#include "media/tag_text.h"

namespace kirari::app::play {

namespace {

constexpr std::string_view kFields =
    "id idMal title{userPreferred romaji english native} synonyms isAdult seasonYear startDate{year} "
    "episodes format";
constexpr int kAskSeconds = 10;

int whole(std::string_view object, std::string_view key) {
  const auto value = json_number(object, key);
  return value && *value >= 1.0 && *value <= 1e9 ? static_cast<int>(*value) : 0;
}

}  // namespace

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
  // Specials and old films have no season.
  if (series.year == 0) series.year = whole(answer, "year");
  if (const int mal = whole(answer, "idMal"); mal > 0) series.mal_id = mal;
  series.format = json_text(answer, "format").value_or("");
  return series;
}

std::string anilist_candidates_request(std::string_view search) {
  return std::format(
      R"({{"query":"query($s:String){{Page(perPage:{}){{media(search:$s,type:ANIME){{{}}}}}}}","variables":{{"s":{}}}}})",
      kCandidates, kFields, json_quoted(search));
}

std::vector<SeriesCandidate> anilist_candidates(std::string_view answer) {
  // Each series of the list is the object that contains its "idMal" key.
  std::vector<SeriesCandidate> out;
  for (std::size_t at = answer.find("\"idMal\""); at != std::string_view::npos && out.size() < kCandidates;
       at = answer.find("\"idMal\"", at + 1)) {
    const std::string_view media = json_enclosing_object(answer, at);
    auto series = anilist_series(media);
    if (!series || series->id <= 0) continue;
    SeriesCandidate one{.series = std::move(*series),
                        .synonyms = json_texts(media, "synonyms"),
                        .adult = json_bool(media, "isAdult").value_or(false)};
    for (const std::string_view language : {"romaji", "english", "native"})
      if (auto title = json_text(media, language)) one.titles.push_back(std::move(*title));
    out.push_back(std::move(one));
  }
  return out;
}

std::expected<std::vector<SeriesCandidate>, Refusal> ask_candidates(std::string_view search,
                                                                    const WebQueries& web,
                                                                    const std::stop_token& stop) {
  auto found = web.open("https://graphql.anilist.co", anilist_candidates_request(search), kAskSeconds, stop);
  if (!found) {
    if (unknown_answer(found.error())) return std::vector<SeriesCandidate>();
    return std::unexpected(found.error());
  }
  return anilist_candidates(*found);
}

bool unknown_answer(const Refusal& refusal) {
  return refusal.code == RefusalCode::TrackUnavailable;
}

}  // namespace kirari::app::play
