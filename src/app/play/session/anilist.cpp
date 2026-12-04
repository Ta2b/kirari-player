// Une série demandée à AniList (anilist.h).
#include "app/play/session/anilist.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"

namespace kirari::app::play {

std::string anilist_request(std::string_view search) {
  return std::format(
      R"({{"query":"query($s:String){{Media(search:$s,type:ANIME){{idMal title{{userPreferred}}}}}}","variables":{{"s":{}}}}})",
      json_quoted(search));
}

std::optional<AniListSeries> anilist_series(std::string_view answer) {
  auto title = json_text(answer, "userPreferred");
  if (!title || title->empty()) return std::nullopt;
  AniListSeries series{.title = std::move(*title)};
  if (const auto id = json_number(answer, "idMal"); id && *id >= 1.0 && *id <= 1e9)
    series.mal_id = static_cast<int>(*id);
  return series;
}

bool unknown_answer(const Refusal& refusal) {
  return refusal.code == RefusalCode::TrackUnavailable;
}

std::expected<std::optional<AniListSeries>, Refusal> ask_series(std::string_view search,
                                                                const std::stop_token& stop) {
  constexpr int kAskSeconds = 10;
  auto found = query_https("https://graphql.anilist.co", anilist_request(search), kAskSeconds, stop);
  if (!found) {
    if (unknown_answer(found.error())) return std::optional<AniListSeries>();
    return std::unexpected(found.error());
  }
  return anilist_series(*found);
}

}  // namespace kirari::app::play
