// L'identifiant MyAnimeList demandé à AniList (anilist.h).
#include "app/play/session/anilist.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"

namespace kirari::app::play {

std::string anilist_request(std::string_view search) {
  return std::format(
      R"({{"query":"query($s:String){{Media(search:$s,type:ANIME){{idMal}}}}","variables":{{"s":{}}}}})",
      json_quoted(search));
}

std::optional<int> anilist_mal_id(std::string_view answer) {
  const auto id = json_number(answer, "idMal");
  if (!id || !(*id >= 1.0) || *id > 1e9) return std::nullopt;
  return static_cast<int>(*id);
}

bool unknown_answer(const Refusal& refusal) {
  return refusal.code == RefusalCode::TrackUnavailable;
}

std::expected<std::optional<int>, Refusal> ask_mal_id(std::string_view search, const std::stop_token& stop) {
  constexpr int kAskSeconds = 10;
  auto found = query_https("https://graphql.anilist.co", anilist_request(search), kAskSeconds, stop);
  if (!found) {
    if (unknown_answer(found.error())) return std::optional<int>();
    return std::unexpected(found.error());
  }
  return anilist_mal_id(*found);
}

}  // namespace kirari::app::play
