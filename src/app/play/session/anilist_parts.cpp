// The parts before a series on AniList (anilist_parts.h).
#include "app/play/session/anilist_parts.h"

#include <format>

#include "app/play/session/anilist.h"
#include "app/play/system/json_scan.h"

namespace kirari::app::play {
namespace {

constexpr int kAskSeconds = 10;
// A long franchise, its films and specials included; also what ends a loop of relations.
constexpr int kMostParts = 12;

// Bounded so that the episodes of kMostParts parts add up in an int.
int whole(std::string_view object, std::string_view key) {
  const auto value = json_number(object, key);
  return value && *value >= 1.0 && *value <= 1e8 ? static_cast<int>(*value) : 0;
}

}  // namespace

std::string anilist_parts_request(int media_id) {
  return std::format(
      R"({{"query":"query{{Media(id:{}){{nextAiringEpisode{{episode}} relations{{edges{{relationType )"
      R"(node{{id type format episodes}}}}}}}}}}"}})",
      media_id);
}

std::optional<Prequel> anilist_prequel(std::string_view answer) {
  constexpr std::string_view kKey = "\"relationType\"";
  std::optional<Prequel> found;
  for (std::size_t at = answer.find(kKey); at != std::string_view::npos; at = answer.find(kKey, at + 1)) {
    const std::string_view edge = json_enclosing_object(answer, at);
    if (json_string(edge, "relationType") != "PREQUEL" || json_string(edge, "type") != "ANIME") continue;
    const auto format = json_string(edge, "format");
    const Prequel one{.id = whole(edge, "id"),
                      .episodes = whole(edge, "episodes"),
                      .counts = format == "TV" || format == "TV_SHORT" || format == "ONA"};
    if (one.id > 0 && (!found || (one.counts && !found->counts))) found = one;
  }
  return found;
}

int anilist_aired(std::string_view answer) {
  const int next = whole(answer, "episode");
  return next > 1 ? next - 1 : 0;
}

std::expected<EarlierParts, Refusal> ask_earlier_parts(int media_id, int highest, const WebQueries& web,
                                                       const std::stop_token& stop) {
  EarlierParts parts;
  int before = 0;
  for (int asked = 0; asked < kMostParts; ++asked) {
    const auto answer =
        web.open("https://graphql.anilist.co", anilist_parts_request(media_id), kAskSeconds, stop);
    if (!answer) {
      if (unknown_answer(answer.error())) return parts;
      return std::unexpected(answer.error());
    }
    if (asked == 0) parts.aired = anilist_aired(*answer);
    const auto prequel = anilist_prequel(*answer);
    if (!prequel) {
      parts.complete = true;
      return parts;
    }
    media_id = prequel->id;
    if (!prequel->counts) continue;
    if (prequel->episodes == 0) return parts;
    before += prequel->episodes;
    parts.before.push_back(before);
    if (before >= highest) {
      parts.complete = true;
      return parts;
    }
  }
  return parts;
}

}  // namespace kirari::app::play
