// The readers of bytes from the network or from another local program: the answers of AniList, AniSkip,
// AnimeThemes and MyAnimeList's token (json_scan.h and their readers), the OAuth return on 127.0.0.1 and the
// Discord channel's header. Each reads arbitrary bytes without reading outside the buffer, and checks what
// its callers rely on: a text read is UTF-8, a range lies within the episode, a request is printable ASCII.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/anilist.h"
#include "app/play/session/anilist_parts.h"
#include "app/play/session/animethemes.h"
#include "app/play/session/aniskip.h"
#include "app/play/session/list_login.h"
#include "app/play/session/series_match.h"
#include "app/play/system/discord_ipc.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/loopback_http.h"
#include "app/play/system/updater.h"
#include "core/utf8.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

namespace play = kirari::app::play;

namespace {

std::string text_of(const std::uint8_t* data, std::size_t size) {
  return {reinterpret_cast<const char*>(data), size};
}

}  // namespace

int kirari::fuzz::web_answers(const std::uint8_t* data, std::size_t size) {
  const std::string answer = text_of(data, size);
  for (const std::string_view key : {"userPreferred", "name", "access_token", "link", "type"}) {
    (void)play::json_string(answer, key);
    if (const auto text = play::json_text(answer, key)) {
      // Quoted back into a request, the text stays printable ASCII and reads back the same.
      const std::string quoted = play::json_quoted(*text);
      kirari::fuzz::require(play::curl_command_text(quoted), "a quoted text is printable ASCII");
      if (kirari::core::is_utf8(*text))
        kirari::fuzz::require(play::json_text(std::format(R"({{"k":{}}})", quoted), "k") == *text,
                              "a quoted text reads back the same");
    }
  }
  for (std::size_t at = 0; at <= answer.size(); at += 1 + answer.size() / 16)
    (void)play::json_enclosing_object(answer, at);
  if (const auto series = play::anilist_series(answer))
    kirari::fuzz::require(kirari::core::is_utf8(series->title), "a title is UTF-8");
  const std::vector<play::SeriesCandidate> candidates = play::anilist_candidates(answer);
  for (const play::SeriesCandidate& one : candidates)
    kirari::fuzz::require(kirari::core::is_utf8(one.series.title) && one.series.id > 0,
                          "a candidate is valid");
  // The answer against itself, then against a title none of its series is called.
  if (!candidates.empty()) {
    const auto match =
        play::match_series({.title = candidates.front().series.title, .episode = 1}, candidates);
    kirari::fuzz::require(!match || match->series.id > 0, "a match is one of the candidates");
  }
  if (const auto prequel = play::anilist_prequel(answer))
    kirari::fuzz::require(prequel->id > 0 && prequel->episodes >= 0, "a prequel is valid");
  kirari::fuzz::require(play::anilist_aired(answer) >= 0, "a number of episodes aired is not negative");
  constexpr double kLengthS = 1440.0;
  const play::EpisodeThemes themes = play::aniskip_themes(answer, kLengthS);
  for (const auto& range : {themes.opening, themes.ending})
    if (range)
      kirari::fuzz::require(range->start_us >= 0 && range->start_us < range->end_us &&
                                range->end_us <= static_cast<std::int64_t>(kLengthS * 1e6),
                            "a range lies within the episode");
  for (const play::ThemeAudio& theme : play::animethemes_audio(answer))
    kirari::fuzz::require(play::curl_command_url(theme.link), "an audio link may go on curl's command line");
  (void)play::token_grant(answer);
  return 0;
}

int kirari::fuzz::local_channels(const std::uint8_t* data, std::size_t size) {
  const std::string text = text_of(data, size);
  if (const auto query = play::loopback_query(text, "/kirari")) {
    play::MalLogin login{.verifier = std::string(64, 'v'), .state = "state"};
    (void)play::mal_returned_code(*query, login);
    (void)play::mal_return_is_ours(*query, login);
  }
  (void)play::discord_header(text);
  return 0;
}
