// The opening and the ending requested from AniSkip (aniskip.h).
#include "app/play/session/aniskip.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "app/play/session/anilist.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"

namespace kirari::app::play {

// --- Questions and answers ---

namespace {

constexpr int kAskSeconds = 10;
// AniSkip is fed by its users: a range outside these lengths is no opening or ending (a vandalised entry
// covering the whole episode would skip it all). The longest TV themes run about 1 min 30 s, and a theme
// with its scenes about 3 min.
constexpr double kShortestThemeS = 10.0;
constexpr double kLongestThemeS = 240.0;

// A range of the answer: the type, the start and the end in seconds, the length of the submitted episode.
struct Submitted {
  std::string_view type;
  double start_s = 0.0;
  double end_s = 0.0;
  double length_s = 0.0;
};

std::optional<Submitted> submitted_at(std::string_view answer, std::size_t at) {
  const std::string_view result = json_enclosing_object(answer, at);
  const auto type = json_string(result, "skipType");
  const auto start = json_number(result, "startTime");
  const auto end = json_number(result, "endTime");
  const auto length = json_number(result, "episodeLength");
  if (!type || !start || !end || !length) return std::nullopt;
  return Submitted{*type, *start, *end, *length};
}

std::optional<ThemeRange> range_of(const Submitted& s, double length_s) {
  if (std::abs(s.length_s - length_s) > kAniSkipLengthSlackS) return std::nullopt;
  const double start = std::clamp(s.start_s, 0.0, length_s);
  const double end = std::clamp(s.end_s, 0.0, length_s);
  if (!(end - start >= kShortestThemeS && end - start <= kLongestThemeS)) return std::nullopt;
  return ThemeRange{std::llround(start * 1e6), std::llround(end * 1e6)};
}

}  // namespace

std::string aniskip_url(int mal_id, int episode, double length_s) {
  return std::format(
      "https://api.aniskip.com/v2/skip-times/{}/{}?types[]=op&types[]=ed&types[]=mixed-op&types[]=mixed-ed"
      "&episodeLength={:.3f}",
      mal_id, episode, length_s);
}

EpisodeThemes aniskip_themes(std::string_view answer, double length_s) {
  EpisodeThemes themes;
  bool mixed_opening = false;
  bool mixed_ending = false;
  for (std::size_t from = 0;;) {
    const std::size_t at = answer.find("\"interval\"", from);
    if (at == std::string_view::npos) break;
    from = at + 1;
    const auto submitted = submitted_at(answer, at);
    if (!submitted) continue;
    const auto range = range_of(*submitted, length_s);
    if (!range) continue;
    // An "op" range wins over "mixed-op" (theme over the action, less safe to skip).
    const auto keep = [&](std::optional<ThemeRange>& slot, bool& mixed, bool is_mixed) {
      if (slot && !(mixed && !is_mixed)) return;
      slot = range;
      mixed = is_mixed;
    };
    if (submitted->type == "op" || submitted->type == "mixed-op")
      keep(themes.opening, mixed_opening, submitted->type == "mixed-op");
    if (submitted->type == "ed" || submitted->type == "mixed-ed")
      keep(themes.ending, mixed_ending, submitted->type == "mixed-ed");
  }
  return themes;
}

// --- Network ---

std::expected<EpisodeThemes, Refusal> ask_aniskip(int mal_id, int episode, std::int64_t duration_us,
                                                  const std::stop_token& stop) {
  if (duration_us <= 0) return EpisodeThemes{};
  const double length_s = static_cast<double>(duration_us) / 1e6;
  auto times = query_https(aniskip_url(mal_id, episode, length_s), std::nullopt, kAskSeconds, stop);
  if (!times) {
    if (unknown_answer(times.error())) return EpisodeThemes{};
    return std::unexpected(times.error());
  }
  return aniskip_themes(*times, length_s);
}

}  // namespace kirari::app::play
