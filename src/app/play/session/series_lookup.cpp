// The series of the current video, in the background (series_lookup.h).
#include "app/play/session/series_lookup.h"

#include <algorithm>
#include <format>
#include <utility>

#include "app/play/session/series_folders.h"
#include "app/play/session/series_match.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The series the user confirmed for this file.
std::optional<FoundSeries> confirmed_series(const std::filesystem::path& folders,
                                            const std::filesystem::path& file, const EpisodeName& name) {
  const std::optional<FolderSeries> kept = folder_series(folders, file.parent_path(), name);
  // A line kept without the title of a name holds for its whole folder, whatever the series of this file: the
  // lists take it, but nothing is shown to others nor skipped after it.
  if (!kept || !kept->track || kept->name_title.empty()) return std::nullopt;
  if (name.film && kept->episodes > 1) return std::nullopt;  // an extra of the series, or another film
  const int episode = name.episode - kept->offset.value_or(0);
  return FoundSeries{.series = {.title = kept->title,
                                .mal_id = kept->mal_id,
                                .id = kept->anilist_id,
                                .episodes = kept->episodes},
                     .episode = episode > 0 ? std::optional(episode) : std::nullopt};
}

// A number that counts from the first episode of the series, whatever the season written before it: "One
// Piece - S21E1085". No season is that long.
bool absolute_number(int episode, const AniListSeries& series) {
  constexpr int kLongestSeason = 200;
  return episode > kLongestSeason && (series.episodes == 0 || episode <= series.episodes);
}

// What a name is searched by, in order. The season first: a sequel is a series of its own there. The title
// and its year find the version that a longer franchise hides, and the title alone a series that is not cut
// by seasons.
std::vector<std::string> searches_of(const EpisodeName& name) {
  std::vector<std::string> searches{series_search(name)};
  if (name.year > 0) searches.push_back(std::format("{} ({})", name.title, name.year));
  if (searches.front() != name.title) searches.push_back(name.title);
  return searches;
}

}  // namespace

std::chrono::seconds series_retry_delay(int failures) {
  constexpr std::chrono::seconds kFirst{30};
  constexpr std::chrono::seconds kLongest{300};
  const int doubled = std::clamp(failures - 1, 0, 4);
  return std::min(kLongest, kFirst * (1 << doubled));
}

std::expected<std::vector<SeriesCandidate>, Refusal> series_candidates(const EpisodeName& name,
                                                                       const WebQueries& web,
                                                                       const std::stop_token& stop) {
  std::vector<SeriesCandidate> all;
  std::optional<SeriesMatch> match;
  const std::vector<std::string> searches = searches_of(name);
  for (const std::string& search : searches) {
    if (search != searches.front())
      log_channel("app")->info("AniList: \"{}\" not found surely, asking for \"{}\"", searches.front(),
                               search);
    auto found = ask_candidates(search, web, stop);
    if (!found) return found;
    for (SeriesCandidate& one : *found)
      if (!std::ranges::contains(all, one.series.id, [](const auto& c) { return c.series.id; }))
        all.push_back(std::move(one));
    match = match_series(name, all);
    if (match && match->sure) break;
  }
  // The closest first: the card of the lists proposes it.
  constexpr int kTwoCours = 26;
  if (match && (match->season_found || match->series.episodes == 0 || match->series.episodes > kTwoCours)) {
    const auto closest = std::ranges::find(all, match->series.id, [](const auto& c) { return c.series.id; });
    std::rotate(all.begin(), closest, closest + 1);
  } else if (match) {
    // Too short to hold the season of the name, which no title says: it is the first one. AniList puts the
    // next before it, among films and specials.
    std::ranges::stable_partition(all, [&](const SeriesCandidate& one) {
      return !one.adult && episodes_agree(one.series, name, name.season);
    });
  }
  return all;
}

SeriesLookup::SeriesLookup(std::filesystem::path file, std::filesystem::path folders, WebQueries web)
    : file_(std::move(file)),
      folders_(std::move(folders)),
      web_(std::move(web)),
      name_(file_episode_name(file_)) {
  if (!name_) {
    settled_ = true;
    return;
  }
  thread_ = background_thread("serie", [this](const std::stop_token& stop) { run(stop); });
}

SeriesLookup::~SeriesLookup() {
  thread_.request_stop();
}

std::optional<FoundSeries> SeriesLookup::series() const {
  const std::scoped_lock lock(mutex_);
  return series_;
}

std::optional<FoundSeries> SeriesLookup::wait(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, stop, [this] { return settled_; });
  return series_;
}

std::optional<FoundSeries> SeriesLookup::wait_for(const std::stop_token& stop,
                                                  std::chrono::milliseconds patience) {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, stop, patience, [this] { return settled_; });
  return series_;
}

void SeriesLookup::settle(std::optional<FoundSeries> found) {
  const std::scoped_lock lock(mutex_);
  series_ = std::move(found);
  settled_ = true;
  changed_.notify_all();
}

void SeriesLookup::run(const std::stop_token& stop) {
  if (!name_) return;
  if (auto confirmed = confirmed_series(folders_, file_, *name_)) {
    log_channel("app")->info("series: \"{}\", confirmed for the folder", confirmed->series.title);
    return settle(std::move(confirmed));
  }
  const std::string search = series_search(*name_);
  for (int failures = 0; !stop.stop_requested();) {
    const auto asked = series_candidates(*name_, web_, stop);
    if (asked) {
      const std::optional<SeriesMatch> match = match_series(*name_, *asked);
      if (!match) {
        log_channel("app")->info("AniList: \"{}\" unknown ({} other series)", search, asked->size());
        return settle(std::nullopt);
      }
      log_channel("app")->info("AniList: \"{}\" is \"{}\"{}", search, match->series.title,
                               match->season_found ? "" : ", season unknown");
      const bool numbered = match->season_found || absolute_number(name_->episode, match->series);
      return settle(FoundSeries{.series = match->series,
                                .episode = numbered ? std::optional(name_->episode) : std::nullopt});
    }
    if (asked.error().code == RefusalCode::Cancelled) return;
    const std::chrono::seconds delay = series_retry_delay(++failures);
    log_channel("app")->info("AniList: {}; retrying in {} s", asked.error().detail, delay.count());
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, stop, delay, [] { return false; });
  }
}

}  // namespace kirari::app::play
