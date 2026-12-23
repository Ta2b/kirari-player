// Theme search in the background (theme_finder.h).
#include "app/play/session/theme_finder.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <utility>

#include "app/play/session/animethemes.h"
#include "app/play/session/aniskip.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/theme_cache.h"
#include "app/play/session/theme_search.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// The wait for the series before asking AniSkip, before the comparison: beyond it, the network is probably
// missing, and the comparison must not wait for it.
constexpr std::chrono::milliseconds kSeriesPatience{10'000};

std::string span_text(const std::optional<ThemeRange>& range) {
  if (!range) return "nothing";
  return std::format("{:.1f}–{:.1f} s", static_cast<double>(range->start_us) / 1e6,
                     static_cast<double>(range->end_us) / 1e6);
}

// A read of the neighbouring episode, at the same time as this one's. On a thread of its own, never through
// start_task: reading an episode puts its thread in background mode for good (open_audio), and Windows stops
// the process when a thread returns to its pool in that mode (STATUS_CALLBACK_RETURNED_PRI_BACK).
template <class T>
class NeighbourRead {
 public:
  template <class Read>
  explicit NeighbourRead(Read read) {
    thread_ = background_thread("theme neighbour", [this, read = std::move(read)](
                                                       const std::stop_token&) mutable { result_ = read(); });
  }

  std::expected<T, Refusal> joined() {
    if (thread_.joinable()) thread_.join();
    return std::move(result_);
  }

 private:
  // What stays if the thread is refused or its body throws: background_thread has logged why.
  std::expected<T, Refusal> result_ =
      std::unexpected(Refusal{RefusalCode::ThreadFailed, "themes: neighbouring episode not read"});
  std::jthread thread_;
};

}  // namespace

ThemeFinder::ThemeFinder(std::filesystem::path file, std::optional<std::filesystem::path> neighbour,
                         std::filesystem::path store, ThemeSources sources, std::int64_t duration_us,
                         std::shared_ptr<SeriesLookup> series)
    : file_(std::move(file)),
      store_(std::move(store)),
      sources_(sources),
      duration_us_(duration_us),
      series_(std::move(series)) {
  thread_ = background_thread("themes", [this, exited = exited_, neighbour = std::move(neighbour)](
                                            const std::stop_token& stop) mutable {
    const ExitFlag::Mark mark = exited.mark();
    run(stop, std::move(neighbour));
  });
}

ThemeFinder::~ThemeFinder() {
  thread_.request_stop();
}

void ThemeFinderRetire::operator()(ThemeFinder* finder) const {
  std::jthread thread = std::move(finder->thread_);
  const std::function<bool()> finished = finder->exited_.finished();
  stop_or_abandon("themes", std::move(thread), finished, std::shared_ptr<const ThemeFinder>(finder));
}

std::optional<EpisodeThemes> ThemeFinder::result() {
  const std::scoped_lock lock(mutex_);
  return found_;
}

namespace {

// What themes is missing, taken from found; true if something was added.
bool fill(EpisodeThemes& themes, const EpisodeThemes& found) {
  const bool added = (!themes.opening && found.opening) || (!themes.ending && found.ending);
  if (!themes.opening) themes.opening = found.opening;
  if (!themes.ending) themes.ending = found.ending;
  return added;
}

bool complete(const EpisodeThemes& themes) {
  return themes.opening && themes.ending;
}

}  // namespace

// --- Comparison with the neighbouring episode ---

std::optional<EpisodeThemes> ThemeFinder::compare(const std::stop_token& stop,
                                                  const std::filesystem::path& neighbour,
                                                  const EpisodeThemes& known) {
  // In the order the viewer needs them: the starts first, the opening announced as soon as it is found
  // (publish); the middle of this episode only if it is missing (opening played late); then the ends; the
  // neighbour's middle last. Komi-san 01: the opening in a little over a minute instead of three.
  const auto failed = [&](const Refusal& why, const std::filesystem::path& file) {
    log_channel("app")->info("themes: {} ({})", why.detail, core::to_utf8(file.filename()));
    return std::nullopt;
  };
  // The two files are read at the same time, each on its background thread: on an SSD, two reads go nearly
  // twice as fast as one.
  NeighbourRead<EpisodeAudio> their_head([&] { return read_episode_head(neighbour, stop, &late_frames_); });
  auto mine = read_episode_head(file_, stop, &late_frames_);
  auto theirs = their_head.joined();
  if (!mine) return failed(mine.error(), file_);
  if (!theirs) return failed(theirs.error(), neighbour);
  ThemePair pair;
  compare_heads(pair, *mine, *theirs, stop);
  std::optional<audio::Fingerprint> my_middle;
  const auto read_my_middle = [&] {
    if (my_middle) return true;
    auto read = read_episode_middle(file_, *mine, stop, &late_frames_);
    if (read) my_middle = std::move(*read);
    return my_middle.has_value();
  };
  if (!pair.first.opening && !stop.stop_requested() && read_my_middle() && my_middle)
    complete_from_middle(pair, *mine, *theirs, *my_middle, true, stop);
  fill(pair.first, known);
  publish(pair.first, true, false);
  NeighbourRead<void> their_tail([&] { return read_episode_tail(neighbour, *theirs, stop, &late_frames_); });
  const auto my_tail = read_episode_tail(file_, *mine, stop, &late_frames_);
  const auto their_read = their_tail.joined();
  if (!my_tail) return failed(my_tail.error(), file_);
  mine_ = *mine;
  if (!their_read) return failed(their_read.error(), neighbour);
  compare_tails(pair, *mine, *theirs, stop);
  if (!pair.first.ending && !stop.stop_requested() && read_my_middle() && my_middle)
    complete_from_middle(pair, *mine, *theirs, *my_middle, true, stop);
  if ((!pair.first.opening || !pair.first.ending) && !stop.stop_requested()) {
    if (auto their_middle = read_episode_middle(neighbour, *theirs, stop, &late_frames_))
      complete_from_middle(pair, *mine, *theirs, *their_middle, false, stop);
  }
  if (stop.stop_requested()) return std::nullopt;
  log_channel("app")->info("themes compared with {}: opening {}, ending {}",
                           core::to_utf8(neighbour.filename()), span_text(pair.first.opening),
                           span_text(pair.first.ending));
  if (auto kept = remember_neighbour_themes(store_, neighbour, pair.second); !kept)
    log_channel("app")->warn("themes: {}", kept.error().detail);
  return pair.first;
}

void ThemeFinder::publish(const EpisodeThemes& themes, bool keep, bool finished) {
  if (!themes.opening && !themes.ending && !finished) return;
  if (keep) {
    // Kept as soon as it is found: a video closed then reopened does not search a second time.
    log_channel("app")->info("themes found: opening {}, ending {}", span_text(themes.opening),
                             span_text(themes.ending));
    if (auto kept = remember_themes(store_, file_, themes, finished); !kept)
      log_channel("app")->warn("themes: {}", kept.error().detail);
  }
  const std::scoped_lock lock(mutex_);
  found_ = themes;
}

// --- Online, for what is missing ---

bool ThemeFinder::complete_online(const std::stop_token& stop, EpisodeThemes& themes,
                                  std::optional<std::chrono::milliseconds> patience) {
  const std::optional<EpisodeName> name = series_ ? series_->name() : std::nullopt;
  // The databases number a special apart: its number would bring the times of an episode of the series.
  if (!name || name->special) {
    log_channel("app")->info("online themes: no title or episode read in the name");
    return false;
  }
  // The series can arrive late: the network back during an episode (series_lookup.h).
  const std::optional<FoundSeries> found =
      patience ? series_->wait_for(stop, *patience) : series_->wait(stop);
  if (stop.stop_requested()) return false;
  const std::optional<int> mal = found ? found->series.mal_id : std::nullopt;
  const std::optional<int> episode = found ? found->episode : std::nullopt;
  if (!mal || !episode) {
    if (!patience) {
      const std::string_view missing = mal ? "of an unknown season" : "without a MyAnimeList id";
      log_channel("app")->info("online themes: \"{}\" {}", series_search(*name),
                               found ? missing : "unknown to AniList");
    }
    return false;
  }
  bool added = sources_.aniskip && !aniskip_asked_ && complete_from_aniskip(stop, *mal, *episode, themes);
  const MissingThemes wanted{.opening = animethemes_left_.opening && !themes.opening,
                             .ending = animethemes_left_.ending && !themes.ending};
  if (sources_.animethemes && wanted.any() && !stop.stop_requested())
    added = complete_from_animethemes(stop, *mal, *episode, wanted, themes) || added;
  return added;
}

bool ThemeFinder::complete_from_aniskip(const std::stop_token& stop, int mal_id, int episode,
                                        EpisodeThemes& themes) {
  aniskip_asked_ = true;
  auto asked = ask_aniskip(mal_id, episode, duration_us_, stop);
  if (!asked) {
    log_channel("app")->info("AniSkip: {}", asked.error().detail);
    // No answer (an unknown episode is an empty answer): asked again later, like the series.
    aniskip_asked_ = false;
    outage_ = asked.error().code != RefusalCode::Cancelled;
    return false;
  }
  log_channel("app")->info("AniSkip, episode {}: opening {}, ending {}", episode, span_text(asked->opening),
                           span_text(asked->ending));
  return fill(themes, *asked);
}

bool ThemeFinder::complete_from_animethemes(const std::stop_token& stop, int mal_id, int episode,
                                            MissingThemes wanted, EpisodeThemes& themes) {
  if (!mine_) {
    auto mine = read_episode_audio(file_, stop, &late_frames_);
    if (!mine) {
      log_channel("app")->info("AnimeThemes: {}", mine.error().detail);
      return false;
    }
    mine_ = std::move(*mine);
  }
  const HeardThemes heard =
      ask_animethemes(mal_id, episode, wanted, *mine_, store_.parent_path() / "themes-audio", stop);
  animethemes_left_ = heard.left;
  if (heard.refused) {
    log_channel("app")->info("AnimeThemes: {}", heard.refused->detail);
    outage_ = heard.refused->code != RefusalCode::Cancelled;
  }
  log_channel("app")->info("AnimeThemes, episode {}: opening {}, ending {}", episode,
                           span_text(heard.themes.opening), span_text(heard.themes.ending));
  return fill(themes, heard.themes);
}

// Online before the comparison: AniSkip answers in one request, AnimeThemes in a few MB and the reading of
// this episode alone, when the comparison reads two episodes; and both know a theme specific to one episode,
// which the comparison cannot see. The comparison stays the last resort, and the only one without network.
// The series is only awaited briefly here; without an answer, the comparison goes first and the network is
// asked again afterwards, without a limit.
bool ThemeFinder::ask_online_first(const std::stop_token& stop, std::optional<EpisodeThemes>& themes) {
  if ((!sources_.aniskip && !sources_.animethemes) || duration_us_ <= 0 || (themes && complete(*themes)))
    return false;
  EpisodeThemes asked = themes.value_or(EpisodeThemes{});
  if (!complete_online(stop, asked, kSeriesPatience)) return false;
  themes = asked;
  publish(asked, true, complete(asked));
  return true;
}

// What the memory, AniSkip and AnimeThemes did not give, through the comparison with the neighbour; true if
// added.
bool ThemeFinder::compare_missing(const std::stop_token& stop, const std::filesystem::path& neighbour,
                                  std::optional<EpisodeThemes>& themes) {
  if ((themes && complete(*themes)) || stop.stop_requested()) return false;
  const std::optional<EpisodeThemes> compared = compare(stop, neighbour, themes.value_or(EpisodeThemes{}));
  if (!compared) return false;
  compared_ = true;
  EpisodeThemes merged = themes.value_or(EpisodeThemes{});
  const bool added = fill(merged, *compared) || !themes;
  themes = merged;
  return added;
}

// A request without an answer (the network down for a moment) is asked again, spaced out like the series
// search, as long as the video stays open; true if it added a theme. Each addition is announced at once: one
// source back while the other stays down still gives its theme.
bool ThemeFinder::retry_online(const std::stop_token& stop, EpisodeThemes& themes) {
  bool added = false;
  for (int failures = 1; outage_ && !complete(themes) && !stop.stop_requested(); ++failures) {
    outage_ = false;
    std::mutex mutex;
    std::condition_variable_any woken;
    std::unique_lock lock(mutex);
    if (woken.wait_for(lock, stop, series_retry_delay(failures), [] { return false; }) ||
        stop.stop_requested())
      break;
    lock.unlock();
    if (complete_online(stop, themes, std::nullopt)) {
      added = true;
      publish(themes, true, false);
    }
  }
  return added;
}

void ThemeFinder::run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour) {
  // A reopened episode takes back what was kept, even half of it (the video closed before the end of the
  // search): it is announced at once, and only what is missing is still searched.
  const std::optional<CachedThemes> cached = cached_search(store_, file_);
  std::optional<EpisodeThemes> themes = cached ? std::optional<EpisodeThemes>(cached->themes) : std::nullopt;
  if (themes) publish(*themes, false);
  const bool unfinished = !cached || !cached->finished;
  bool fresh = unfinished && ask_online_first(stop, themes);
  // What the comparison found is announced and kept before any wait for the network below, which has no
  // limit: offline, the ending it found would otherwise never be shown.
  if (unfinished && sources_.compare && neighbour && compare_missing(stop, *neighbour, themes) && themes) {
    fresh = true;
    publish(*themes, true, false);
  }
  const bool online = sources_.aniskip || sources_.animethemes;
  if (online && duration_us_ > 0 && (!themes || !complete(*themes)) && !stop.stop_requested()) {
    EpisodeThemes completed = themes.value_or(EpisodeThemes{});
    // An empty answer is not kept: the database may learn it later.
    if (complete_online(stop, completed, std::nullopt)) {
      themes = completed;
      fresh = true;
      publish(completed, true, false);
    }
    if (retry_online(stop, completed)) {
      themes = completed;
      fresh = true;
    }
  }
  if (!themes || stop.stop_requested()) return;
  // Without the comparison (no neighbour yet, or one still being downloaded), what is missing is searched
  // again at the next opening.
  const bool finished = !unfinished || compared_ || complete(*themes);
  if (fresh || (cached && finished != cached->finished)) publish(*themes, true, finished);
}

}  // namespace kirari::app::play
