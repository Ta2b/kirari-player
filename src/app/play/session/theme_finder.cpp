// Recherche des génériques en fond (theme_finder.h).
#include "app/play/session/theme_finder.h"

#include <chrono>
#include <future>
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

// L'attente de la série avant de demander AniSkip, avant la comparaison : au-delà, le réseau manque sans
// doute, et la comparaison ne doit pas l'attendre.
constexpr std::chrono::milliseconds kSeriesPatience{10'000};

std::string span_text(const std::optional<ThemeRange>& range) {
  if (!range) return "rien";
  return std::format("{:.1f}–{:.1f} s", static_cast<double>(range->start_us) / 1e6,
                     static_cast<double>(range->end_us) / 1e6);
}

}  // namespace

ThemeFinder::ThemeFinder(std::filesystem::path file, std::optional<std::filesystem::path> neighbour,
                         std::filesystem::path store, ThemeSources sources, std::int64_t duration_us,
                         std::shared_ptr<SeriesLookup> series)
    : file_(std::move(file)),
      store_(std::move(store)),
      sources_(sources),
      duration_us_(duration_us),
      series_(std::move(series)) {
  thread_ = background_thread("generiques",
                              [this, neighbour = std::move(neighbour)](const std::stop_token& stop) mutable {
                                run(stop, std::move(neighbour));
                              });
}

ThemeFinder::~ThemeFinder() {
  thread_.request_stop();
}

std::optional<EpisodeThemes> ThemeFinder::result() {
  const std::scoped_lock lock(mutex_);
  return found_;
}

namespace {

// Ce qui manque à themes pris dans found ; vrai si quelque chose a été ajouté.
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

// --- Comparaison avec l'épisode voisin ---

std::optional<EpisodeThemes> ThemeFinder::compare(const std::stop_token& stop,
                                                  const std::filesystem::path& neighbour,
                                                  const EpisodeThemes& known) {
  // Dans l'ordre où le spectateur en a besoin : les débuts d'abord, l'opening dit dès qu'il est trouvé
  // (publish) ; le milieu de cet épisode seulement s'il manque (opening joué tard) ; puis les fins ; le
  // milieu du voisin en dernier. Komi-san 01 : l'opening en un peu plus d'une minute au lieu de trois.
  const auto failed = [&](const Refusal& why, const std::filesystem::path& file) {
    log_channel("app")->info("génériques : {} ({})", why.detail, core::to_utf8(file.filename()));
    return std::nullopt;
  };
  // Les deux fichiers se lisent en même temps, chacun sur son thread de fond : sur un SSD, deux lectures
  // vont près de deux fois plus vite qu'une.
  auto their_head =
      std::async(std::launch::async, [&] { return read_episode_head(neighbour, stop, &late_frames_); });
  auto mine = read_episode_head(file_, stop, &late_frames_);
  auto theirs = their_head.get();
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
  auto their_tail = std::async(std::launch::async,
                               [&] { return read_episode_tail(neighbour, *theirs, stop, &late_frames_); });
  const auto my_tail = read_episode_tail(file_, *mine, stop, &late_frames_);
  const auto their_read = their_tail.get();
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
  log_channel("app")->info("génériques comparés à {} : opening {}, ending {}",
                           core::to_utf8(neighbour.filename()), span_text(pair.first.opening),
                           span_text(pair.first.ending));
  if (auto kept = remember_neighbour_themes(store_, neighbour, pair.second); !kept)
    log_channel("app")->warn("génériques : {}", kept.error().detail);
  return pair.first;
}

void ThemeFinder::publish(const EpisodeThemes& themes, bool keep, bool finished) {
  if (!themes.opening && !themes.ending && !finished) return;
  if (keep) {
    // Gardé dès qu'il est trouvé : une vidéo fermée puis rouverte ne cherche pas une seconde fois.
    log_channel("app")->info("génériques trouvés : opening {}, ending {}", span_text(themes.opening),
                             span_text(themes.ending));
    if (auto kept = remember_themes(store_, file_, themes, finished); !kept)
      log_channel("app")->warn("génériques : {}", kept.error().detail);
  }
  const std::scoped_lock lock(mutex_);
  found_ = themes;
}

// --- En ligne, pour ce qui manque ---

bool ThemeFinder::complete_online(const std::stop_token& stop, EpisodeThemes& themes,
                                  std::optional<std::chrono::milliseconds> patience) {
  const std::optional<EpisodeName> name = series_ ? series_->name() : std::nullopt;
  if (!name) {
    log_channel("app")->info("génériques en ligne : pas de titre ni d'épisode lus dans le nom");
    return false;
  }
  // La série peut arriver tard : le réseau revenu en cours d'épisode (series_lookup.h).
  const std::optional<AniListSeries> found =
      patience ? series_->wait_for(stop, *patience) : series_->wait(stop);
  if (stop.stop_requested()) return false;
  const std::optional<int> mal = found ? found->mal_id : std::nullopt;
  if (!mal) {
    if (!patience)
      log_channel("app")->info("génériques en ligne : « {} » {}", series_search(*name),
                               found ? "sans identifiant MyAnimeList" : "inconnu d'AniList");
    return false;
  }
  bool added = sources_.aniskip && !aniskip_asked_ && complete_from_aniskip(stop, *name, *mal, themes);
  if (sources_.animethemes && !animethemes_asked_ && !complete(themes) && !stop.stop_requested())
    added = complete_from_animethemes(stop, *mal, name->episode, themes) || added;
  return added;
}

bool ThemeFinder::complete_from_aniskip(const std::stop_token& stop, const EpisodeName& name, int mal_id,
                                        EpisodeThemes& themes) {
  aniskip_asked_ = true;
  auto asked = ask_aniskip(mal_id, name.episode, duration_us_, stop);
  if (!asked) {
    log_channel("app")->info("AniSkip : {}", asked.error().detail);
    return false;
  }
  log_channel("app")->info("AniSkip, {} épisode {} : opening {}, ending {}", series_search(name),
                           name.episode, span_text(asked->opening), span_text(asked->ending));
  return fill(themes, *asked);
}

bool ThemeFinder::complete_from_animethemes(const std::stop_token& stop, int mal_id, int episode,
                                            EpisodeThemes& themes) {
  if (!mine_) {
    auto mine = read_episode_audio(file_, stop, &late_frames_);
    if (!mine) {
      log_channel("app")->info("AnimeThemes : {}", mine.error().detail);
      return false;
    }
    mine_ = std::move(*mine);
  }
  animethemes_asked_ = true;
  auto found = ask_animethemes(mal_id, episode, *mine_, store_.parent_path() / "themes-audio", stop);
  if (!found) {
    log_channel("app")->info("AnimeThemes : {}", found.error().detail);
    return false;
  }
  log_channel("app")->info("AnimeThemes, épisode {} : opening {}, ending {}", episode,
                           span_text(found->opening), span_text(found->ending));
  return fill(themes, *found);
}

// En ligne avant la comparaison : AniSkip répond en une requête, AnimeThemes en quelques Mo et la lecture
// de cet épisode seul, quand la comparaison lit deux épisodes ; et l'un comme l'autre connaissent un
// générique propre à un épisode, que la comparaison ne peut pas voir. La comparaison reste le dernier
// recours, et le seul sans réseau. La série n'est attendue que peu de temps ici ; sans réponse, la
// comparaison passe d'abord et le réseau est redemandé après, sans limite.
bool ThemeFinder::ask_online_first(const std::stop_token& stop, std::optional<EpisodeThemes>& themes) {
  if ((!sources_.aniskip && !sources_.animethemes) || duration_us_ <= 0 || (themes && complete(*themes)))
    return false;
  EpisodeThemes asked = themes.value_or(EpisodeThemes{});
  if (!complete_online(stop, asked, kSeriesPatience)) return false;
  themes = asked;
  publish(asked, true, complete(asked));
  return true;
}

// Ce que la mémoire, AniSkip et AnimeThemes n'ont pas donné, par la comparaison avec le voisin ; vrai si
// ajouté.
bool ThemeFinder::compare_missing(const std::stop_token& stop, const std::filesystem::path& neighbour,
                                  std::optional<EpisodeThemes>& themes) {
  if ((themes && complete(*themes)) || stop.stop_requested()) return false;
  const std::optional<EpisodeThemes> compared = compare(stop, neighbour, themes.value_or(EpisodeThemes{}));
  if (!compared) return false;
  EpisodeThemes merged = themes.value_or(EpisodeThemes{});
  const bool added = fill(merged, *compared) || !themes;
  themes = merged;
  return added;
}

void ThemeFinder::run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour) {
  // Un épisode rouvert reprend ce qui a été gardé, même à moitié (la vidéo fermée avant la fin de la
  // recherche) : il est dit tout de suite, et seul ce qui manque se cherche encore.
  const std::optional<CachedThemes> cached = cached_search(store_, file_);
  std::optional<EpisodeThemes> themes = cached ? std::optional<EpisodeThemes>(cached->themes) : std::nullopt;
  if (themes) publish(*themes, false);
  const bool unfinished = !cached || !cached->finished;
  bool fresh = unfinished && ask_online_first(stop, themes);
  if (unfinished && sources_.compare && neighbour) fresh = compare_missing(stop, *neighbour, themes) || fresh;
  const bool online = sources_.aniskip || sources_.animethemes;
  if (online && duration_us_ > 0 && (!themes || !complete(*themes)) && !stop.stop_requested()) {
    EpisodeThemes completed = themes.value_or(EpisodeThemes{});
    // Une réponse vide n'est pas gardée : la base peut l'apprendre plus tard.
    if (complete_online(stop, completed, std::nullopt)) {
      themes = completed;
      fresh = true;
    }
  }
  if (!themes || stop.stop_requested()) return;
  if (fresh || (cached && !cached->finished)) publish(*themes, true, true);
}

}  // namespace kirari::app::play
