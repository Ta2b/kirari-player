// Recherche des génériques en fond (theme_finder.h).
#include "app/play/session/theme_finder.h"

#include <future>
#include <utility>

#include "app/play/session/animethemes.h"
#include "app/play/session/aniskip.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/theme_cache.h"
#include "app/play/session/theme_search.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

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
  thread_ = std::jthread([this, neighbour = std::move(neighbour)](const std::stop_token& stop) mutable {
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
                                                  const std::filesystem::path& neighbour) {
  // Dans l'ordre où le spectateur en a besoin : les débuts d'abord, l'opening dit dès qu'il est trouvé
  // (publish) ; le milieu de cet épisode seulement s'il manque (opening joué tard) ; puis les fins ; le
  // milieu du voisin en dernier. Komi-san 01 : l'opening en un peu plus d'une minute au lieu de trois.
  const auto failed = [&](const Refusal& why, const std::filesystem::path& file) {
    log_channel("app")->info("génériques : {} ({})", why.detail, core::to_utf8(file.filename()));
    return std::nullopt;
  };
  // Les deux fichiers se lisent en même temps, chacun sur son thread de fond : sur un SSD, deux lectures
  // vont près de deux fois plus vite qu'une.
  // Le son de cet épisode est peut-être déjà lu (AnimeThemes, plus tôt) : seul le voisin se lit alors.
  auto their_head =
      std::async(std::launch::async, [&] { return read_episode_head(neighbour, stop, &late_frames_); });
  auto mine =
      mine_ ? std::expected<EpisodeAudio, Refusal>(*mine_) : read_episode_head(file_, stop, &late_frames_);
  auto theirs = their_head.get();
  if (!mine) return failed(mine.error(), file_);
  if (!theirs) return failed(theirs.error(), neighbour);
  ThemePair pair;
  compare_heads(pair, *mine, *theirs, stop);
  if (!pair.first.opening && !stop.stop_requested())
    if (const audio::Fingerprint* middle = my_middle(stop, *mine))
      complete_from_middle(pair, *mine, *theirs, *middle, true, stop);
  publish(pair.first, true, false);
  auto their_tail = std::async(std::launch::async,
                               [&] { return read_episode_tail(neighbour, *theirs, stop, &late_frames_); });
  const auto my_tail =
      mine_ ? std::expected<void, Refusal>{} : read_episode_tail(file_, *mine, stop, &late_frames_);
  const auto their_read = their_tail.get();
  if (!my_tail) return failed(my_tail.error(), file_);
  mine_ = *mine;
  if (!their_read) return failed(their_read.error(), neighbour);
  compare_tails(pair, *mine, *theirs, stop);
  if (!pair.first.ending && !stop.stop_requested())
    if (const audio::Fingerprint* middle = my_middle(stop, *mine))
      complete_from_middle(pair, *mine, *theirs, *middle, true, stop);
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

const audio::Fingerprint* ThemeFinder::my_middle(const std::stop_token& stop, const EpisodeAudio& mine) {
  if (!my_middle_ && !stop.stop_requested()) {
    auto read = read_episode_middle(file_, mine, stop, &late_frames_);
    if (!read) {
      log_channel("app")->info("génériques, milieu de l'épisode : {}", read.error().detail);
      return nullptr;
    }
    my_middle_ = std::move(*read);
  }
  return my_middle_ ? &*my_middle_ : nullptr;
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

bool ThemeFinder::complete_online(const std::stop_token& stop, EpisodeThemes& themes, bool patient) {
  const std::optional<EpisodeName> name = series_ ? series_->name() : std::nullopt;
  if (!name) {
    log_channel("app")->info("génériques en ligne : pas de titre ni d'épisode lus dans le nom");
    return false;
  }
  const std::string search = series_search(*name);
  // La série peut arriver tard : le réseau revenu en cours d'épisode (series_lookup.h). Sans patient,
  // l'attente est bornée : hors ligne, la comparaison locale prend le relais (online_waiting_), et l'on
  // revient ici ensuite, patient cette fois.
  std::optional<AniListSeries> found;
  if (patient) {
    found = series_->wait(stop);
  } else if (auto answered = series_->wait_for(stop, kOnlineWait)) {
    found = std::move(*answered);
  } else {
    online_waiting_ = true;
    log_channel("app")->info(
        "génériques en ligne : pas de réponse d'AniList en {} s, comparaison locale d'abord",
        kOnlineWait.count());
    return false;
  }
  if (stop.stop_requested()) return false;
  const std::optional<int> mal = found ? found->mal_id : std::nullopt;
  if (!mal) {
    log_channel("app")->info("génériques en ligne : « {} » {}", search,
                             found ? "sans identifiant MyAnimeList" : "inconnu d'AniList");
    return false;
  }
  bool added = false;
  if (sources_.aniskip) {
    auto asked = ask_aniskip(*mal, name->episode, duration_us_, stop);
    if (asked) {
      log_channel("app")->info("AniSkip, {} épisode {} : opening {}, ending {}", search, name->episode,
                               span_text(asked->opening), span_text(asked->ending));
      added = fill(themes, *asked);
    } else {
      log_channel("app")->info("AniSkip : {}", asked.error().detail);
    }
  }
  if (sources_.animethemes && !complete(themes) && !stop.stop_requested())
    added = complete_from_animethemes(stop, *mal, name->episode, themes) || added;
  return added;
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
  const MiddleReader middle = [&]() { return my_middle(stop, *mine_); };
  auto found = ask_animethemes(mal_id, episode, *mine_, middle, store_.parent_path() / "themes-audio", stop);
  if (!found) {
    log_channel("app")->info("AnimeThemes : {}", found.error().detail);
    return false;
  }
  log_channel("app")->info("AnimeThemes, épisode {} : opening {}, ending {}", episode,
                           span_text(found->opening), span_text(found->ending));
  return fill(themes, *found);
}

void ThemeFinder::run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour) {
  // Un épisode rouvert reprend ce qui a été gardé, même à moitié (la vidéo fermée avant la fin de la
  // recherche) : il est dit tout de suite, et seul ce qui manque se cherche encore.
  const std::optional<CachedThemes> cached = cached_search(store_, file_);
  EpisodeThemes themes = cached ? cached->themes : EpisodeThemes{};
  if (cached) publish(themes, false);
  if (cached && cached->finished) return;
  bool fresh = false;
  // En ligne d'abord (AniSkip, AnimeThemes) : plus juste et plus léger ; la comparaison des épisodes du
  // dossier en dernier recours, et hors ligne.
  const bool online = (sources_.aniskip || sources_.animethemes) && duration_us_ > 0;
  if (online && !complete(themes) && !stop.stop_requested() && complete_online(stop, themes, false)) {
    fresh = true;
    publish(themes, true, false);
  }
  if (!complete(themes) && sources_.compare && neighbour && !stop.stop_requested()) {
    if (const std::optional<EpisodeThemes> compared = compare(stop, *neighbour))
      fresh = fill(themes, *compared) || fresh;
  }
  if (online_waiting_ && !complete(themes) && !stop.stop_requested() && complete_online(stop, themes, true))
    fresh = true;
  if (stop.stop_requested()) return;
  if (fresh || !cached) publish(themes, true, true);
}

}  // namespace kirari::app::play
