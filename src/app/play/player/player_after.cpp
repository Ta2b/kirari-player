// Ce qui fait rouvrir la chaîne après sa boucle : le contrat est dans player_after.h.
#include "app/play/player/player_after.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

#include "app/play/player/pumped_task.h"
#include "app/play/session/episode_name.h"
#include "app/play/ui/recent_list.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// Les E/S du dossier de la vidéo (fichier qui grandit, épisode suivant) : au-delà, laissées à leur sort, la
// lecture continue comme si elles n'avaient rien trouvé.
constexpr std::chrono::milliseconds kFolderIoLimit{5000};
// Une source qui change de taille 4 fois en une minute est refusée : la chaîne se rouvrirait sans fin.
constexpr std::int64_t kResizeWindowUs = 60'000'000;
constexpr std::size_t kResizesRefused = 4;

}  // namespace

void plan_follow_up(Player& p, Chain& chain, const Session& session, const GrowingFile& opened_file,
                    std::optional<Refusal>& failure) {
  const auto log = log_channel("app");
  // La source a changé de taille en cours de lecture : la chaîne se rouvre à la nouvelle taille, au même
  // endroit ; au-delà de 4 réouvertures par minute, c'est un refus.
  if (session.resize_asked() && !chain.reopen && !failure) {
    std::deque<std::int64_t>& resizes = p.resizes;
    const std::int64_t now = host_now_us();
    while (!resizes.empty() && now - resizes.front() > kResizeWindowUs) resizes.pop_front();
    if (resizes.size() >= kResizesRefused) {
      failure = Refusal{RefusalCode::SourceResized, "la source change de taille trop souvent"};
    } else {
      resizes.push_back(now);
      log->info("la source a changé de taille : réouverture de la chaîne");
      chain.reopen = chain.running;
    }
  }
  // B13-10, B29-08, B31-12 : l'attente du fichier qui grandit et le parcours du dossier se font hors du
  // thread de la fenêtre, pompée, et bornés (un NAS lent ou muet ne la gèle pas).
  if (!chain.reopen && !failure && !session.quit_asked() &&
      run_pumped_for<bool>("growing-file", kFolderIoLimit, true, [file = p.options.file, opened_file] {
        return opened_file.grew(file);
      }).value_or(false)) {
    log->info("le fichier grandit encore : relu au même endroit");
    chain.reopen = chain.running;  // A29-03 : comme une réouverture de la chaîne, pistes gardées
  }
  // Fin de la vidéo, sans demande de quitter : l'épisode suivant du dossier, si le réglage le veut.
  if (!chain.reopen && !failure && !session.quit_asked() && !p.options.bench_out &&
      chain.running.autoplay_next && !p.options.file.empty()) {
    if (const auto next = run_pumped_for<std::optional<std::filesystem::path>>(
                              "next-episode", kFolderIoLimit, true,
                              [file = p.options.file] { return sibling_episode(file, 1); })
                              .value_or(std::nullopt)) {
      log->info("épisode suivant : {}", core::to_utf8(next->filename()));
      chain.next_file = *next;
      chain.reopen = chain.running;
    }
  }
}

// Les voisins du dossier se lisent hors du thread de la fenêtre, bornés comme à la fin de la vidéo. L'épisode
// suivant s'annonce à la fin seulement si la lecture enchaînée le lancera.
void announce_episodes(Player& p, const Chain& chain) {
  if (p.options.file.empty() || p.options.bench_out) {
    p.ui.set_next_title({});
    p.ui.set_episodes({}, {});
    p.ui.set_next_file(std::nullopt, {});
    p.themes.reset();
    return;
  }
  const auto neighbour = [&](int direction) {
    return run_pumped_for<std::optional<std::filesystem::path>>(
               "episode-neighbour", kFolderIoLimit, true,
               [file = p.options.file, direction] { return sibling_episode(file, direction); })
        .value_or(std::nullopt);
  };
  const std::optional<std::filesystem::path> next = neighbour(1);
  const std::optional<std::filesystem::path> previous = neighbour(-1);
  const std::string next_title = next ? recent_title(*next) : std::string();
  p.ui.set_next_title(chain.running.autoplay_next ? next_title : std::string());
  p.ui.set_episodes(previous ? recent_title(*previous) : std::string(), next_title);
  p.ui.set_next_file(next, p.settings_path.parent_path() / "themes.tsv");
  // Les génériques se comparent à un épisode de la même série : dans un dossier mélangé, le fichier d'à côté
  // est une autre série ou un film, sans passage commun.
  const std::optional<std::filesystem::path> sibling = next ? next : previous;
  p.theme_neighbour =
      sibling && same_series(p.options.file, *sibling) ? sibling : std::optional<std::filesystem::path>{};
  if (p.themes && p.themes->file() != p.options.file) p.themes.reset();  // la même vidéo la garde
}

void follow_series(Player& p, const Chain& chain) {
  const bool wanted = (chain.running.online_themes || chain.running.animethemes || chain.running.discord ||
                       chain.running.anilist_list || chain.running.mal_list) &&
                      !p.options.file.empty() && !p.options.bench_out;
  if (!wanted) {
    p.series.reset();
    return;
  }
  if (!p.series || p.series->file() != p.options.file)
    p.series = std::make_shared<SeriesLookup>(p.options.file);
}

void follow_lists(Player& p, const Chain& chain) {
  const bool wanted = chain.running.anilist_list || chain.running.mal_list;
  if (!wanted && !p.lists) return;
  if (!p.lists) {
    p.lists = std::make_shared<ListTracker>(p.settings_path.parent_path());
    p.ui.set_lists(p.lists);
  }
  const ControlsView view = chain.session.view();
  p.lists->follow({.file = p.series ? p.series->file() : std::filesystem::path(),
                   .name = p.series ? p.series->name() : std::nullopt,
                   .position_us = view.position_us,
                   .duration_us = view.duration_us,
                   .anilist = chain.running.anilist_list,
                   .mal = chain.running.mal_list});
  for (const ListSent& sent : p.lists->take_sent()) {
    const char* service = sent.service == ListService::AniList ? "AniList" : "MyAnimeList";
    p.ui.controls().notify(
        sent.signed_out
            ? i18n::ui_tr_format("{}: the key was refused, connect again in the settings", service)
        : sent.completed ? i18n::ui_tr_format("{}: series completed", service)
                         : i18n::ui_tr_format("{}: episode {} marked as watched", service, sent.progress),
        host_now_us());
  }
}

void follow_discord(Player& p, const Chain& chain) {
  if (!chain.running.discord || !p.series) {
    p.discord.show(std::nullopt);
    return;
  }
  const ControlsView view = chain.session.view();
  DiscordShown shown{.lines =
                         discord_lines(p.options.file, p.series->name(), p.series->series(), view.paused)};
  // Le temps restant que Discord compte seul : le début et la fin de l'épisode en heure Unix, à cette
  // position.
  if (!view.paused && view.position_us != kNoPts && view.duration_us > 0) {
    const std::int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count();
    shown.start_ms = now_ms - view.position_us / 1000;
    shown.end_ms = *shown.start_ms + view.duration_us / 1000;
  }
  p.discord.show(std::move(shown));
}

void follow_themes(Player& p, Chain& chain) {
  // Les réglages s'appliquent en direct : allumée pendant la lecture, ou avec AniSkip en plus, la recherche
  // (re)part au tour suivant, et son résultat remplace le précédent.
  const ThemeSources sources{.compare = chain.running.skip_button,
                             .aniskip = chain.running.online_themes,
                             .animethemes = chain.running.animethemes};
  if (p.themes && p.themes->sources() != sources) p.themes.reset();
  const MissingThemes missing = themes_missing_from(chain.session.file_chapters());
  if (!p.themes && (sources.compare || sources.aniskip || sources.animethemes) && !p.options.file.empty() &&
      !p.options.bench_out && missing.any())
    p.themes = std::make_unique<ThemeFinder>(p.options.file, p.theme_neighbour,
                                             p.settings_path.parent_path() / "themes.tsv", sources,
                                             chain.session.view().duration_us, p.series);
  if (!p.themes) return;
  p.themes->follow_playback(chain.session.stats().dropped + chain.session.stats().missing);
  if (auto found = p.themes->result()) {
    const EpisodeThemes kept = keep_missing(*found, missing);
    if (kept != chain.session.themes()) chain.session.set_themes(kept);
  }
}

}  // namespace kirari::app::play
