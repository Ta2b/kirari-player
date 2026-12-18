// What makes the chain reopen after its loop: the contract is in player_after.h.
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
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

// The I/O of the video's folder (growing file, next episode): beyond this, left to their fate, playback goes
// on as if they had found nothing.
constexpr std::chrono::milliseconds kFolderIoLimit{5000};
// A source that changes size 4 times in a minute is refused: the chain would reopen endlessly.
constexpr std::int64_t kResizeWindowUs = 60'000'000;
constexpr std::size_t kResizesRefused = 4;

}  // namespace

void plan_follow_up(Player& p, Chain& chain, const Session& session, const GrowingFile& opened_file,
                    std::optional<Refusal>& failure) {
  const auto log = log_channel("app");
  // The source changed size during playback: the chain reopens at the new size, at the same place; beyond 4
  // reopenings per minute, it is a refusal.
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
  // Waiting for the growing file and scanning the folder happen off the window's thread, pumped, and bounded
  // (a slow or silent NAS does not freeze it).
  if (!chain.reopen && !failure && !session.quit_asked() &&
      run_pumped_for<bool>("growing-file", kFolderIoLimit, true, [file = p.options.file, opened_file] {
        return opened_file.grew(file);
      }).value_or(false)) {
    log->info("le fichier grandit encore : relu au même endroit");
    chain.reopen = chain.running;  // like a reopening of the chain, tracks kept
  }
  // End of the video, without a request to quit: the folder's next episode, if the setting wants it.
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

// The folder's neighbours are read off the window's thread, bounded as at the end of the video. The next
// episode is only announced at the end if continuous playback will start it.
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
  // The credits are compared with an episode of the same series: in a mixed folder, the file next to it is
  // another series or a film, without a common passage.
  const std::optional<std::filesystem::path> sibling = next ? next : previous;
  p.theme_neighbour =
      sibling && same_series(p.options.file, *sibling) ? sibling : std::optional<std::filesystem::path>{};
  if (p.themes && p.themes->file() != p.options.file) p.themes.reset();  // the same video keeps it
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
  // The remaining time Discord counts by itself: the episode's start and end in Unix time, at this position.
  if (!view.paused && view.position_us != kNoPts && view.duration_us > 0) {
    const std::int64_t now_ms = core::unix_now_ms();
    shown.start_ms = now_ms - view.position_us / 1000;
    shown.end_ms = *shown.start_ms + view.duration_us / 1000;
  }
  p.discord.show(std::move(shown));
}

void follow_themes(Player& p, Chain& chain) {
  // The settings apply live: turned on during playback, or with AniSkip in addition, the search (re)starts on
  // the next round, and its result replaces the previous one.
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
