// What makes the chain reopen after its loop: the contract is in player_after.h.
#include "app/play/player/player_after.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

#include "app/play/player/list_notices.h"
#include "app/play/player/opened_together.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/source_resize.h"
#include "app/play/session/episode_name.h"
#include "app/play/ui/recent_list.h"
#include "app/play/ui/visible_error.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "media/track.h"

namespace kirari::app::play {
namespace {

// The source changed size: the chain reopens at the size of the refused frame, on that frame, or playback
// stops there (source_resize.h).
void follow_source_size(Player& p, Chain& chain, const Session& session, const Pipeline& pipeline,
                        std::optional<Refusal>& failure) {
  const std::optional<DecodedFrame>& seen = pipeline.resized();
  // A seek of the user that lands on the other side of the change: not the source that changes too often.
  const bool sought = session.seeking() && session.stats().new_frames > 0;
  if (!seen || (!sought && resizes_too_often(p.resizes, host_now_us()))) {
    failure = Refusal{RefusalCode::SourceResized, "the source changes size too often"};
    return;
  }
  const std::int64_t position_us = session.view().position_us;
  if (timestamps_start_over(*seen, session.epoch(), session.seeking() ? kNoPts : position_us)) {
    if (seen->file_pos < 0) {
      failure = Refusal{.code = RefusalCode::SourceResized,
                        .detail = "the timestamps start over at the change of size",
                        .key = std::string(kStartsOverKey)};
      return;
    }
    p.start_byte = seen->file_pos;
    chain.reopen_at_us = 0;
  } else {
    chain.reopen_at_us = resize_resume_us(*seen, session.epoch(), position_us);
  }
  log_channel("app")->info("the source changed size to {}x{}: reopening the chain{}", seen->width,
                           seen->height, p.start_byte ? ", where the timestamps start over" : "");
  p.resized = seen;
  media::follow_resize(p.video, *seen);
  chain.reopen = chain.running;
  chain.rederive = true;  // the preset sizes the chain by the source
}

}  // namespace

void plan_follow_up(Player& p, Chain& chain, const Session& session, const Pipeline& pipeline,
                    const GrowingFile& opened_file, std::optional<Refusal>& failure) {
  const auto log = log_channel("app");
  if (session.resize_asked() && !chain.reopen && !failure)
    follow_source_size(p, chain, session, pipeline, failure);
  // The video ends while the disk is asked about a dropped one: that one follows, its probe says the rest.
  if (!chain.reopen && !failure && !session.quit_asked()) {
    if (auto dropped = p.drop_check.give_up()) {
      chain.next_file = std::move(*dropped);
      chain.reopen = chain.running;
    }
  }
  // Waiting for the growing file and scanning the folder happen off the window's thread, pumped, and bounded
  // (a slow or silent NAS does not freeze it).
  if (!chain.reopen && !failure && !session.quit_asked() &&
      run_pumped_for<bool>("growing-file", kFolderIoLimit, true, [file = p.options.file, opened_file] {
        return opened_file.grew(file);
      }).value_or(false)) {
    log->info("the file is still growing: read again at the same place");
    chain.reopen = chain.running;  // like a reopening of the chain, tracks kept
  }
  // End of the video, without a request to quit: the neighbour a key asked for just before, otherwise the
  // next episode of the series, if the setting wants it.
  if (chain.reopen || failure || session.quit_asked() || p.options.bench_out || p.options.file.empty())
    return;
  const std::optional<int> asked = p.episodes.give_up_step();
  if (!asked && !chain.running.autoplay_next) return;
  if (const auto neighbour = run_pumped_for<std::optional<std::filesystem::path>>(
                                 "next-episode", kFolderIoLimit, true,
                                 [file = p.options.file, asked]() -> std::optional<std::filesystem::path> {
                                   const EpisodesBeside beside = episodes_beside(file, opened_with(file));
                                   if (asked) return *asked > 0 ? beside.next : beside.previous;
                                   return beside.goes_on ? beside.next : std::nullopt;
                                 })
                                 .value_or(std::nullopt)) {
    log->info("{} episode: {}", asked.value_or(1) > 0 ? "next" : "previous",
              core::to_utf8(neighbour->filename()));
    chain.next_file = *neighbour;
    chain.reopen = chain.running;
  }
}

void clear_episodes(const Player& p) {
  if (p.episodes_shown) return;
  p.ui.set_episodes({}, {}, false);
  p.ui.set_next_file(std::nullopt, {});
}

void follow_episodes(Player& p, Chain& chain) {
  if (const std::uint64_t received = videos_received(); received != p.videos_received) {
    p.videos_received = received;
    p.episodes_shown = false;  // asked again: EpisodeSearch::follow
  }
  if (!p.episodes_shown && !p.options.file.empty() && !p.options.bench_out) {
    if (const EpisodesBeside* beside = p.episodes.follow(p.options.file)) {
      p.ui.set_episodes(beside->previous ? recent_title(*beside->previous) : std::string(),
                        beside->next ? recent_title(*beside->next) : std::string(), beside->goes_on);
      p.ui.set_next_file(beside->next, p.settings_path.parent_path() / "themes.tsv");
      p.theme_neighbour = theme_neighbour(p.options.file, beside->next, beside->previous);
      p.episodes_shown = true;
    }
  }
  if (const auto step = p.episodes.take_step(p.options.file)) land_step(chain, *step, host_now_us());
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
    p.series = std::make_shared<SeriesLookup>(p.options.file, p.settings_path.parent_path() / "series.tsv");
}

void follow_lists(Player& p, const Chain& chain) {
  // A bench sends nothing, not even what an earlier playback left waiting (list_queue_store.h).
  const bool wanted = (chain.running.anilist_list || chain.running.mal_list) && !p.options.bench_out;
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
                   .played_us = p.played.total_us(),
                   .anilist = chain.running.anilist_list,
                   .mal = chain.running.mal_list});
  tell_lists(p.ui.controls(), p.lists->take_sent(), host_now_us());
}

void follow_discord(Player& p, const Chain& chain) {
  if (!chain.running.discord || !p.series) {
    p.discord.show(std::nullopt);
    return;
  }
  const ControlsView view = chain.session.view();
  const std::optional<AniListSeries> series =
      p.series->series().transform([](const FoundSeries& found) { return found.series; });
  DiscordShown shown{.lines = discord_lines(p.options.file, p.series->name(), series, view.paused)};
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
  // The search compares with a neighbouring episode: started once the folder has named it, or does not
  // answer.
  if (!p.themes && !p.episodes_shown && !p.episodes.silent()) return;
  const MissingThemes missing = themes_missing_from(chain.session.file_chapters());
  if (!p.themes && (sources.compare || sources.aniskip || sources.animethemes) && !p.options.file.empty() &&
      !p.options.bench_out && missing.any())
    p.themes = ThemeFinderPtr(new ThemeFinder(p.options.file, p.theme_neighbour,
                                              p.settings_path.parent_path() / "themes.tsv", sources,
                                              chain.session.view().duration_us, p.series));
  if (!p.themes) return;
  p.themes->follow_playback(chain.session.stats().dropped + chain.session.stats().missing);
  if (auto found = p.themes->result()) {
    const EpisodeThemes kept = keep_missing(*found, missing);
    if (kept != chain.session.themes()) chain.session.set_themes(kept);
  }
}

}  // namespace kirari::app::play
