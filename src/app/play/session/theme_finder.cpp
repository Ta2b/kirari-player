// Recherche des génériques en fond (theme_finder.h).
#include "app/play/session/theme_finder.h"

#include <utility>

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
                         std::filesystem::path store)
    : file_(std::move(file)), store_(std::move(store)) {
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

void ThemeFinder::run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour) {
  const auto publish = [&](EpisodeThemes themes) {
    const std::scoped_lock lock(mutex_);
    found_ = themes;
  };
  if (auto known = cached_themes(store_, file_)) {
    publish(*known);
    return;
  }
  if (!neighbour) return;
  auto mine = read_episode_audio(file_, stop);
  if (!mine) {
    log_channel("app")->info("génériques : {}", mine.error().detail);
    return;
  }
  auto theirs = read_episode_audio(*neighbour, stop);
  if (!theirs) {
    log_channel("app")->info("génériques : {} ({})", theirs.error().detail,
                             core::to_utf8(neighbour->filename()));
    return;
  }
  const ThemePair pair = compare_episodes(*mine, *theirs);
  log_channel("app")->info("génériques comparés à {} : opening {}, ending {}",
                           core::to_utf8(neighbour->filename()), span_text(pair.first.opening),
                           span_text(pair.first.ending));
  for (const auto& [file, themes] : {std::pair{file_, pair.first}, std::pair{*neighbour, pair.second}})
    if (auto kept = remember_themes(store_, file, themes); !kept)
      log_channel("app")->warn("génériques : {}", kept.error().detail);
  publish(pair.first);
}

}  // namespace kirari::app::play
