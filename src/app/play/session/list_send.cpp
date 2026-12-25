// One watched episode sent to the lists (list_send.h).
#include "app/play/session/list_send.h"

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <utility>

#include "app/play/session/anilist_parts.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_sync.h"
#include "app/play/session/tsv_store.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

SeriesFolder read_series_folder(const std::filesystem::path& file) {
  namespace fs = std::filesystem;
  const fs::path folder = file.parent_path();
  SeriesFolder read{.path = tsv::path_field(folder).value_or("")};
  std::error_code error;
  for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    if (!same_series(it->path(), file)) continue;
    if (!counts_in_list(episode_place(core::to_utf8(it->path().stem()), naming_folder(folder)))) continue;
    if (const auto name = file_episode_name(it->path())) {
      read.lowest = read.lowest > 0 ? std::min(read.lowest, name->episode) : name->episode;
      read.highest = std::max(read.highest, name->episode);
    }
  }
  return read;
}

std::expected<bool, Refusal> EpisodeSend::settle_offset(NumberedEpisode seen) {
  if (offset_ && in_series(seen, *offset_)) return true;
  offset_.reset();
  if (!needs_offset(seen)) return true;
  if (!parts_) {
    auto asked = ask_earlier_parts(queued_.series.anilist_id, seen.episode, asker_.web, asker_.stop);
    if (!asked) return std::unexpected(asked.error());
    parts_ = std::move(*asked);
  }
  const SeriesFolder& folder = queued_.folder;
  seen.lowest = folder.lowest > 0 ? std::min(folder.lowest, seen.episode) : seen.episode;
  seen.highest = std::max(folder.highest, seen.episode);
  const Numbering numbering = numbering_of(seen, *parts_);
  offset_ = numbering.offset;
  if (offset_)
    log_channel("app")->info("lists: \"{}\" starts after episode {} of the file names", queued_.series.title,
                             *offset_);
  else
    log_channel("app")->warn("lists: the first episode of \"{}\" is not known in the file names",
                             queued_.series.title);
  return numbering.fits;
}

std::expected<std::optional<ListSent>, Refusal> EpisodeSend::to(ListService service,
                                                                const ListAccount& account, int id) {
  const auto entry = read_entry(service, account, id, asker_);
  if (!entry) return std::unexpected(entry.error());
  const NumberedEpisode seen{.episode = queued_.watch.name ? queued_.watch.name->episode : 0,
                             .progress = entry->progress,
                             .episodes = entry->episodes > 0 ? entry->episodes : queued_.series.episodes};
  const auto fits = settle_offset(seen);
  if (!fits) return std::unexpected(fits.error());
  if (!*fits)
    return ListSent{.service = service, .outcome = ListOutcome::OutsideSeries, .episode = seen.episode};
  const auto update =
      list_update(seen.episode - offset_.value_or(0), *entry, seen.episodes, offset_.has_value());
  if (!update) return std::nullopt;
  if (auto written = write_entry(service, account, id, *update, asker_); !written)
    return std::unexpected(written.error());
  ListSent sent{.service = service, .outcome = ListOutcome::Moved, .episode = update->progress};
  if (update->completed)
    sent.outcome = ListOutcome::Completed;
  else if (update->progress == seen.episodes)
    sent.outcome = ListOutcome::LeftOpen;
  return sent;
}

}  // namespace kirari::app::play
