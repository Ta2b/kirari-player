// The episodes waiting for the lists (list_queue.h).
#include "app/play/session/list_queue.h"

#include <algorithm>
#include <utility>

namespace kirari::app::play {
namespace {

bool one_series(const FolderSeries& a, const FolderSeries& b) {
  return a.anilist_id == b.anilist_id && a.mal_id == b.mal_id;
}

int episode_of(const QueuedSend& queued) {
  return queued.watch.name ? queued.watch.name->episode : 0;
}

}  // namespace

void ListQueue::add(const ListWatch& watch, const FolderSeries& series) {
  QueuedSend queued{.watch = watch, .series = series};
  const auto kept =
      std::ranges::find_if(entries_, [&](const QueuedSend& e) { return one_series(e.series, series); });
  if (kept == entries_.end()) {
    entries_.push_back(std::move(queued));
    return;
  }
  // The same episode again, after a corrected account: for every list, the refused one included.
  if (episode_of(queued) >= episode_of(*kept)) *kept = std::move(queued);
}

std::optional<QueuedSend> ListQueue::next() const {
  if (entries_.empty()) return std::nullopt;
  return entries_.front();
}

void ListQueue::done(const QueuedSend& sent) {
  std::erase_if(entries_, [&](const QueuedSend& e) {
    return one_series(e.series, sent.series) && episode_of(e) <= episode_of(sent);
  });
}

void ListQueue::retry_later(const QueuedSend& failed, bool anilist, bool mal) {
  const auto kept = std::ranges::find_if(
      entries_, [&](const QueuedSend& e) { return one_series(e.series, failed.series); });
  if (kept == entries_.end()) return;
  if (episode_of(*kept) == episode_of(failed)) {
    // A list turned off during the send stays off.
    kept->watch.anilist = kept->watch.anilist && anilist;
    kept->watch.mal = kept->watch.mal && mal;
  }
  std::rotate(kept, kept + 1, entries_.end());
}

void ListQueue::keep_to(bool anilist, bool mal) {
  for (QueuedSend& e : entries_) {
    e.watch.anilist = e.watch.anilist && anilist;
    e.watch.mal = e.watch.mal && mal;
  }
  std::erase_if(entries_, [](const QueuedSend& e) { return !e.watch.anilist && !e.watch.mal; });
}

}  // namespace kirari::app::play
