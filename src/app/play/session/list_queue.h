// The episodes watched and not sent to the lists yet (list_tracker.h): one entry per series, holding the
// highest episode watched, so a network outage over several episodes sends the last one when it ends. An
// entry leaves once sent, or once the service refuses it for good; another series is not held behind it.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include "app/play/session/episode_name.h"
#include "app/play/session/series_folders.h"

namespace kirari::app::play {

// What the player sees at this round.
struct ListWatch {
  std::filesystem::path file;
  std::optional<EpisodeName> name;  // nothing: not an episode (no tracking)
  std::int64_t position_us = 0;
  std::int64_t duration_us = 0;
  std::int64_t played_us = 0;  // of this video since it was opened (played_time.h)
  bool anilist = false;        // the settings
  bool mal = false;
};

struct QueuedSend {
  ListWatch watch;  // its name holds the episode
  FolderSeries series;
};

class ListQueue {
 public:
  // An episode watched: it replaces a lower one of the same series, never a higher one.
  void add(const ListWatch& watch, const FolderSeries& series);
  // The series waiting longest.
  std::optional<QueuedSend> next() const;
  // Sent, or refused for good: the entry leaves, unless a higher episode of its series came meanwhile.
  void done(const QueuedSend& sent);
  // No answer from some service: the entry goes behind the other series, wanted only by the services still to
  // answer, so a service that did answer is not asked, nor its message said, again. A higher episode that
  // came meanwhile stays wanted by both.
  void retry_later(const QueuedSend& failed, bool anilist, bool mal);
  // The lists still turned on: what waits is no longer wanted by the others, and leaves when none is left.
  void keep_to(bool anilist, bool mal);
  bool empty() const { return entries_.empty(); }

 private:
  std::vector<QueuedSend> entries_;
};

}  // namespace kirari::app::play
