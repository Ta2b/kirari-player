// One watched episode sent to the lists (list_tracker.h): where the list is, which episode of the series the
// name's number is (list_numbering.h), then what to write (list_sync.h).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/session/list_client.h"
#include "app/play/session/list_news.h"
#include "app/play/session/list_numbering.h"
#include "app/play/session/list_queue.h"
#include "core/types.h"

namespace kirari::app::play {

// The numbers of the files of the same series as file, in its folder.
FolderNumbers folder_numbers(const std::filesystem::path& file);

class EpisodeSend {
 public:
  EpisodeSend(const QueuedSend& queued, const Asker& asker)
      : queued_(queued), asker_(asker), offset_(queued.series.offset) {}

  // To one list. Nothing: it was already that far.
  std::expected<std::optional<ListSent>, Refusal> to(ListService service, const ListAccount& account, int id);
  // The folder's offset: the kept one, or the one deduced for this send.
  std::optional<int> offset() const { return offset_; }

 private:
  // Before anything is written: a number that is not the list's next episode has its offset found. False when
  // it is not an episode of the series.
  std::expected<bool, Refusal> settle_offset(NumberedEpisode seen);

  const QueuedSend& queued_;
  Asker asker_;
  std::optional<int> offset_;
  std::optional<EarlierParts> parts_;  // asked once for both lists
};

}  // namespace kirari::app::play
