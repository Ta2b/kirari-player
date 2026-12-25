// List tracking during playback (AniList and MyAnimeList, off by default): each series of a folder is
// confirmed once (the card at the top left, series_card.h, shows the question), then each episode watched at
// 85 %, some of it really played, moves forward the list of the connected accounts (list_accounts.h), in the
// background. The list only moves forward (list_sync.h). A confirmed series follows the title read in the
// file name when it was confirmed: another anime in the same folder has its own question, once. The episodes
// waiting are queued per series (list_queue.h); a failed send (no network) is retried like the series search
// (series_retry_delay); a refused token is not retried, the account needs reconnecting in the menu; an entry
// the service refuses for good (list_client.h) is dropped with a message. The tracker lives as long as the
// player: an outage over the end of a video holds its episode back, the next videos or the home screen see it
// go. What still waits when the player closes is kept (list_queue_store.h) and goes at the next video.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <set>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/list_news.h"
#include "app/play/session/list_queue.h"
#include "app/play/session/series_folders.h"
#include "app/play/system/web_query.h"

namespace kirari::app::play {

// A folder's series to confirm: AniList's candidates, the closest first.
struct SeriesQuestion {
  std::filesystem::path folder;
  std::vector<AniListSeries> candidates;
  bool operator==(const SeriesQuestion&) const = default;
};

class ListTracker {
 public:
  explicit ListTracker(std::filesystem::path settings_dir, WebQueries web = system_queries());
  ~ListTracker();
  ListTracker(const ListTracker&) = delete;
  ListTracker& operator=(const ListTracker&) = delete;

  // The player's round: quick, the files and the network are read by the thread.
  void follow(const ListWatch& watch);
  // The video is over, before the home screen or the next one: its folder has no question nor series any
  // more, and the same file opened again counts again. What waits is still sent.
  void end_video();
  // The settings changed: what waits is not sent to a list turned off.
  void keep_to(bool anilist, bool mal);
  // The card's question, as long as the folder has no answer.
  std::optional<SeriesQuestion> question() const;
  // The card's answer: the chosen series, or nothing for "not this folder" (kept too, by the thread).
  void answer(const std::filesystem::path& folder, const std::optional<AniListSeries>& chosen);
  // The series kept for the current folder, for the menu; "Change" forgets it and the card comes back.
  std::optional<FolderSeries> folder_series() const;
  void forget_folder();
  // An account has just been connected or disconnected (menu): the folder is read again with it.
  void accounts_changed();
  // What happened to the lists since the last call; with the title of the series when it is not the current
  // folder's.
  std::vector<ListSent> take_sent();
  // The troubles that still hold, for the menu: a refused token until its account changes, and those of the
  // current folder.
  std::vector<ListSent> troubles() const;

 private:
  void run(const std::stop_token& stop);
  void settle_folder(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);
  void send(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);
  // The offset deduced by a send goes with the folder of the video, whose disk is there: the next jump does
  // not ask for it again.
  void keep_offset(const QueuedSend& queued, int offset);
  void keep_answer(std::unique_lock<std::mutex>& lock);
  // What waited at the last closing: read before a folder is known, hence before this player adds anything.
  void restore_queue(std::unique_lock<std::mutex>& lock);
  void keep_queue(std::unique_lock<std::mutex>& lock);
  // Under the lock: the lists the settings turn on, at each round and on the home screen.
  void want(bool anilist, bool mal);
  // Under the lock: the folder's series follows this file (tracks_file), a regular episode of it.
  bool follows(const ListWatch& watch) const;
  // Under the lock: an episode watched far enough goes to the queue, once.
  void queue_watched(const ListWatch& watch);
  // Under the lock: said on the video, and kept for the menu while it holds. series: the one it is about.
  void say(ListSent sent, const FolderSeries& series);
  void forget_folder_troubles();

  std::filesystem::path accounts_file_;
  std::filesystem::path folders_file_;
  std::filesystem::path queue_file_;
  std::filesystem::path private_dir_;
  WebQueries web_;

  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  ListWatch watch_;
  bool folder_due_ = false;  // the folder changed: its answer to read again, its candidates to request
  bool folder_known_ = false;
  bool reask_ = false;  // "Change": the kept answer is ignored, the question comes back
  std::optional<FolderSeries> folder_;
  FolderNumbers folder_numbers_;  // of the files of the current series, for its episodes to come
  std::optional<SeriesQuestion> question_;
  std::optional<EpisodeName> question_name_;  // the name the question was asked for
  // The card's answer, written to series.tsv by the thread, not by the window's.
  struct Answer {
    std::filesystem::path folder;
    FolderSeries series;
  };
  std::optional<Answer> answered_;
  std::filesystem::path queued_file_;  // the episode already queued, until its account or series changes
  ListQueue queue_;
  std::vector<QueuedSend> kept_queue_;  // queue_ as last written
  // The lists turned on, once told_: what is kept on disk waits for it. watch_ has those of the last round,
  // which tell a list turned on during the video.
  bool told_ = false;
  bool anilist_on_ = false;
  bool mal_on_ = false;
  int failures_ = 0;
  std::chrono::steady_clock::time_point retry_at_{};
  std::vector<ListSent> sent_;
  // The titles, in lower case, and seasons AniList does not have, said once: the next episodes only show it
  // in the menu.
  std::set<std::pair<std::string, int>> unknown_said_;
  std::vector<ListSent> troubles_;
  std::jthread thread_;  // last: stopped and joined before the rest
};

}  // namespace kirari::app::play
