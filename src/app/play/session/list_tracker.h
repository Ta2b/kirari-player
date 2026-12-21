// List tracking during playback (AniList and MyAnimeList, off by default): the folder's series is confirmed
// once (the card at the top left, series_card.h, shows the question), then each episode watched at 85 % moves
// forward the list of the connected accounts (list_accounts.h), in the background. The list only moves
// forward (list_sync.h). A failed send (no network) is retried like the series search (series_retry_delay); a
// refused token is not retried, the account needs reconnecting in the menu.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/series_folders.h"

namespace kirari::app::play {

// What the player sees at this round.
struct ListWatch {
  std::filesystem::path file;
  std::optional<EpisodeName> name;  // nothing: not an episode (no tracking)
  std::int64_t position_us = 0;
  std::int64_t duration_us = 0;
  bool anilist = false;  // the settings
  bool mal = false;
};

// A folder's series to confirm: AniList's candidates, the closest first.
struct SeriesQuestion {
  std::filesystem::path folder;
  std::vector<AniListSeries> candidates;
  bool operator==(const SeriesQuestion&) const = default;
};

// A list moved forward, or a refused token (the account to reconnect), for the on-screen notice.
struct ListSent {
  ListService service = ListService::AniList;
  int progress = 0;
  bool completed = false;
  bool signed_out = false;
};

class ListTracker {
 public:
  explicit ListTracker(std::filesystem::path settings_dir);
  ~ListTracker();
  ListTracker(const ListTracker&) = delete;
  ListTracker& operator=(const ListTracker&) = delete;

  // The player's round: quick, the files and the network are read by the thread.
  void follow(const ListWatch& watch);
  // The card's question, as long as the folder has no answer.
  std::optional<SeriesQuestion> question() const;
  // The card's answer: the chosen series, or nothing for "not this folder" (kept too).
  void answer(const std::filesystem::path& folder, const std::optional<AniListSeries>& chosen);
  // The series kept for the current folder, for the menu; "Change" forgets it and the card comes back.
  std::optional<FolderSeries> folder_series() const;
  void forget_folder();
  // An account has just been connected or disconnected (menu): the folder is read again with it.
  void accounts_changed();
  // The lists moved forward since the last call.
  std::vector<ListSent> take_sent();

 private:
  void run(const std::stop_token& stop);
  void settle_folder(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);
  void send(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);
  // Under the lock: the episode being left keeps its due send (follow), and the outcome of a send.
  void keep_unsent();
  void sent(const ListWatch& watch, const std::optional<FolderSeries>& series, bool retry);

  std::filesystem::path accounts_file_;
  std::filesystem::path folders_file_;
  std::filesystem::path private_dir_;

  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  ListWatch watch_;
  bool folder_due_ = false;  // the folder changed: its answer to read again, its candidates to request
  bool folder_known_ = false;
  bool reask_ = false;  // "Change": the kept answer is ignored, the question comes back
  std::optional<FolderSeries> folder_;
  std::optional<SeriesQuestion> question_;
  std::filesystem::path sent_file_;  // the episode already sent
  // An episode whose send failed while another one was opened: retried before it, with its series.
  struct Unsent {
    ListWatch watch;
    FolderSeries series;
  };
  std::optional<Unsent> unsent_;
  bool send_due_ = false;
  int failures_ = 0;
  std::chrono::steady_clock::time_point retry_at_{};
  std::vector<ListSent> sent_;
  std::jthread thread_;  // last: stopped and joined before the rest
};

}  // namespace kirari::app::play
