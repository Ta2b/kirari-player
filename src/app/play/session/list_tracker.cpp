// List tracking during playback (list_tracker.h).
#include "app/play/session/list_tracker.h"

#include <algorithm>
#include <ranges>
#include <utility>

#include "app/play/session/list_client.h"
#include "app/play/session/list_queue_store.h"
#include "app/play/session/list_send.h"
#include "app/play/session/list_sync.h"
#include "app/play/session/series_lookup.h"
#include "app/play/session/series_match.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

bool has_account(const ListAccounts& accounts, const ListWatch& watch) {
  return (watch.anilist && accounts.anilist) || (watch.mal && accounts.mal);
}

// Only the MyAnimeList token renews during a send. It replaces the file's if that is still the one that was
// renewed (read): a disconnection or a connection made during the send (the menu) is not erased.
void keep_renewed_mal(const fs::path& file, const ListAccounts& read, const ListAccounts& sent) {
  const auto renewed = [&](ListAccounts& now) {
    if (now.mal && read.mal && now.mal->refresh == read.mal->refresh) now.mal = sent.mal;
  };
  if (auto saved = update_list_accounts(file, renewed); !saved)
    log_channel("app")->warn("lists: renewed token not kept: {}", saved.error().detail);
}

}  // namespace

ListTracker::ListTracker(fs::path settings_dir, WebQueries web)
    : accounts_file_(settings_dir / "list-accounts.tsv"),
      folders_file_(settings_dir / "series.tsv"),
      queue_file_(settings_dir / "lists-waiting.tsv"),
      private_dir_(std::move(settings_dir)),
      web_(std::move(web)),
      thread_(background_thread("lists", [this](const std::stop_token& stop) { run(stop); })) {}

ListTracker::~ListTracker() {
  thread_.request_stop();
}

// --- The player's round ---

bool ListTracker::follows(const ListWatch& watch) const {
  if (!folder_known_ || !folder_ || !folder_->track || !watch.name || !tracks_file(*folder_, *watch.name))
    return false;
  if (watch.name->film && !can_be_film(folder_->episodes)) return false;  // "Show (2019) [Interview]"
  return counts_in_list(
      episode_place(core::to_utf8(watch.file.stem()), naming_folder(watch.file.parent_path())));
}

void ListTracker::follow(const ListWatch& watch) {
  const std::scoped_lock lock(mutex_);
  const bool wanted = (watch.anilist || watch.mal) && watch.name && !watch.file.empty();
  const bool was_wanted = (watch_.anilist || watch_.mal) && watch_.name && !watch_.file.empty();
  const bool new_folder = wanted && (!was_wanted || watch.file.parent_path() != watch_.file.parent_path() ||
                                     watch.anilist != watch_.anilist || watch.mal != watch_.mal);
  const bool new_file = watch.file != watch_.file;
  // Another anime in the same folder (Downloads) has its own series.
  const bool new_title =
      new_file && was_wanted && wanted &&
      (watch.name->season != watch_.name->season || watch.name->year != watch_.name->year ||
       !core::iequal(watch.name->title, watch_.name->title));
  watch_ = watch;
  // A file that is not an episode leaves the queue alone.
  want(watch.anilist, watch.mal);
  if (!wanted) {
    question_.reset();
    folder_known_ = false;
    folder_due_ = false;
    return;
  }
  if (new_folder || new_title) {
    folder_due_ = true;
    folder_known_ = false;
    reask_ = false;
    folder_.reset();
    question_.reset();
    forget_folder_troubles();
  }
  if (new_folder || new_file) {
    failures_ = 0;
    changed_.notify_all();
  }
  queue_watched(watch);
}

void ListTracker::end_video() {
  const std::scoped_lock lock(mutex_);
  for (ListSent& one : sent_)
    if (folder_ && one.title.empty() && one.outcome != ListOutcome::SignedOut) one.title = folder_->title;
  watch_ = {.anilist = watch_.anilist, .mal = watch_.mal};
  folder_due_ = false;
  folder_known_ = false;
  reask_ = false;
  folder_.reset();
  question_.reset();
  queued_file_.clear();
  forget_folder_troubles();
}

void ListTracker::keep_to(bool anilist, bool mal) {
  const std::scoped_lock lock(mutex_);
  want(anilist, mal);
}

void ListTracker::want(bool anilist, bool mal) {
  anilist_on_ = anilist;
  mal_on_ = mal;
  queue_.keep_to(anilist, mal);
  if (!std::exchange(told_, true)) changed_.notify_all();
}

void ListTracker::queue_watched(const ListWatch& watch) {
  if (queued_file_ == watch.file || !episode_watched(watch.position_us, watch.duration_us, watch.played_us))
    return;
  if (!folder_ || !follows(watch)) return;
  queue_.add({.watch = watch, .series = *folder_, .numbers = folder_numbers_});
  queued_file_ = watch.file;
  changed_.notify_all();
}

std::optional<SeriesQuestion> ListTracker::question() const {
  const std::scoped_lock lock(mutex_);
  return question_;
}

void ListTracker::answer(const fs::path& folder, const std::optional<AniListSeries>& chosen) {
  const std::scoped_lock lock(mutex_);
  FolderSeries series{.track = chosen.has_value()};
  if (chosen) {
    series.anilist_id = chosen->id;
    series.mal_id = chosen->mal_id;
    series.episodes = chosen->episodes;
    series.title = chosen->title;
  }
  const bool current = question_ && question_->folder == folder;
  if (current && question_name_) {
    series.name_title = question_name_->title;
    series.name_season = question_name_->season;
    series.name_year = question_name_->year;
  }
  answered_ = Answer{.folder = folder, .series = series};
  changed_.notify_all();
  if (!current) return;
  forget_folder_troubles();
  question_.reset();
  queued_file_.clear();  // the corrected series has not had this episode
  folder_ = series;
  folder_known_ = true;
  reask_ = false;
}

std::optional<FolderSeries> ListTracker::folder_series() const {
  const std::scoped_lock lock(mutex_);
  return folder_known_ ? folder_ : std::nullopt;
}

void ListTracker::forget_folder() {
  const std::scoped_lock lock(mutex_);
  reask_ = true;
  folder_due_ = true;
  folder_known_ = false;
  folder_.reset();
  forget_folder_troubles();
  failures_ = 0;
  changed_.notify_all();
}

void ListTracker::accounts_changed() {
  const std::scoped_lock lock(mutex_);
  std::erase_if(troubles_, [](const ListSent& one) { return one.outcome == ListOutcome::SignedOut; });
  folder_due_ = true;
  // An episode the old key was refused for goes again: a list that has it already does not move.
  queued_file_.clear();
  failures_ = 0;
  changed_.notify_all();
}

std::vector<ListSent> ListTracker::take_sent() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(sent_, {});
}

std::vector<ListSent> ListTracker::troubles() const {
  const std::scoped_lock lock(mutex_);
  return troubles_;
}

void ListTracker::say(ListSent sent, const FolderSeries& series) {
  // The menu speaks of the current folder; a refused token is every folder's.
  const bool current = folder_ && folder_->anilist_id == series.anilist_id;
  const auto kept = [current](const ListSent& one) {
    return current || one.outcome == ListOutcome::SignedOut;
  };
  std::erase_if(troubles_, [&](const ListSent& one) { return one.service == sent.service && kept(one); });
  if (list_trouble(sent) && kept(sent)) troubles_.push_back(sent);
  if (!kept(sent)) sent.title = series.title;
  sent_.push_back(std::move(sent));
}

void ListTracker::forget_folder_troubles() {
  std::erase_if(troubles_, [](const ListSent& one) { return one.outcome != ListOutcome::SignedOut; });
}

// --- The thread ---

void ListTracker::run(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  if (changed_.wait(lock, stop, [&] { return told_; })) restore_queue(lock);
  const auto to_keep = [&] { return answered_.has_value() || queue_.entries() != kept_queue_; };
  while (!stop.stop_requested()) {
    const bool waiting = failures_ > 0 && Clock::now() < retry_at_;
    if (answered_) {
      keep_answer(lock);
    } else if (to_keep()) {
      keep_queue(lock);
    } else if (!waiting && folder_due_) {
      settle_folder(stop, lock);
    } else if (!waiting && !queue_.empty()) {
      send(stop, lock);
    } else if (waiting) {
      changed_.wait_until(lock, stop, retry_at_, [&] { return failures_ == 0 || to_keep(); });
    } else {
      changed_.wait(lock, stop, [&] { return folder_due_ || !queue_.empty() || to_keep(); });
    }
  }
  // An answer given or an episode watched just before the closing is still kept.
  if (answered_) keep_answer(lock);
  if (to_keep()) keep_queue(lock);
}

void ListTracker::restore_queue(std::unique_lock<std::mutex>& lock) {
  lock.unlock();
  std::vector<QueuedSend> waiting = read_waiting(queue_file_);
  lock.lock();
  kept_queue_ = waiting;
  queue_ = ListQueue(std::move(waiting));
  queue_.keep_to(anilist_on_, mal_on_);
}

void ListTracker::keep_queue(std::unique_lock<std::mutex>& lock) {
  const std::vector<QueuedSend> before = std::exchange(kept_queue_, queue_.entries());
  const std::vector<QueuedSend> now = kept_queue_;
  lock.unlock();
  if (auto kept = keep_waiting(queue_file_, before, now); !kept)
    log_channel("app")->warn("lists: waiting episodes not kept: {}", kept.error().detail);
  lock.lock();
}

void ListTracker::keep_answer(std::unique_lock<std::mutex>& lock) {
  const std::optional<Answer> answer = std::exchange(answered_, std::nullopt);
  if (!answer) return;
  lock.unlock();
  if (auto kept = remember_folder_series(folders_file_, answer->folder, answer->series); !kept)
    log_channel("app")->warn("lists: folder series not kept: {}", kept.error().detail);
  lock.lock();
}

void ListTracker::settle_folder(const std::stop_token& stop, std::unique_lock<std::mutex>& lock) {
  const ListWatch watch = watch_;
  const fs::path folder = watch.file.parent_path();
  const bool reask = reask_;
  folder_due_ = false;
  lock.unlock();
  std::optional<FolderSeries> kept;
  std::optional<std::vector<SeriesCandidate>> candidates;
  std::optional<Refusal> failed;
  FolderNumbers numbers;
  if (has_account(read_list_accounts(accounts_file_), watch) && watch.name) {
    if (!reask) kept = play::folder_series(folders_file_, folder, *watch.name);
    if (!kept) {
      auto asked = series_candidates(*watch.name, web_, stop);
      if (asked)
        candidates = std::move(*asked);
      else
        failed = asked.error();
    }
    numbers = folder_numbers(watch.file);
  }
  lock.lock();
  if (folder_due_ || watch_.file.parent_path() != folder) return;  // the folder changed in the meantime
  if (failed) {
    if (failed->code == RefusalCode::Cancelled) return;
    ++failures_;
    retry_at_ = Clock::now() + series_retry_delay(failures_);
    folder_due_ = true;
    log_channel("app")->info("lists: AniList candidates not obtained ({}), retrying later", failed->detail);
    return;
  }
  failures_ = 0;
  folder_known_ = kept.has_value();
  folder_ = kept;
  folder_numbers_ = numbers;
  question_.reset();
  question_name_.reset();
  if (!candidates || !watch.name) return;
  if (candidates->empty()) {
    log_channel("app")->warn("lists: \"{}\": {}", watch.name->title,
                             list_outcome_name(ListOutcome::UnknownSeries));
    forget_folder_troubles();
    const ListSent unknown{.outcome = ListOutcome::UnknownSeries, .title = watch.name->title};
    if (unknown_said_.emplace(core::ascii_lower(watch.name->title), watch.name->season).second)
      sent_.push_back(unknown);
    troubles_.push_back(unknown);
    return;
  }
  question_ = SeriesQuestion{.folder = folder, .candidates = {}};
  // As many as one search gives: the card has no room for those of several.
  for (SeriesCandidate& one : *candidates | std::views::take(kCandidates))
    question_->candidates.push_back(std::move(one.series));
  question_name_ = watch.name;
}

void ListTracker::keep_offset(const QueuedSend& queued, int offset) {
  if (!queued.watch.name) return;
  const fs::path folder = queued.watch.file.parent_path();
  FolderSeries series = queued.series;
  series.offset = offset;
  {
    const std::scoped_lock lock(mutex_);
    if (folder_ != queued.series || watch_.file.parent_path() != folder) return;
    folder_ = series;
  }
  // Only over the answer it was deduced for: "Change" may have replaced it meanwhile.
  if (play::folder_series(folders_file_, folder, *queued.watch.name) != queued.series) return;
  if (auto kept = remember_folder_series(folders_file_, folder, series); !kept)
    log_channel("app")->warn("lists: folder numbering not kept: {}", kept.error().detail);
}

void ListTracker::send(const std::stop_token& stop, std::unique_lock<std::mutex>& lock) {
  const std::optional<QueuedSend> queued = queue_.next();
  if (!queued) return;
  const ListWatch& watch = queued->watch;
  const FolderSeries& series = queued->series;
  lock.unlock();
  ListAccounts accounts = read_list_accounts(accounts_file_);
  const ListAccounts read = accounts;
  const Asker asker{web_, private_dir_, stop};
  EpisodeSend episode(*queued, asker);
  std::vector<ListSent> done;
  bool anilist_left = false;  // no answer: asked again later
  bool mal_left = false;
  for (const ListService service : {ListService::AniList, ListService::MyAnimeList}) {
    const bool wanted = service == ListService::AniList ? watch.anilist : watch.mal;
    auto& account = accounts.of(service);
    bool& left = service == ListService::AniList ? anilist_left : mal_left;
    if (!wanted || !account || !watch.name) continue;
    const int id = service == ListService::AniList ? series.anilist_id : series.mal_id.value_or(0);
    if (id <= 0) continue;
    if (service == ListService::MyAnimeList) {
      auto fresh = fresh_mal(*account, core::unix_now_s(), asker);
      if (!fresh) {
        log_channel("app")->warn("lists: MyAnimeList token not renewed: {}", fresh.error().detail);
        left = !signed_out(fresh.error());
        if (signed_out(fresh.error()))
          done.push_back({.service = service, .outcome = ListOutcome::SignedOut});
        continue;
      }
      account = std::move(*fresh);
      // Kept before the send: the renewal replaced the refresh token, and a player killed during the send
      // would otherwise lose the only one still valid.
      if (accounts.mal != read.mal) keep_renewed_mal(accounts_file_, read, accounts);
    }
    auto sent = episode.to(service, *account, id);
    if (!sent) {
      const Refusal& why = sent.error();
      log_channel("app")->warn("lists: {} not updated: {}", service_key(service), why.detail);
      if (signed_out(why))
        done.push_back({.service = service, .outcome = ListOutcome::SignedOut});
      else if (refused_for_good(why))
        done.push_back({.service = service, .outcome = ListOutcome::Refused});
      else
        left = true;  // the player closing included: sent at the next video
      continue;
    }
    if (*sent) {
      log_channel("app")->info("lists: {}, episode {}: {}", service_key(service), (*sent)->episode,
                               list_outcome_name((*sent)->outcome));
      done.push_back(**sent);
    }
  }
  if (episode.offset() && episode.offset() != series.offset) keep_offset(*queued, *episode.offset());
  lock.lock();
  for (const ListSent& one : done) say(one, series);
  if (anilist_left || mal_left) {
    queue_.retry_later(*queued, anilist_left, mal_left);
    ++failures_;
    retry_at_ = Clock::now() + series_retry_delay(failures_);
    return;
  }
  failures_ = 0;
  queue_.done(*queued);
}

}  // namespace kirari::app::play
