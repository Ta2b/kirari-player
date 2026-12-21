// List tracking during playback (list_tracker.h).
#include "app/play/session/list_tracker.h"

#include <utility>

#include "app/play/session/list_client.h"
#include "app/play/session/list_sync.h"
#include "app/play/session/series_lookup.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"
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

ListTracker::ListTracker(fs::path settings_dir)
    : accounts_file_(settings_dir / "list-accounts.tsv"),
      folders_file_(settings_dir / "series.tsv"),
      private_dir_(std::move(settings_dir)),
      thread_(background_thread("list-tracker", [this](const std::stop_token& stop) { run(stop); })) {}

ListTracker::~ListTracker() {
  thread_.request_stop();
}

// --- The player's round ---

void ListTracker::follow(const ListWatch& watch) {
  const std::scoped_lock lock(mutex_);
  const bool wanted = (watch.anilist || watch.mal) && watch.name && !watch.file.empty();
  const bool was_wanted = (watch_.anilist || watch_.mal) && watch_.name && !watch_.file.empty();
  const bool new_folder = wanted && (!was_wanted || watch.file.parent_path() != watch_.file.parent_path() ||
                                     watch.anilist != watch_.anilist || watch.mal != watch_.mal);
  const bool new_file = watch.file != watch_.file;
  if (new_file) keep_unsent();
  watch_ = watch;
  if (!wanted) {
    question_.reset();
    folder_known_ = false;
    folder_due_ = false;
    send_due_ = false;
    unsent_.reset();
    return;
  }
  if (new_folder) {
    folder_due_ = true;
    folder_known_ = false;
    folder_.reset();
    question_.reset();
  }
  if (new_folder || new_file) {
    failures_ = 0;
    changed_.notify_all();
  }
  if (folder_known_ && folder_ && folder_->track && !send_due_ && sent_file_ != watch.file &&
      episode_watched(watch.position_us, watch.duration_us)) {
    send_due_ = true;
    changed_.notify_all();
  }
}

std::optional<SeriesQuestion> ListTracker::question() const {
  const std::scoped_lock lock(mutex_);
  return question_;
}

void ListTracker::answer(const fs::path& folder, const std::optional<AniListSeries>& chosen) {
  FolderSeries series{.track = chosen.has_value()};
  if (chosen) {
    series.anilist_id = chosen->id;
    series.mal_id = chosen->mal_id;
    series.episodes = chosen->episodes;
    series.title = chosen->title;
  }
  if (auto kept = remember_folder_series(folders_file_, folder, series); !kept)
    log_channel("app")->warn("lists: folder series not kept: {}", kept.error().detail);
  const std::scoped_lock lock(mutex_);
  if (!question_ || question_->folder != folder) return;
  question_.reset();
  folder_ = series;
  folder_known_ = true;
  reask_ = false;
  changed_.notify_all();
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
  failures_ = 0;
  changed_.notify_all();
}

void ListTracker::accounts_changed() {
  const std::scoped_lock lock(mutex_);
  folder_due_ = true;
  failures_ = 0;
  changed_.notify_all();
}

std::vector<ListSent> ListTracker::take_sent() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(sent_, {});
}

// --- The thread ---

void ListTracker::run(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  while (!stop.stop_requested()) {
    const bool waiting = failures_ > 0 && Clock::now() < retry_at_;
    if (!waiting && folder_due_) {
      settle_folder(stop, lock);
    } else if (!waiting && send_due_) {
      send(stop, lock);
    } else if (waiting) {
      changed_.wait_until(lock, stop, retry_at_, [&] { return failures_ == 0; });
    } else {
      changed_.wait(lock, stop, [&] { return folder_due_ || send_due_; });
    }
  }
}

void ListTracker::settle_folder(const std::stop_token& stop, std::unique_lock<std::mutex>& lock) {
  const ListWatch watch = watch_;
  const fs::path folder = watch.file.parent_path();
  const bool reask = reask_;
  folder_due_ = false;
  lock.unlock();
  std::optional<FolderSeries> kept;
  std::optional<std::vector<AniListSeries>> candidates;
  std::optional<Refusal> failed;
  if (has_account(read_list_accounts(accounts_file_), watch) && watch.name) {
    if (!reask) kept = play::folder_series(folders_file_, folder);
    if (!kept) {
      auto asked = ask_candidates(series_search(*watch.name), stop);
      if (asked)
        candidates = std::move(*asked);
      else
        failed = asked.error();
    }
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
  question_.reset();
  if (candidates && !candidates->empty())
    question_ = SeriesQuestion{.folder = folder, .candidates = *candidates};
}

void ListTracker::send(const std::stop_token& stop, std::unique_lock<std::mutex>& lock) {
  // An episode whose send failed goes first, even once the player has moved to the next one.
  const ListWatch watch = unsent_ ? unsent_->watch : watch_;
  const std::optional<FolderSeries> series = unsent_ ? std::optional(unsent_->series) : folder_;
  lock.unlock();
  ListAccounts accounts = read_list_accounts(accounts_file_);
  const ListAccounts read = accounts;
  std::vector<ListSent> done;
  bool retry = false;
  for (const ListService service : {ListService::AniList, ListService::MyAnimeList}) {
    const bool wanted = service == ListService::AniList ? watch.anilist : watch.mal;
    auto& account = accounts.of(service);
    if (!wanted || !account || !series || !watch.name) continue;
    const int id = service == ListService::AniList ? series->anilist_id : series->mal_id.value_or(0);
    if (id <= 0) continue;
    if (service == ListService::MyAnimeList) {
      auto fresh = fresh_mal(*account, core::unix_now_s(), private_dir_, stop);
      if (!fresh) {
        log_channel("app")->warn("lists: MyAnimeList token not renewed: {}", fresh.error().detail);
        retry = retry || !signed_out(fresh.error());
        if (signed_out(fresh.error())) done.push_back({.service = service, .signed_out = true});
        continue;
      }
      account = std::move(*fresh);
      // Kept before the send: the renewal replaced the refresh token, and a player killed during the send
      // would otherwise lose the only one still valid.
      if (accounts.mal != read.mal) keep_renewed_mal(accounts_file_, read, accounts);
    }
    auto sent =
        send_watched(service, *account, id, watch.name->episode, series->episodes, private_dir_, stop);
    if (!sent) {
      log_channel("app")->warn("lists: {} not updated: {}", service_key(service), sent.error().detail);
      retry = retry || (!signed_out(sent.error()) && sent.error().code != RefusalCode::Cancelled);
      if (signed_out(sent.error())) done.push_back({.service = service, .signed_out = true});
      continue;
    }
    if (*sent) {
      log_channel("app")->info("lists: {} at episode {}", service_key(service), (*sent)->progress);
      done.push_back({.service = service, .progress = (*sent)->progress, .completed = (*sent)->completed});
    }
  }
  lock.lock();
  for (const ListSent& one : done) sent_.push_back(one);
  sent(watch, series, retry);
}

void ListTracker::keep_unsent() {
  // A send still due for the episode being left (a failure waiting for its retry) stays its own: the next
  // episode is only sent once watched.
  if (send_due_ && !unsent_ && folder_known_ && folder_)
    unsent_ = Unsent{.watch = watch_, .series = *folder_};
}

void ListTracker::sent(const ListWatch& watch, const std::optional<FolderSeries>& series, bool retry) {
  send_due_ = false;
  if (retry) {
    // Retried later, also when another episode is open meanwhile: this one stays to send (unsent_).
    if (watch_.file != watch.file && series) unsent_ = Unsent{.watch = watch, .series = *series};
    send_due_ = true;
    ++failures_;
    retry_at_ = Clock::now() + series_retry_delay(failures_);
    return;
  }
  failures_ = 0;
  // An episode left unsent, now sent: the open one is judged again by follow(), as if nothing had been sent
  // for it.
  if (std::exchange(unsent_, std::nullopt)) return;
  sent_file_ = watch.file;
}

}  // namespace kirari::app::play
