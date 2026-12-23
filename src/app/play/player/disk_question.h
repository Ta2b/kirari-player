// A question put to a disk by the thread that presents the images (does this folder exist, can it be written
// to). A network share that no longer answers holds the system call for as long as the system waits for it:
// the question runs on a thread, and its answer is read at each frame.
#pragma once

#include <chrono>
#include <expected>
#include <functional>
#include <optional>
#include <utility>

#include "app/play/player/pumped_task.h"
#include "core/types.h"

namespace kirari::app::play {

// The I/O of a folder (file size, growing file, next episode, a folder of the menu): beyond this, left to its
// fate, the player goes on as if it had found nothing.
inline constexpr std::chrono::milliseconds kFolderIoLimit{5000};
// The last question of a playback that ends, for an answer already known: closing waits no longer for it.
inline constexpr std::chrono::milliseconds kLastLookLimit{500};

// The answer as it is now, or last, the one already known, when the disk does not give it within limit. look
// runs on a thread that can outlive the call: it captures nothing by reference.
template <class Answer, class Look>
Answer ask_once_more(Look look, Answer last, std::chrono::milliseconds limit = kLastLookLimit) {
  auto now = run_pumped_for<Answer>("last-disk-question", limit, false, [look = std::move(look)]() mutable {
    return std::expected<Answer, Refusal>(look());
  });
  return now ? std::move(*now) : std::move(last);
}

template <class Question, class Answer>
class DiskQuestion {
 public:
  using Look = std::function<Answer(const Question&)>;
  // look runs on a thread that can outlive this object: it captures nothing by reference.
  explicit DiskQuestion(Look look, std::chrono::milliseconds limit = kFolderIoLimit)
      : look_(std::move(look)), limit_(limit) {}

  // The answer to question, or null until the disk gives it. An answer older than renew is asked again, and
  // serves meanwhile. A single look at a time, never repeated while it lasts: a silent share would otherwise
  // hold one more thread per second, or per key when a path is typed. Another question replaces it once it is
  // past the limit.
  const Answer* follow(const Question& question, std::chrono::milliseconds renew = kOnce) {
    const auto now = Clock::now();
    if (running_) {
      if (auto done = running_->task.poll(kOnce)) {
        known_ = Known{.question = std::move(running_->question), .answer = std::nullopt, .at = now};
        if (*done) known_->answer = std::move(**done);
        running_.reset();
      } else if (silent() && !(running_->question == question)) {
        running_.reset();
      }
    }
    const bool known = known_ && known_->question == question;
    if (!running_ && (!known || now - known_->at >= (known_->answer ? renew : limit_))) start(question, now);
    return known && known_->answer && !silent() ? &*known_->answer : nullptr;
  }

  // The next follow asks the disk again, whatever it answered before.
  void forget() { known_.reset(); }

  // A look has started and can still answer in time: regular frames read its answer.
  bool waiting() const { return running_ && Clock::now() - running_->from < limit_; }
  // It lasts long enough to be said: a local disk answers between two frames.
  bool slow() const { return running_ && Clock::now() - running_->from >= kSlow; }
  // The disk did not answer within the limit; its answer still counts if it comes.
  bool silent() const { return running_ ? !waiting() : known_ && !known_->answer; }

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kOnce = std::chrono::hours(24);
  static constexpr std::chrono::milliseconds kSlow{250};

  struct Running {
    Question question;
    Clock::time_point from;
    PumpedTask<Answer> task;
  };
  struct Known {
    Question question;
    std::optional<Answer> answer;  // empty: the look could not be made
    Clock::time_point at;
  };

  void start(const Question& question, Clock::time_point now) {
    auto task = PumpedTask<Answer>::start("disk-question", true, [look = look_, question] {
      return std::expected<Answer, Refusal>(look(question));
    });
    if (task)
      running_ = Running{.question = question, .from = now, .task = std::move(*task)};
    else
      known_ = Known{.question = question, .answer = std::nullopt, .at = now};
  }

  Look look_;
  std::chrono::milliseconds limit_;
  std::optional<Running> running_;
  std::optional<Known> known_;
};

}  // namespace kirari::app::play
