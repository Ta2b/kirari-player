// Long work of the window's thread (loading a backend, nvidia-smi) moved to a thread, the window pumped
// during the wait: Windows does not mark it "Not responding" after five seconds. The events stay in SDL's
// queue, read afterwards by the loop that waits for them.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "core/thread.h"
#include "core/types.h"

namespace kirari::app::play {

// --- Pumped window and abandoned threads ---

// SDL_PumpEvents: the window answers the system, its events stay in the queue.
void pump_window_events();

// The threads run_pumped_for leaves to their fate, kept rather than detached: finished says whether it has
// returned. Beyond kMaxAbandonedThreads probes still stuck, a new probe is refused at once instead of adding
// one more stuck thread and descriptor. The ceiling only counts probes; an abandoned background thread
// (subtitles ahead, shot pre-analysis, the default player question) does not make the probe of a local file
// or of the next episode be refused. High enough for a share that goes silent (the end of a video asks its
// folder two questions, each retry one more) not to refuse the local file chosen next.
enum class Abandoned : std::uint8_t { Probe, Background };
inline constexpr std::size_t kMaxAbandonedThreads = 8;
void abandon_thread(std::jthread thread, std::function<bool()> finished,
                    Abandoned kind = Abandoned::Background);
// All abandoned threads still running, or only those of one kind.
std::size_t abandoned_running();
std::size_t abandoned_running(Abandoned kind);
// On process exit: waits at most grace for the abandoned threads to finish, and joins them. False if one
// stays stuck: it could log after close_log or touch SDL after SDL_Quit, and the caller then ends with
// std::quick_exit, its files already written.
bool settle_abandoned_threads(std::chrono::milliseconds grace);

// A background thread that reads a file (previews, theme search), stopped from the window's thread: waited
// for at most limit, then left to its fate (abandon_thread). A read() blocked in the kernel (silent network
// share) sees neither the stop nor FFmpeg's interrupt callback. keep: what its body still touches, destroyed
// only once the thread is joined. finished: true once the body has returned (ExitFlag).
inline constexpr std::chrono::milliseconds kReaderStopLimit{250};
void stop_or_abandon(std::string_view name, std::jthread thread, std::function<bool()> finished,
                     std::shared_ptr<const void> keep = {},
                     std::chrono::milliseconds limit = kReaderStopLimit);

// Raised when a thread body returns, by an exception too: what stop_or_abandon waits for.
class ExitFlag {
 public:
  // Held by the body for its whole run.
  class Mark {
   public:
    explicit Mark(std::shared_ptr<std::atomic<bool>> flag) : flag_(std::move(flag)) {}
    Mark(const Mark&) = delete;
    Mark& operator=(const Mark&) = delete;
    ~Mark() { flag_->store(true, std::memory_order_release); }

   private:
    std::shared_ptr<std::atomic<bool>> flag_;
  };
  Mark mark() const { return Mark(flag_); }
  std::function<bool()> finished() const {
    return [flag = flag_] { return flag->load(std::memory_order_acquire); };
  }

 private:
  std::shared_ptr<std::atomic<bool>> flag_ = std::make_shared<std::atomic<bool>>(false);
};

// Like start_task, but the returned future does not wait for the task on destruction: the thread is kept in
// the registry of abandoned ones, settle_abandoned_threads decides on exit. For a system command that cannot
// be stopped (xdg-mime, update-desktop-database) that the user may start just before quitting.
template <class T, class Fn>
std::shared_ptr<std::future<std::expected<T, Refusal>>> start_abandonable_task(std::string_view name, Fn fn) {
  using Result = std::expected<T, Refusal>;
  auto promise = std::make_shared<std::promise<Result>>();
  auto future = std::make_shared<std::future<Result>>(promise->get_future());
  auto ready = std::make_shared<std::atomic<bool>>(false);
  auto started = start_thread(
      name, ThreadReport([](const Refusal&) {}),
      [promise, ready, fn = std::move(fn), where = std::format("task {}", name)](  // i18n-ok: log
          const std::stop_token&, const ThreadReport&) mutable {
        try {
          promise->set_value(Result(fn()));
        } catch (...) {
          promise->set_value(
              Result(std::unexpected(refusal_from_exception(RefusalCode::ThreadFailed, where))));
        }
        ready->store(true, std::memory_order_release);
      });
  if (!started) {
    promise->set_value(Result(std::unexpected(std::move(started.error()))));
    return future;
  }
  abandon_thread(std::move(*started), [ready] { return ready->load(std::memory_order_acquire); });
  return future;
}

// Closing the window requested (SDL_EVENT_QUIT, close button): seen without removing it from the queue, the
// loop that follows reads it too.
bool window_close_requested();

// The key of the refusal returned when the window closes during the wait: it is neither a stage failure nor
// "Cancel and watch", playback stops (watch_now, prepare_chain, play).
inline constexpr std::string_view kWindowClosedKey = "window.closed";
// The key of the refusal past the limit of a bounded task: a disk or a share that does not answer.
inline constexpr std::string_view kNoAnswerKey = "no-answer";

// The window closed during work without a timeout (run_pumped). This work reads its caller's objects
// (backend, artifact, paths): it is not left to its fate. The windows hide (the close button answers at
// once) and the process stops taking the videos of other launches (single_instance.h), which it would never
// open; then the wait goes on, pumped, until finished is true. Work that never returns (cuInit after a TDR)
// is bounded by kCloseWaitLimit: the process exits through exit_stuck, like a closing stuck on the GPU.
inline constexpr std::chrono::seconds kCloseWaitLimit{60};
void finish_after_close(std::string_view name, const std::function<bool()>& finished);

// --- PumpedTask ---

// Work started on a thread, waited for later by the window's thread. The probe of the given file starts
// before the window opens and is waited for once the window is open, pumped.
template <class T>
class PumpedTask {
 public:
  // bounded: a probe that wait will bound (run_pumped_for). It is refused at once when kMaxAbandonedThreads
  // probes stay stuck. The body destroys its result itself if nobody waits for it any more: nothing it made
  // dies later on another thread.
  template <class Fn>
  static std::expected<PumpedTask, Refusal> start(std::string_view name, bool bounded, Fn fn) {
    if (const std::size_t stuck = abandoned_running(Abandoned::Probe);
        bounded && stuck >= kMaxAbandonedThreads) {
      std::string detail = std::format("{}: {} previous attempts still do not answer",  // i18n-ok
                                       name, stuck);
      return std::unexpected(Refusal{RefusalCode::IoFailed, std::move(detail)});
    }
    auto shared = std::make_shared<Shared>();
    auto started =
        start_thread(name, ThreadReport([shared](const Refusal& refusal) {
                       const std::scoped_lock lock(shared->mutex);
                       if (!shared->result && !shared->abandoned) shared->result = std::unexpected(refusal);
                       shared->finished = true;
                       shared->done.notify_all();
                     }),
                     [shared, fn = std::move(fn)](const std::stop_token&, const ThreadReport&) mutable {
                       std::optional<std::expected<T, Refusal>> done{fn()};
                       std::unique_lock lock(shared->mutex);
                       if (!shared->abandoned) {
                         shared->result = std::move(done);
                       } else {
                         // Nobody waits for it any more: it goes on this thread, before finished. Whoever
                         // reads finished joins the thread, and closing a file can wait for its share.
                         lock.unlock();
                         done.reset();
                         lock.lock();
                       }
                       shared->finished = true;
                       shared->done.notify_all();
                     });
    if (!started) return std::unexpected(std::move(started.error()));
    return PumpedTask(std::string(name), std::move(shared), std::move(*started));
  }

  PumpedTask(PumpedTask&&) noexcept = default;
  PumpedTask& operator=(PumpedTask&&) noexcept = default;
  PumpedTask(const PumpedTask&) = delete;
  PumpedTask& operator=(const PumpedTask&) = delete;
  // Never waited for (an early return of the caller): the thread is left to its fate like a probe.
  ~PumpedTask() {
    if (thread_.joinable()) leave(Abandoned::Probe);
  }

  // Waits for the result, the window pumped (pump) as long as it is missing. limit counts from the start.
  // Past limit, the thread is left to its fate and the refusal says IoFailed. When the window closes
  // (closable): bounded work is left to its fate, work without a limit is waited for with the window hidden
  // (finish_after_close); the refusal says Cancelled. Between two pumps the wait sleeps on the body's
  // notification, not a fixed slice: work done in microseconds returns at once, where a 16 ms sleep cost a
  // whole slice per task (31 ms under the default Windows timer), several times per video opening.
  std::expected<T, Refusal> wait(std::optional<std::chrono::milliseconds> limit, bool pump, bool closable) {
    constexpr auto kSlice = std::chrono::milliseconds(16);
    bool closed = false;
    while (true) {
      // Before the limit: a task that ended in time may be waited for only after it.
      if (auto done = take()) {
        thread_.join();  // the body returned its result: immediate join
        return std::move(*done);
      }
      const auto now = std::chrono::steady_clock::now();
      if (limit && now - from_ >= *limit) break;
      if (pump) pump_window_events();
      if (closable && window_close_requested()) {
        closed = true;
        break;
      }
      std::chrono::steady_clock::duration nap = kSlice;
      if (limit) nap = std::min(nap, from_ + *limit - now);
      std::unique_lock lock(shared_->mutex);
      shared_->done.wait_for(lock, nap, [this] { return shared_->result.has_value(); });
    }
    if (closed && !limit) {
      const std::shared_ptr<Shared> shared = shared_;
      finish_after_close(name_, [shared] {
        const std::scoped_lock lock(shared->mutex);
        return shared->finished;
      });
      const bool finished = [&] {
        const std::scoped_lock lock(shared_->mutex);
        return shared_->finished;
      }();
      if (finished) thread_.join();
    }
    if (!closed) return silent(*limit);
    if (thread_.joinable()) leave(Abandoned::Probe);
    std::string detail = std::format("{}: window closed while waiting", name_);  // i18n-ok: log
    return std::unexpected(Refusal{
        .code = RefusalCode::Cancelled, .detail = std::move(detail), .key = std::string(kWindowClosedKey)});
  }

  // The same without waiting, for a loop that keeps turning: nothing while the result is missing. limit
  // counts from the start.
  std::optional<std::expected<T, Refusal>> poll(std::chrono::milliseconds limit) {
    if (auto done = take()) {
      thread_.join();
      return done;
    }
    if (std::chrono::steady_clock::now() - from_ < limit) return std::nullopt;
    return silent(limit);
  }

 private:
  struct Shared {
    std::mutex mutex;
    std::condition_variable done;
    std::optional<std::expected<T, Refusal>> result;
    bool finished = false;
    bool abandoned = false;
  };

  PumpedTask(std::string name, std::shared_ptr<Shared> shared, std::jthread thread)
      : name_(std::move(name)), shared_(std::move(shared)), thread_(std::move(thread)) {}

  std::optional<std::expected<T, Refusal>> take() {
    const std::scoped_lock lock(shared_->mutex);
    if (!shared_->result) return std::nullopt;
    std::optional<std::expected<T, Refusal>> out = std::move(shared_->result);
    shared_->result.reset();
    return out;
  }

  // Past limit: the thread left to its fate, and the refusal that says so.
  std::expected<T, Refusal> silent(std::chrono::milliseconds limit) {
    leave(Abandoned::Probe);
    std::string detail = std::format("{}: no answer in {} s", name_, limit.count() / 1000);  // i18n-ok: log
    return std::unexpected(Refusal{
        .code = RefusalCode::IoFailed, .detail = std::move(detail), .key = std::string(kNoAnswerKey)});
  }

  // The result that might still come no longer has a reader: the body will destroy it itself.
  void leave(Abandoned kind) {
    {
      const std::scoped_lock lock(shared_->mutex);
      shared_->abandoned = true;
      shared_->result.reset();
    }
    abandon_thread(
        std::move(thread_),
        [shared = shared_] {
          const std::scoped_lock lock(shared->mutex);
          return shared->finished;
        },
        kind);
  }

  std::string name_;
  std::shared_ptr<Shared> shared_;
  std::chrono::steady_clock::time_point from_ = std::chrono::steady_clock::now();
  std::jthread thread_;
};

// --- run_pumped and its variants ---

namespace detail {

template <class T, class Fn>
std::expected<T, Refusal> run_pumped_until(std::string_view name,
                                           std::optional<std::chrono::milliseconds> limit, bool pump,
                                           bool closable, Fn fn) {
  auto task = PumpedTask<T>::start(name, limit.has_value(), std::move(fn));
  if (!task) return std::unexpected(std::move(task.error()));
  return task->wait(limit, pump, closable);
}

}  // namespace detail

// The work on a thread, the window pumped during the wait. Closing the window meanwhile (loading a backend,
// cuInit stuck after a TDR) hides the window at once and returns Cancelled once the work is finished (it
// reads the caller's objects), at most kCloseWaitLimit.
template <class T, class Fn>
std::expected<T, Refusal> run_pumped(std::string_view name, Fn fn) {
  return detail::run_pumped_until<T>(name, std::nullopt, true, true, std::move(fn));
}

// Work that reads the caller's objects (a backend, an artifact). run_pumped waits for any work without a
// timeout after the close button (window hidden, at most kCloseWaitLimit): the two are the same, the name
// states the intent at the call site.
template <class T, class Fn>
std::expected<T, Refusal> run_pumped_borrowing(std::string_view name, Fn fn) {
  return run_pumped<T>(name, std::move(fn));
}

// run_pumped bounded to limit: a silent network share blocks read() in the kernel, out of reach of FFmpeg's
// interrupt callback. Past limit, the thread is left to its fate and the refusal says IoFailed. pump: pump
// the window (false before it exists); it can then also close (Cancelled). fn is left to its fate: it
// captures nothing by reference.
template <class T, class Fn>
std::expected<T, Refusal> run_pumped_for(std::string_view name, std::chrono::milliseconds limit, bool pump,
                                         Fn fn) {
  return detail::run_pumped_until<T>(name, limit, pump, pump, std::move(fn));
}

}  // namespace kirari::app::play
