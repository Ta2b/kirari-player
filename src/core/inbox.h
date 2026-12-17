// A thread's message inbox: several producers, a single consumer.
//
// Each message type has its own bound. When try_push fails, the producer does not wait here: it waits in its
// own inbox for a credit from the consumer. wait() is the owner thread's only waiting point; try_pop takes
// what is already waiting without waiting.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stop_token>
#include <type_traits>
#include <utility>
#include <variant>

namespace kirari {

template <class... Msg>
class Inbox {
 public:
  using Message = std::variant<Msg...>;
  using Bounds = std::array<std::size_t, sizeof...(Msg)>;

  explicit Inbox(const Bounds& bounds) : bounds_(bounds) {}

  Inbox(const Inbox&) = delete;
  Inbox& operator=(const Inbox&) = delete;

  // false if M's bound is reached; the message is then not taken. reserved: one slot more than the bound,
  // kept for the message that must not be lost (a fatal refusal behind 64 refusals).
  template <class M>
  [[nodiscard]] bool try_push(M&& message, bool reserved = false) {
    constexpr std::size_t kind = index_of<std::remove_cvref_t<M>>();
    Waker waker = nullptr;
    void* context = nullptr;
    {
      std::scoped_lock lock(mutex_);
      if (counts_[kind] >= bounds_[kind] + (reserved ? 1U : 0U)) return false;
      // Counted after construction: a message that throws (out of memory) does not keep its slot.
      queue_.emplace_back(std::in_place_index<kind>, std::forward<M>(message));
      ++counts_[kind];
      waker = waker_;
      context = waker_context_;
    }
    ready_.notify_one();
    if (waker != nullptr) waker(context);
    return true;
  }

  // Called after each received message, from the producer's thread: wakes an owner that does not wait in
  // wait() (the display loop waits for window events). nullptr: none.
  using Waker = void (*)(void* context);
  void set_waker(Waker waker, void* context) {
    std::scoped_lock lock(mutex_);
    waker_ = waker;
    waker_context_ = context;
  }

  // Waits for the next message, in arrival order across all types. Returns std::nullopt when the thread is
  // asked to stop.
  std::optional<Message> wait(std::stop_token stop) {
    std::unique_lock lock(mutex_);
    if (!ready_.wait(lock, std::move(stop), [this] { return !queue_.empty(); })) return std::nullopt;
    return pop();
  }

  // Like wait, for at most timeout: std::nullopt also when it passes without a message (stop.stop_requested()
  // tells them apart). For a thread that watches something else while waiting (RingStage).
  template <class Rep, class Period>
  std::optional<Message> wait_for(std::stop_token stop, std::chrono::duration<Rep, Period> timeout) {
    std::unique_lock lock(mutex_);
    if (!ready_.wait_for(lock, std::move(stop), timeout, [this] { return !queue_.empty(); }))
      return std::nullopt;
    return pop();
  }

  // The next message if one is already there, without waiting; std::nullopt otherwise.
  std::optional<Message> try_pop() {
    std::scoped_lock lock(mutex_);
    if (queue_.empty()) return std::nullopt;
    return pop();
  }

  // Nombre de messages de type M en attente.
  template <class M>
  std::size_t pending() const {
    std::scoped_lock lock(mutex_);
    return counts_[index_of<M>()];
  }

 private:
  // Sous mutex_, file non vide.
  Message pop() {
    Message message = std::move(queue_.front());
    queue_.pop_front();
    --counts_[message.index()];
    return message;
  }

  template <class M>
  static constexpr std::size_t index_of() {
    constexpr std::array matches{std::is_same_v<M, Msg>...};
    static_assert((std::is_same_v<M, Msg> + ...) == 1, "M doit figurer une seule fois dans Msg...");
    std::size_t i = 0;
    while (!matches[i]) ++i;
    return i;
  }

  mutable std::mutex mutex_;
  std::condition_variable_any ready_;
  std::deque<Message> queue_;
  Bounds bounds_;
  Bounds counts_{};
  Waker waker_ = nullptr;
  void* waker_context_ = nullptr;
};

}  // namespace kirari
