// Test consumers of the source thread: a bounded FrameSink that plays gpu (it returns a Credit for each image
// removed) and a SourceListener that records everything.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include "core/frame.h"
#include "media/source.h"

namespace kirari::media::test {

using namespace std::chrono_literals;
inline constexpr auto kTimeout = 10s;

class TestSink final : public FrameSink {
 public:
  // capacity: bound like that of gpu's mailbox; refuse_first: unconditional refusals before accepting
  // anything.
  explicit TestSink(std::size_t capacity, int refuse_first = 0)
      : capacity_(capacity), refuse_first_(refuse_first) {}

  bool try_push(DecodedFrame&& frame) override {
    {
      std::scoped_lock lock(mutex_);
      ++attempts_;
      if (refuse_first_ > 0 || queue_.size() >= capacity_) {
        if (refuse_first_ > 0) --refuse_first_;
        ++refusals_;
        changed_.notify_all();
        return false;
      }
      queue_.push_back(std::move(frame));
    }
    changed_.notify_all();
    return true;
  }

  // Removes an image like gpu, then returns a Credit to the source.
  std::optional<DecodedFrame> pop(SourceInbox& inbox, std::chrono::milliseconds timeout = kTimeout) {
    std::unique_lock lock(mutex_);
    if (!changed_.wait_for(lock, timeout, [&] { return !queue_.empty(); })) return std::nullopt;
    DecodedFrame frame = std::move(queue_.front());
    queue_.pop_front();
    lock.unlock();
    std::ignore = inbox.try_push(Credit{});
    return frame;
  }

  bool wait_refusals(int count) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, kTimeout, [&] { return refusals_ >= count; });
  }

  int attempts() const {
    std::scoped_lock lock(mutex_);
    return attempts_;
  }
  std::size_t queued() const {
    std::scoped_lock lock(mutex_);
    return queue_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<DecodedFrame> queue_;
  std::size_t capacity_;
  int refuse_first_;
  int attempts_ = 0;
  int refusals_ = 0;
};

class TestListener final : public SourceListener {
 public:
  void end_of_stream(std::uint32_t epoch, const ReadExtent& read) override {
    {
      std::scoped_lock lock(mutex_);
      ends_.push_back(epoch);
      read_ = read;
    }
    changed_.notify_all();
  }
  void failed(const Refusal& refusal) override {
    {
      std::scoped_lock lock(mutex_);
      failures_.push_back(refusal);
    }
    changed_.notify_all();
  }

  void held_back(bool on) override {
    {
      std::scoped_lock lock(mutex_);
      held_back_ = on;
    }
    changed_.notify_all();
  }

  void reading_file(bool on) override {
    std::scoped_lock lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (on) reading_since_ = now;
    if (!on) reads_.push_back(now - reading_since_.value_or(now));
    if (!on) reading_since_.reset();
  }

  // How long each read of the file held the thread, in order; nothing if one is still going on.
  std::vector<std::chrono::steady_clock::duration> reads() const {
    std::scoped_lock lock(mutex_);
    return reading_since_ ? std::vector<std::chrono::steady_clock::duration>{} : reads_;
  }
  bool wait_held_back() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, kTimeout, [&] { return held_back_; });
  }
  bool is_held_back() const {
    std::scoped_lock lock(mutex_);
    return held_back_;
  }
  bool wait_end(std::uint32_t epoch) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, kTimeout, [&] { return std::ranges::find(ends_, epoch) != ends_.end(); });
  }
  ReadExtent read() const {  // of the last end of stream
    std::scoped_lock lock(mutex_);
    return read_;
  }
  bool ended(std::uint32_t epoch) const {
    std::scoped_lock lock(mutex_);
    return std::ranges::find(ends_, epoch) != ends_.end();
  }
  std::optional<Refusal> wait_failure() {
    std::unique_lock lock(mutex_);
    if (!changed_.wait_for(lock, kTimeout, [&] { return !failures_.empty(); })) return std::nullopt;
    return failures_.front();
  }
  std::vector<Refusal> failures() const {
    std::scoped_lock lock(mutex_);
    return failures_;
  }
  std::size_t failure_count() const {
    std::scoped_lock lock(mutex_);
    return failures_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<std::uint32_t> ends_;
  ReadExtent read_;
  std::vector<Refusal> failures_;
  bool held_back_ = false;
  std::optional<std::chrono::steady_clock::time_point> reading_since_;
  std::vector<std::chrono::steady_clock::duration> reads_;
};

}  // namespace kirari::media::test
