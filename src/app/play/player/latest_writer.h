// File writes off the display thread (play.toml, resume position, Auto mode memory): a write thread that only
// keeps, per file, the last requested version. A slow write (sleeping disk, fsync, network share) does not
// hold up the presentation of frames: waiting for completion is bounded (flush), and a refusal is reported to
// the display (take_failures).
#pragma once

#include <chrono>
#include <condition_variable>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

class LatestWriter {
 public:
  using Job = std::function<std::expected<void, Refusal>()>;
  // The time flush and destruction give the writes: beyond it, the display resumes, and the write finishes on
  // its thread.
  static constexpr std::chrono::milliseconds kFlushLimit{3000};

  // Without a thread (the system refuses it), each write happens in place.
  LatestWriter();
  // Finishes the pending writes (at most kFlushLimit), then stops the thread. A write still in progress past
  // this delay goes on alone; wait_abandoned waits for it one last time when the process exits.
  ~LatestWriter();
  LatestWriter(const LatestWriter&) = delete;
  LatestWriter& operator=(const LatestWriter&) = delete;

  // The write of key (a file name): it replaces the one with the same key not yet done. A refusal goes to the
  // log and is collected by take_failures.
  void post(const std::string& key, Job job);
  // Waits until all requested writes are done, at most limit; false if they are not.
  bool flush(std::chrono::milliseconds limit = kFlushLimit);

  // The refused writes the display has not seen yet: their key and their refusal, only once. A write of the
  // same key that succeeds afterwards clears the refusal.
  struct Failure {
    std::string key;
    Refusal refusal;
  };
  // In key order: one key's refusal does not hide play.toml's.
  std::vector<Failure> take_failures();
  // Said by the display: the notice of a refusal only appears once per key (a refused setting: its own) and
  // per writer.
  std::set<std::string> failures_said;

  // On process exit: waits, at most limit, for the writes that destroyed writers left in progress.
  static void wait_abandoned(std::chrono::milliseconds limit);

 private:
  struct State {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::map<std::string, Job> pending;
    std::map<std::string, Refusal> failed;
    int running = 0;  // writes out of pending and not yet finished
    bool stop = false;
    bool idle() const { return pending.empty() && running == 0; }
  };
  static void run(const std::shared_ptr<State>& state);
  static void finish(State& state, const std::string& key, const std::expected<void, Refusal>& written);

  std::shared_ptr<State> state_;
  std::jthread thread_;
};

}  // namespace kirari::app::play
