// File writes off the display thread: the contract is in latest_writer.h; here, the write thread and what it
// leaves in progress when the process exits.
#include "app/play/player/latest_writer.h"

#include <utility>
#include <vector>

#include "app/play/player/pumped_task.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {
namespace {

// The states of writers destroyed while a write was still going on: wait_abandoned waits for them on exit.
struct Abandoned {
  std::mutex mutex;
  std::vector<std::weak_ptr<void>> states;
};

Abandoned& abandoned() {
  static Abandoned instance;
  return instance;
}

// The job, whose exception becomes a refusal: it stops neither the write thread nor the display.
std::expected<void, Refusal> guarded(const LatestWriter::Job& job) noexcept {
  try {
    return job();
  } catch (...) {
    return std::unexpected(refusal_from_exception(RefusalCode::ThreadFailed, "écriture"));
  }
}

}  // namespace

void LatestWriter::finish(State& state, const std::string& key, const std::expected<void, Refusal>& written) {
  if (!written) log_channel("app")->warn("{} : {}", key, written.error().detail);
  const std::scoped_lock lock(state.mutex);
  if (written)
    state.failed.erase(key);
  else
    state.failed.insert_or_assign(key, written.error());
}

LatestWriter::LatestWriter() : state_(std::make_shared<State>()) {
  auto started = start_thread(
      "écriture",
      ThreadReport([](const Refusal& refusal) { log_channel("app")->warn("{}", refusal.detail); }),
      [state = state_](const std::stop_token& /*stop*/, const ThreadReport& /*report*/) { run(state); });
  if (started) {
    thread_ = std::move(*started);
  } else {
    log_channel("app")->warn("{} : écritures sur le thread d'affichage", started.error().detail);
  }
}

LatestWriter::~LatestWriter() {
  const bool finished = flush();
  {
    const std::scoped_lock lock(state_->mutex);
    state_->stop = true;
  }
  state_->wake.notify_all();
  if (!thread_.joinable()) return;
  if (finished) return;  // the thread exits by itself, jthread waits for it
  // A write is still going on: the thread finishes it without us (it holds the state), the process waits for
  // it on exit.
  log_channel("app")->warn("écritures encore en cours après {} ms : elles finissent en arrière-plan",
                           kFlushLimit.count());
  {
    const std::scoped_lock lock(abandoned().mutex);
    abandoned().states.emplace_back(state_);
  }
  // Kept in the registry of abandoned threads rather than detached: on exit, settle_abandoned_threads knows
  // it is still writing and chooses quick_exit rather than running the static destructors under its feet.
  abandon_thread(std::move(thread_), [weak = std::weak_ptr<State>(state_)] {
    const std::shared_ptr<State> state = weak.lock();
    if (!state) return true;
    const std::scoped_lock lock(state->mutex);
    return state->idle();
  });
}

void LatestWriter::post(const std::string& key, Job job) {
  if (!thread_.joinable()) {
    finish(*state_, key, guarded(job));
    return;
  }
  {
    const std::scoped_lock lock(state_->mutex);
    state_->pending.insert_or_assign(key, std::move(job));
  }
  state_->wake.notify_one();
}

bool LatestWriter::flush(std::chrono::milliseconds limit) {
  if (!thread_.joinable()) return true;
  std::unique_lock lock(state_->mutex);
  return state_->done.wait_for(lock, limit, [this] { return state_->idle(); });
}

std::vector<LatestWriter::Failure> LatestWriter::take_failures() {
  const std::scoped_lock lock(state_->mutex);
  std::vector<Failure> out;
  out.reserve(state_->failed.size());
  for (auto& [key, refusal] : state_->failed)
    out.push_back(Failure{.key = key, .refusal = std::move(refusal)});
  state_->failed.clear();
  return out;
}

void LatestWriter::wait_abandoned(std::chrono::milliseconds limit) {
  std::vector<std::weak_ptr<void>> states;
  {
    const std::scoped_lock lock(abandoned().mutex);
    states = std::exchange(abandoned().states, {});
  }
  const auto until = std::chrono::steady_clock::now() + limit;
  for (const std::weak_ptr<void>& weak : states) {
    // The thread holds the state as long as it runs: locked here, it is still there; otherwise it has
    // finished.
    const std::shared_ptr<void> alive = weak.lock();
    if (!alive) continue;
    State& state = *static_cast<State*>(alive.get());
    std::unique_lock lock(state.mutex);
    state.done.wait_until(lock, until, [&state] { return state.idle(); });
  }
}

void LatestWriter::run(const std::shared_ptr<State>& state) {
  std::unique_lock lock(state->mutex);
  while (true) {
    state->wake.wait(lock, [&state] { return state->stop || !state->pending.empty(); });
    if (state->pending.empty()) return;  // stop requested, nothing more to write
    auto next = state->pending.begin();
    std::string key = next->first;
    Job job = std::move(next->second);
    state->pending.erase(next);
    ++state->running;
    lock.unlock();
    const auto written = guarded(job);  // does not throw: the write always finishes
    finish(*state, key, written);
    lock.lock();
    --state->running;
    if (state->idle()) state->done.notify_all();
  }
}

}  // namespace kirari::app::play
