// The watch on the window's thread; the contract is in loop_watch.h.
#include "app/play/player/loop_watch.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <utility>

#include <SDL3/SDL_events.h>

#include "app/play/player/crash_dump.h"
#include "app/play/player/problem_report.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

std::atomic<std::uint32_t> g_turns{0};   // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<std::uint32_t> g_pauses{0};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

// Under Windows, a window held by its title bar keeps its thread in the system's loop: only these events
// still come, on that thread (modal_repaint.h).
bool SDLCALL on_window_event(void* window_thread, SDL_Event* event) {
  if (event->type >= SDL_EVENT_WINDOW_FIRST && event->type <= SDL_EVENT_WINDOW_LAST &&
      *static_cast<const std::thread::id*>(window_thread) == std::this_thread::get_id())
    loop_turned();
  return true;
}

std::int64_t seconds(std::chrono::milliseconds time) {
  return std::chrono::duration_cast<std::chrono::seconds>(time).count();
}

void tell_frozen(std::chrono::milliseconds for_ms) {
  const auto log = log_channel("app");
  const std::string stage = crash_stage();
  log->error("the window has not answered for {} s; step: {}", seconds(for_ms),
             stage.empty() ? "unknown" : stage);
  // Written at once: a player killed from the system leaves nothing of the queue. Before the minidump, which
  // stops the other threads.
  constexpr std::chrono::seconds kFlushLimit{2};
  (void)flush_log(kFlushLimit);
#ifdef _WIN32
  static std::atomic<bool> dumped{false};  // the crashes folder keeps few of them: one per session
  const std::filesystem::path log_file = report_log_file();
  if (log_file.empty() || dumped.exchange(true)) return;
  const std::string name = std::format("kirari-frozen-{}.dmp", core::unix_now_s());
  const bool written = write_crash_dump(log_file.parent_path() / "crashes" / name);
  log->error("minidump: {}", written ? name : "not written");
  (void)flush_log(kFlushLimit);
#endif
}

void tell_over(std::chrono::milliseconds for_ms) {
  log_channel("app")->info("the window answers again, after {} s", seconds(for_ms));
}

}  // namespace

void loop_turned() {
  g_turns.fetch_add(1, std::memory_order_relaxed);
}

LoopPause::LoopPause() {
  g_pauses.fetch_add(1, std::memory_order_relaxed);
}

LoopPause::~LoopPause() {
  loop_turned();
  g_pauses.fetch_sub(1, std::memory_order_release);  // the watch that sees it over sees that turn too
}

LoopWatch::LoopWatch() : LoopWatch(Events{.frozen = tell_frozen, .over = tell_over}) {}

LoopWatch::LoopWatch(Events events, std::chrono::milliseconds limit, std::chrono::milliseconds tick)
    : events_(std::move(events)), limit_(limit), tick_(tick), window_thread_(std::this_thread::get_id()) {
  SDL_AddEventWatch(on_window_event, &window_thread_);
  // Without a thread (refused by the system): no watch.
  auto started = start_thread("loop watch", ThreadReport([](const Refusal&) {}),
                              [this](const std::stop_token& stop, const ThreadReport&) { run(stop); });
  if (started) thread_ = std::move(*started);
}

LoopWatch::~LoopWatch() {
  SDL_RemoveEventWatch(on_window_event, &window_thread_);
}

// The time is counted in rounds of this thread: a sleep, a virtual machine or a debugger that stops the whole
// process stops it too.
void LoopWatch::run(const std::stop_token& stop) {
  std::uint32_t turns = g_turns.load(std::memory_order_relaxed);
  std::chrono::milliseconds still{0};
  bool told = false;
  std::unique_lock lock(mutex_);
  while (!wake_.wait_for(lock, stop, tick_, [&] { return stop.stop_requested(); })) {
    const bool paused = g_pauses.load(std::memory_order_acquire) != 0;
    if (const std::uint32_t now = g_turns.load(std::memory_order_relaxed); paused || now != turns) {
      if (std::exchange(told, false)) events_.over(still);
      turns = now;
      still = {};
      continue;
    }
    still += tick_;
    if (!told && still >= limit_) {
      told = true;
      events_.frozen(still);
    }
  }
}

}  // namespace kirari::app::play
