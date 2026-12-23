// Pumped work: the contract is in pumped_task.h; here, the registry of abandoned threads and the wait with
// the window hidden after the close button.
#include "app/play/player/pumped_task.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_video.h>

#include "app/play/player/close_watch.h"
#include "app/play/player/loop_watch.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/single_instance.h"
#include "core/log.h"

namespace kirari::app::play {

void pump_window_events() {
  loop_turned();
  SDL_PumpEvents();
}

bool window_close_requested() {
  return SDL_HasEvent(SDL_EVENT_QUIT) || SDL_HasEvent(SDL_EVENT_WINDOW_CLOSE_REQUESTED);
}

namespace {

struct Left {
  std::jthread thread;
  std::function<bool()> finished;
  Abandoned kind = Abandoned::Background;
};

struct AbandonedRegistry {
  std::mutex mutex;
  std::vector<Left> threads;
};

AbandonedRegistry& abandoned() {
  static AbandonedRegistry registry;
  return registry;
}

// Joins those that have finished; returns the number of those that remain. Under the registry's lock.
std::size_t reap(std::vector<Left>& threads) {
  std::erase_if(threads, [](Left& each) {
    if (!each.finished()) return false;
    if (each.thread.joinable()) each.thread.join();  // the body returned its result: immediate join
    return true;
  });
  return threads.size();
}

}  // namespace

void abandon_thread(std::jthread thread, std::function<bool()> finished, Abandoned kind) {
  AbandonedRegistry& registry = abandoned();
  const std::scoped_lock lock(registry.mutex);
  reap(registry.threads);
  registry.threads.push_back(
      Left{.thread = std::move(thread), .finished = std::move(finished), .kind = kind});
}

std::size_t abandoned_running() {
  AbandonedRegistry& registry = abandoned();
  const std::scoped_lock lock(registry.mutex);
  return reap(registry.threads);
}

std::size_t abandoned_running(Abandoned kind) {
  AbandonedRegistry& registry = abandoned();
  const std::scoped_lock lock(registry.mutex);
  reap(registry.threads);
  return static_cast<std::size_t>(
      std::ranges::count_if(registry.threads, [kind](const Left& each) { return each.kind == kind; }));
}

void stop_or_abandon(std::string_view name, std::jthread thread, std::function<bool()> finished,
                     std::shared_ptr<const void> keep, std::chrono::milliseconds limit) {
  if (!thread.joinable()) return;
  thread.request_stop();
  const auto until = std::chrono::steady_clock::now() + limit;
  while (!finished()) {
    if (std::chrono::steady_clock::now() >= until) {
      log_channel("app")->warn("{}: no stop within {} ms, left to itself", name, limit.count());
      abandon_thread(std::move(thread),
                     [finished = std::move(finished), keep = std::move(keep)] { return finished(); });
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  thread.join();
}

void finish_after_close(std::string_view name, const std::function<bool()>& finished) {
  mark_instance_closing();
  // The windows hide: the close button has answered. SDL_GetWindows returns a copy to free.
  const bool video = SDL_WasInit(SDL_INIT_VIDEO) != 0;
  int count = 0;
  if (SDL_Window** windows = video ? SDL_GetWindows(&count) : nullptr) {
    for (int i = 0; i < count; ++i) SDL_HideWindow(windows[i]);
    SDL_free(static_cast<void*>(windows));
  }
  if (finished()) return;
  log_channel("app")->info("{}: window closed, waiting for the work to end", name);
  const CloseWatch stuck(kCloseWaitLimit, [what = std::string(name)] {
    exit_stuck(std::format("{}: window closed, work blocked for {} s", what, kCloseWaitLimit.count()));
  });
  while (!finished()) {
    if (video) pump_window_events();
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
  }
}

bool settle_abandoned_threads(std::chrono::milliseconds grace) {
  const auto until = std::chrono::steady_clock::now() + grace;
  while (abandoned_running() != 0) {
    if (std::chrono::steady_clock::now() >= until) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return true;
}

}  // namespace kirari::app::play
