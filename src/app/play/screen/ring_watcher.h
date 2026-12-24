// The ring's write watcher, active during every playback: a thread that waits for the timeline semaphores of
// the slots written by gpu (vkWaitSemaphores, WAIT_ANY, 100 ms at most, plus a wake-up semaphore of its own),
// dates each finished write when the wait returns and wakes main. main does not probe "is the head written?"
// every millisecond: it sleeps until its deadline or until woken, and the write latency is measured at the
// exact time. Under Linux, facing CUDA, NVIDIA's driver may give it up to 10 ms late (semaphore_wait.h): read
// in time, the heaviest chains lose 2 % of their images at the limit of the card, and the others gain
// nothing.
//
// A slot is watched from its reception by main (watch) to the reading of its date (take). forget_all, before
// the ring's semaphores are destroyed, returns once the thread waits for none of them any more.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <vulkan/vulkan.h>

namespace kirari::app::play {

class RingWatcher {
 public:
  using Waker = void (*)(void*);

  // Nothing without vkWaitSemaphores or if the thread does not start.
  static std::unique_ptr<RingWatcher> start(VkDevice device, PFN_vkGetDeviceProcAddr device_proc, Waker waker,
                                            void* context);
  ~RingWatcher();
  RingWatcher(const RingWatcher&) = delete;
  RingWatcher& operator=(const RingWatcher&) = delete;

  // Watch the write of `value` on `semaphore`.
  void watch(VkSemaphore semaphore, std::uint64_t value);
  // The host time when the write was seen finished, once; nothing if it is not finished yet (or not watched).
  std::optional<std::int64_t> take(VkSemaphore semaphore, std::uint64_t value);
  // No semaphore watched any more, and the thread no longer waits for any: they can be destroyed.
  void forget_all();

  // False once the thread has exited on a vkWaitSemaphores error (device lost, memory): main then probes the
  // ring as without a watcher.
  bool alive() const;

  // The watcher's Vulkan functions; public so that a test can simulate their failure (start_with).
  struct Api {
    PFN_vkWaitSemaphores wait = nullptr;
    PFN_vkGetSemaphoreCounterValue counter = nullptr;
    PFN_vkSignalSemaphore signal = nullptr;
    PFN_vkCreateSemaphore create = nullptr;
    PFN_vkDestroySemaphore destroy = nullptr;
  };
  static std::unique_ptr<RingWatcher> start_with(VkDevice device, const Api& api, Waker waker, void* context);

 private:
  struct Entry {
    VkSemaphore semaphore;
    std::uint64_t value;
    std::int64_t written_us;  // 0: not written yet
  };
  RingWatcher(VkDevice device, Api api, VkSemaphore wake, Waker waker, void* context);
  void run(const std::stop_token& stop);
  void nudge();  // signals the wake-up semaphore, under mutex_
  void die(VkResult result);

  VkDevice device_;
  Api api_;
  VkSemaphore wake_;
  Waker waker_;
  void* context_;
  mutable std::mutex mutex_;
  std::condition_variable settled_;
  std::vector<Entry> entries_;
  std::uint64_t wake_value_ = 0;  // last signaled value of the wake-up semaphore
  std::uint64_t forget_epoch_ = 0;
  std::uint64_t seen_epoch_ = 0;  // forget_epoch_ seen by the thread outside any wait
  std::uint64_t wakes_ = 0;       // wake-ups of main sent, for the log
  bool stopping_ = false;
  bool dead_ = false;  // the thread exited on an error: nobody advances seen_epoch_ any more
  std::jthread thread_;
};

}  // namespace kirari::app::play
