#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <time.h>
#include <type_traits>
#include <unistd.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <libplacebo/gpu.h>
#include <libplacebo/log.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>

namespace {

std::atomic<bool> closing = false;
std::atomic<bool> window_destroyed = false;

std::uint64_t clock_us(clockid_t clock) {
  timespec now{};
  if (clock_gettime(clock, &now) != 0) return 0;
  return static_cast<std::uint64_t>(now.tv_sec) * 1'000'000 + static_cast<std::uint64_t>(now.tv_nsec) / 1000;
}

void emit(const char* phase, const char* name, std::uint64_t elapsed_us = 0) {
  char line[256];
  const int bytes = std::snprintf(
      line, sizeof(line), "screen-close-trace %s %s pid=%ld wall_us=%" PRIu64 " elapsed_us=%" PRIu64 "\n",
      phase, name, static_cast<long>(getpid()), clock_us(CLOCK_REALTIME), elapsed_us);
  if (bytes > 0 && static_cast<unsigned>(bytes) < sizeof(line))
    static_cast<void>(write(STDERR_FILENO, line, static_cast<std::size_t>(bytes)));
}

template <typename Function>
Function next(const char* name) {
  const int saved = errno;
  const auto address = dlsym(RTLD_NEXT, name);
  if (!address) {
    emit("missing", name);
    std::_Exit(127);
  }
  errno = saved;
  return reinterpret_cast<Function>(address);
}

struct EndTrace {
  const char* name;
  std::uint64_t start;
  ~EndTrace() {
    const int saved = errno;
    emit("end", name, clock_us(CLOCK_MONOTONIC) - start);
    errno = saved;
  }
};

template <typename Function, typename... Args>
std::invoke_result_t<Function, Args...> trace(bool enabled, const char* name, Function fn, Args... args) {
  if (!enabled) return fn(args...);
  const int saved = errno;
  emit("begin", name);
  const EndTrace timing{name, clock_us(CLOCK_MONOTONIC)};
  errno = saved;
  return fn(args...);
}

}  // namespace

extern "C" bool SDLCALL SDL_HideWindow(SDL_Window* window) {
  static const auto fn = next<decltype(&SDL_HideWindow)>("SDL_HideWindow");
  closing.store(true, std::memory_order_relaxed);
  return trace(true, "SDL_HideWindow", fn, window);
}

extern "C" bool SDLCALL SDL_SyncWindow(SDL_Window* window) {
  static const auto fn = next<decltype(&SDL_SyncWindow)>("SDL_SyncWindow");
  return trace(closing.load(std::memory_order_relaxed), "SDL_SyncWindow", fn, window);
}

extern "C" void SDLCALL SDL_DestroyWindow(SDL_Window* window) {
  static const auto fn = next<decltype(&SDL_DestroyWindow)>("SDL_DestroyWindow");
  trace(true, "SDL_DestroyWindow", fn, window);
  window_destroyed.store(true, std::memory_order_relaxed);
}

extern "C" void SDLCALL SDL_PumpEvents() {
  static const auto fn = next<decltype(&SDL_PumpEvents)>("SDL_PumpEvents");
  const bool last = window_destroyed.exchange(false, std::memory_order_relaxed);
  trace(last, "SDL_PumpEvents", fn);
}

extern "C" void SDLCALL SDL_Vulkan_DestroySurface(VkInstance instance, VkSurfaceKHR surface,
                                                  const VkAllocationCallbacks* allocator) {
  static const auto fn = next<decltype(&SDL_Vulkan_DestroySurface)>("SDL_Vulkan_DestroySurface");
  trace(true, "SDL_Vulkan_DestroySurface", fn, instance, surface, allocator);
}

extern "C" void pl_gpu_finish(pl_gpu gpu) {
  static const auto fn = next<decltype(&pl_gpu_finish)>("pl_gpu_finish");
  trace(closing.load(std::memory_order_relaxed), "pl_gpu_finish", fn, gpu);
}

extern "C" void pl_swapchain_destroy(pl_swapchain* swapchain) {
  static const auto fn = next<decltype(&pl_swapchain_destroy)>("pl_swapchain_destroy");
  trace(true, "pl_swapchain_destroy", fn, swapchain);
}

extern "C" void pl_vulkan_destroy(pl_vulkan* vulkan) {
  static const auto fn = next<decltype(&pl_vulkan_destroy)>("pl_vulkan_destroy");
  trace(true, "pl_vulkan_destroy", fn, vulkan);
}

extern "C" void pl_vk_inst_destroy(pl_vk_inst* instance) {
  static const auto fn = next<decltype(&pl_vk_inst_destroy)>("pl_vk_inst_destroy");
  trace(true, "pl_vk_inst_destroy", fn, instance);
}

extern "C" void pl_log_destroy(pl_log* log) {
  static const auto fn = next<decltype(&pl_log_destroy)>("pl_log_destroy");
  trace(true, "pl_log_destroy", fn, log);
}
