#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <time.h>
#include <unistd.h>
#include <unordered_map>

#include <libplacebo/cache.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/vulkan.h>

namespace {

std::atomic<PFN_vkGetInstanceProcAddr> get_instance;
std::atomic<PFN_vkGetDeviceProcAddr> get_device;
std::atomic<unsigned> destroying = 0;

#define TRACE_DEVICE_PROCS(X) \
  X(vkDestroyDevice)          \
  X(vkDeviceWaitIdle)         \
  X(vkCreateComputePipelines) \
  X(vkDestroyPipeline)        \
  X(vkDestroyPipelineCache)   \
  X(vkGetPipelineCacheData)   \
  X(vkDestroyShaderModule)    \
  X(vkDestroyPipelineLayout)  \
  X(vkDestroyCommandPool)     \
  X(vkDestroyDescriptorPool)  \
  X(vkFreeMemory)

#define PROC_NAME(name) inline constexpr char name##_text[] = #name;
TRACE_DEVICE_PROCS(PROC_NAME)
#undef PROC_NAME

std::uint64_t clock_us(clockid_t clock) {
  timespec now{};
  if (clock_gettime(clock, &now) != 0) return 0;
  return static_cast<std::uint64_t>(now.tv_sec) * 1'000'000 + static_cast<std::uint64_t>(now.tv_nsec) / 1000;
}

void emit(const char* phase, const char* name, const char* path, std::uint64_t elapsed_us = 0) {
  const int saved = errno;
  char line[256];
  const int bytes = std::snprintf(
      line, sizeof(line), "vk-close-trace %s %s via=%s pid=%ld wall_us=%" PRIu64 " elapsed_us=%" PRIu64 "\n",
      phase, name, path, static_cast<long>(getpid()), clock_us(CLOCK_REALTIME), elapsed_us);
  if (bytes > 0 && static_cast<unsigned>(bytes) < sizeof(line))
    static_cast<void>(write(STDERR_FILENO, line, static_cast<std::size_t>(bytes)));
  errno = saved;
}

template <typename Function>
Function next(const char* name) {
  const int saved = errno;
  const auto address = dlsym(RTLD_NEXT, name);
  if (!address) {
    emit("missing", name, "ELF");
    std::_Exit(127);
  }
  errno = saved;
  return reinterpret_cast<Function>(address);
}

struct EndTrace {
  const char* name;
  const char* path;
  std::uint64_t start;
  ~EndTrace() {
    const int saved = errno;
    emit("end", name, path, clock_us(CLOCK_MONOTONIC) - start);
    errno = saved;
  }
};

struct DestroyScope {
  DestroyScope() { destroying.fetch_add(1, std::memory_order_relaxed); }
  ~DestroyScope() { destroying.fetch_sub(1, std::memory_order_relaxed); }
};

template <typename Function, typename... Args>
decltype(auto) timed(const char* name, const char* path, Function fn, Args... args) {
  if (destroying.load(std::memory_order_relaxed) == 0) return fn(args...);
  const int saved = errno;
  emit("begin", name, path);
  const EndTrace timing{name, path, clock_us(CLOCK_MONOTONIC)};
  errno = saved;
  return fn(args...);
}

template <typename Function>
bool bind_first(std::atomic<Function>& slot, Function checked) {
  Function expected = nullptr;
  return slot.compare_exchange_strong(expected, checked) || expected == checked;
}

template <const char* Name, typename Function>
struct DeviceProc;

template <const char* Name, typename R, typename... Args>
struct DeviceProc<Name, R(VKAPI_PTR*)(VkDevice, Args...)> {
  using Fn = R(VKAPI_PTR*)(VkDevice, Args...);
  static inline std::atomic<Fn> instance_fn;
  static inline std::mutex device_mutex;
  static inline std::unordered_map<VkDevice, Fn> device_fns;

  static R invoke(Fn fn, const char* path, VkDevice device, Args... args) {
    if (!fn) {
      emit("missing", Name, path);
      std::_Exit(127);
    }
    if constexpr (Name == vkCreateComputePipelines_text) {
      const auto start = clock_us(CLOCK_MONOTONIC);
      const auto result = fn(device, args...);
      const auto elapsed = clock_us(CLOCK_MONOTONIC) - start;
      if (elapsed >= 500'000) {
        const int saved = errno;
        emit("slow", Name, path, elapsed);
        void* frames[32]{};
        backtrace_symbols_fd(frames, backtrace(frames, 32), STDERR_FILENO);
        emit("stack-end", Name, path);
        errno = saved;
      }
      return result;
    }
    return timed(Name, path, fn, device, args...);
  }

  static VKAPI_ATTR R VKAPI_CALL from_instance(VkDevice device, Args... args) {
    return invoke(instance_fn.load(), "GIPA", device, args...);
  }

  static VKAPI_ATTR R VKAPI_CALL from_device(VkDevice device, Args... args) {
    Fn fn = nullptr;
    {
      const std::lock_guard lock(device_mutex);
      const auto found = device_fns.find(device);
      if (found != device_fns.end()) fn = found->second;
    }
    return invoke(fn, "GDPA", device, args...);
  }

  static PFN_vkVoidFunction remember_instance(PFN_vkVoidFunction address) {
    if (!bind_first(instance_fn, reinterpret_cast<Fn>(address))) return address;
    if constexpr (Name == vkDestroyDevice_text) emit("bind", Name, "GIPA");
    return reinterpret_cast<PFN_vkVoidFunction>(&from_instance);
  }

  static PFN_vkVoidFunction remember_device(VkDevice device, PFN_vkVoidFunction address) {
    const std::lock_guard lock(device_mutex);
    const auto [saved, first] = device_fns.try_emplace(device, reinterpret_cast<Fn>(address));
    if (!first && saved->second != reinterpret_cast<Fn>(address)) return address;
    if constexpr (Name == vkDestroyDevice_text) emit("bind", Name, "GDPA");
    return reinterpret_cast<PFN_vkVoidFunction>(&from_device);
  }
};

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL traced_gdpa(VkDevice device, const char* name) {
  const auto address = get_device.load()(device, name);
  if (!address) return nullptr;
#define INTERCEPT(name_)              \
  if (std::strcmp(name, #name_) == 0) \
    return DeviceProc<name_##_text, PFN_##name_>::remember_device(device, address);
  TRACE_DEVICE_PROCS(INTERCEPT)
#undef INTERCEPT
  return address;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL traced_gipa(VkInstance instance, const char* name) {
  const auto address = get_instance.load()(instance, name);
  if (!address) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0 &&
      bind_first(get_device, reinterpret_cast<PFN_vkGetDeviceProcAddr>(address)))
    return reinterpret_cast<PFN_vkVoidFunction>(&traced_gdpa);
#define INTERCEPT(name_)              \
  if (std::strcmp(name, #name_) == 0) \
    return DeviceProc<name_##_text, PFN_##name_>::remember_instance(address);
  TRACE_DEVICE_PROCS(INTERCEPT)
#undef INTERCEPT
  return address;
}

#undef TRACE_DEVICE_PROCS

}  // namespace

extern "C" pl_vulkan pl_vulkan_create(pl_log log, const struct pl_vulkan_params* params) {
  static const auto fn = next<decltype(&pl_vulkan_create)>("pl_vulkan_create");
  if (!params || !params->get_proc_addr || !bind_first(get_instance, params->get_proc_addr))
    return fn(log, params);
  auto delegated = *params;
  delegated.get_proc_addr = traced_gipa;
  emit("bind", "pl_vulkan_create", "ELF");
  return fn(log, &delegated);
}

extern "C" void pl_vulkan_destroy(pl_vulkan* device) {
  static const auto fn = next<decltype(&pl_vulkan_destroy)>("pl_vulkan_destroy");
  const DestroyScope scope;
  fn(device);
}

extern "C" void pl_dispatch_destroy(pl_dispatch* dispatch) {
  static const auto fn = next<decltype(&pl_dispatch_destroy)>("pl_dispatch_destroy");
  timed("pl_dispatch_destroy", "ELF", fn, dispatch);
}

extern "C" void pl_cache_destroy(pl_cache* cache) {
  static const auto fn = next<decltype(&pl_cache_destroy)>("pl_cache_destroy");
  timed("pl_cache_destroy", "ELF", fn, cache);
}
