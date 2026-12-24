// A thread's place relative to playback (thread_role.h): MMCSS on Windows, nice and rtkit on Linux, quality
// of service classes on macOS, and each thread's name for the system.
#include "core/thread_role.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <utility>

#include "core/thread.h"

#if defined(_WIN32)
// windows.h before avrt.h, which depends on it.
// clang-format off
#include <windows.h>
#include <avrt.h>
// clang-format on
#elif defined(__APPLE__)
#include <pthread.h>
#include <signal.h>
#include <sys/qos.h>
#elif defined(__linux__)
#include <pthread.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace kirari {

// --- Hooks and shared state ---

namespace {
// Set once at startup.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<PriorityRaiser> g_raiser{nullptr};

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<RoleRefusalReporter> g_refusal_reporter{nullptr};
// One flag per role: only the first refusal is reported.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::array<std::atomic<bool>, 4> g_refusal_told{};

#if defined(__linux__)
// The main thread's nice value before its raise: on Linux, priority is specific to each thread but a created
// thread or process inherits it from its creator. Without this value given back to each module thread, the
// main thread's raise (nice -10, through SDL or rtkit) would pass to every thread created afterwards and to
// their children (curl, tar): the hierarchy playback > rest > background would only exist on Windows,
// where MMCSS is not inherited. INT_MIN: no raise set, nothing to give back.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<int> g_base_nice{INT_MIN};

pid_t current_tid() noexcept {
  return static_cast<pid_t>(syscall(SYS_gettid));
}

// The calling thread's nice value; nothing if the system does not say (getpriority returns -1, a valid
// value).
std::optional<int> own_nice() noexcept {
  errno = 0;
  const int nice = getpriority(PRIO_PROCESS, static_cast<id_t>(current_tid()));
  if (nice == -1 && errno != 0) return std::nullopt;
  return nice;
}
#endif

[[maybe_unused]] bool raise_if_set() noexcept {  // only Linux uses it
  const PriorityRaiser raiser = g_raiser.load(std::memory_order_acquire);
  return raiser != nullptr && raiser();
}

bool refused(ThreadRole role, const char* what) noexcept {
  const auto index = static_cast<std::size_t>(role);
  const RoleRefusalReporter reporter = g_refusal_reporter.load(std::memory_order_acquire);
  if (reporter != nullptr && index < g_refusal_told.size() &&
      !g_refusal_told[index].exchange(true, std::memory_order_acq_rel))
    reporter(role, what);
  return false;
}

#if defined(_WIN32)
// The calling thread's place in MMCSS. Its handle belongs to the process and outlives the thread; only the
// thread that took it can give it back, so it goes with the thread.
class MmcssTask {
 public:
  MmcssTask() = default;
  MmcssTask(const MmcssTask&) = delete;
  MmcssTask& operator=(const MmcssTask&) = delete;
  MmcssTask(MmcssTask&&) = delete;
  MmcssTask& operator=(MmcssTask&&) = delete;
  ~MmcssTask() { leave(); }

  // False: refused. A thread is in one task at a time.
  bool join(const wchar_t* task) noexcept {
    leave();
    DWORD index = 0;
    handle_ = AvSetMmThreadCharacteristicsW(task, &index);
    return handle_ != nullptr;
  }

 private:
  void leave() noexcept {
    if (handle_ != nullptr) AvRevertMmThreadCharacteristics(std::exchange(handle_, nullptr));
  }

  HANDLE handle_ = nullptr;
};
#endif
}  // namespace

// --- Role and priority ---

void set_role_refusal_reporter(RoleRefusalReporter reporter) noexcept {
  g_refusal_reporter.store(reporter, std::memory_order_release);
}

bool set_thread_priority_raiser(PriorityRaiser raiser) noexcept {
#if defined(__linux__)
  // The base is read before the raise, once: a second hook does not take the already raised nice for it.
  if (raiser == nullptr) {
    g_base_nice.store(INT_MIN, std::memory_order_release);
  } else if (g_base_nice.load(std::memory_order_acquire) == INT_MIN) {
    if (const std::optional<int> nice = own_nice()) g_base_nice.store(*nice, std::memory_order_release);
  }
#endif
  g_raiser.store(raiser, std::memory_order_release);
#if defined(__linux__)
  return raise_if_set();
#else
  return false;  // Windows (MMCSS) and macOS (QoS) do not need it
#endif
}

bool set_thread_role(ThreadRole role) noexcept {
#if defined(_WIN32)
  switch (role) {
    case ThreadRole::Playback:
    case ThreadRole::Audio: {
      // MMCSS keeps the thread's share of the processor at a fixed rate, even under background load. The task
      // stays registered until the thread ends.
      thread_local MmcssTask task;
      if (!task.join(role == ThreadRole::Audio ? L"Audio" : L"Playback"))
        return refused(role, "MMCSS (AvSetMmThreadCharacteristicsW) refused");
      return true;
    }
    case ThreadRole::Background:
      // Background mode also lowers the thread's I/O and memory priority (Linux: nice 10 and the lowest
      // best-effort I/O level); without it (refused), the low priority alone.
      if (SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != 0) return true;
      if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) != 0)
        return refused(role, "background mode refused, low priority only");
      return refused(role, "background mode and low priority refused");
    case ThreadRole::Awaited:
      // Nice 10's equivalent, without lowering I/O and memory: Microsoft advises against background mode for
      // a thread that shares locks or disk with the foreground.
      if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0) return true;
      return refused(role, "below-normal priority refused");
  }
  return true;
#elif defined(__APPLE__)
  const qos_class_t qos = role == ThreadRole::Background || role == ThreadRole::Awaited
                              ? QOS_CLASS_UTILITY
                              : QOS_CLASS_USER_INTERACTIVE;
  if (pthread_set_qos_class_self_np(qos, 0) != 0) return refused(role, "quality-of-service class refused");
  return true;
#elif defined(__linux__)
  // On Linux, the nice priority is specific to each thread (PRIO_PROCESS with the thread identifier).
  if (role == ThreadRole::Background || role == ThreadRole::Awaited) {
    const auto tid = static_cast<id_t>(syscall(SYS_gettid));
    if (setpriority(PRIO_PROCESS, tid, 10) != 0) return refused(role, "nice 10 refused");
    // Background also lowers its I/O, as Windows's background mode does: nice does not reach the disk under
    // the NVMe schedulers (none, mq-deadline). Best effort, lowest level (IOPRIO_CLASS_BE 2, level 7); a
    // refusal leaves the processor priority alone.
    if (role == ThreadRole::Background) {
      constexpr int kWhoThread = 1;  // IOPRIO_WHO_PROCESS, a thread identifier
      constexpr int kBestEffortLowest = (2 << 13) | 7;
      static_cast<void>(syscall(SYS_ioprio_set, kWhoThread, static_cast<int>(tid), kBestEffortLowest));
    }
    return true;
  }
  // Without a hook (tests, before SDL_Init), nothing is asked: nothing refused either.
  if (g_raiser.load(std::memory_order_acquire) == nullptr) return true;
  if (!raise_if_set()) return refused(role, "high priority refused (rtkit missing or RLIMIT_RTPRIO limit)");
  return true;
#else
  static_cast<void>(role);
  return true;
#endif
}

void return_to_base_priority() noexcept {
#if defined(__linux__)
  const int base = g_base_nice.load(std::memory_order_acquire);
  if (base == INT_MIN) return;
  // Only an inherited raise: a thread born from a background thread (nice 10) stays one, like FFmpeg's.
  if (const std::optional<int> nice = own_nice(); nice && *nice < base)
    setpriority(PRIO_PROCESS, static_cast<id_t>(current_tid()), base);
#endif
}

void base_priority_for_exec() noexcept {
#if defined(__linux__)
  const int base = g_base_nice.load(std::memory_order_acquire);
  if (base == INT_MIN) return;
  if (const std::optional<int> nice = own_nice(); nice && *nice != base)
    setpriority(PRIO_PROCESS, static_cast<id_t>(current_tid()), base);
#endif
}

void reserve_crash_stack() noexcept {
#if defined(_WIN32)
  ULONG guarantee = kCrashStackReserve;
  SetThreadStackGuarantee(&guarantee);
#elif defined(__SANITIZE_ADDRESS__)
  // ASan already sets its own alternate stack on each thread and frees it (munmap) when it ends: replaced by
  // ours, taken from its heap, it fails to return it and stops the process.
#else
  // sigaltstack only applies to the thread that calls it: each module thread has its own, returned when it
  // ends. The heap rather than a thread_local array: a module loaded by dlopen has no room for 64 KiB of
  // static TLS.
  thread_local const std::unique_ptr<char[]> spare(new (std::nothrow) char[kCrashStackReserve]);
  if (spare == nullptr) return;
  stack_t stack{};
  stack.ss_sp = spare.get();
  stack.ss_size = kCrashStackReserve;
  sigaltstack(&stack, nullptr);
#endif
}

// --- Start of each module thread ---

namespace {

// The start of each module thread (thread_start, core/thread.h): name, alternate stack, base priority.
void start_for_system([[maybe_unused]] const char* name) noexcept {
  // The room a stack overflow leaves for the handler (crash_dump.cpp); without it, the handler runs on the
  // exhausted stack and leaves nothing in the log.
  reserve_crash_stack();
  return_to_base_priority();
  if (name == nullptr) return;
#if defined(_WIN32)
  std::array<wchar_t, 64> wide{};
  const int written =
      MultiByteToWideChar(CP_UTF8, 0, name, -1, wide.data(), static_cast<int>(wide.size()) - 1);
  // Taken from kernel32 at run time: SetThreadDescription only exists since Windows 10 1607.
  using Describe = HRESULT(WINAPI*)(HANDLE, PCWSTR);
  static const auto describe =
      reinterpret_cast<Describe>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
          reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription")));
  if (written > 0 && describe != nullptr) describe(GetCurrentThread(), wide.data());
#elif defined(__APPLE__)
  pthread_setname_np(name);
#elif defined(__linux__)
  // 16 bytes, final zero included: a longer name is refused entirely, so it is cut.
  std::array<char, 16> cut{};
  std::strncpy(cut.data(), name, cut.size() - 1);
  pthread_setname_np(pthread_self(), cut.data());
#endif
}

}  // namespace

void install_system_thread_names() noexcept {
  thread_start().store(&start_for_system, std::memory_order_release);
}

}  // namespace kirari
