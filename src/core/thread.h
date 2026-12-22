// Starting module threads: the only way to launch a std::jthread in src/.
//
// Two promises, for all modules:
// - starting throws nothing: a system refusal (std::system_error, memory) becomes a ThreadUnavailable
//     Refusal, returned by start_thread;
// - no exception leaves the body: one that escapes becomes a ThreadFailed refusal, handed to the thread's
//     reporter, then the thread ends.
// The body receives the same reporter to report its own refusals. Part of core_types: no dependency outside
// the standard library.
#pragma once

#include <atomic>
#include <concepts>
#include <exception>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include "core/types.h"

namespace kirari {

// The refusal the current exception became, to call in a catch block. Never throws: without memory for the
// detail, the refusal goes without detail.
inline Refusal refusal_from_exception(RefusalCode code, std::string_view where) noexcept {
  try {
    try {
      throw;
    } catch (const std::exception& error) {
      return Refusal{code, std::format("{}: {}", where, error.what())};
    } catch (...) {
      return Refusal{code, std::format("{}: unknown exception", where)};
    }
  } catch (...) {
    return Refusal{code, {}};
  }
}

// What a thread reports to its owner, from the thread itself: the callback usually pushes into app's inbox,
// or toward the OSD.
class ThreadReport {
 public:
  ThreadReport() = default;
  explicit ThreadReport(std::function<void(const Refusal&)> sink) : sink_(std::move(sink)) {}

  explicit operator bool() const noexcept { return static_cast<bool>(sink_); }

  // Never throws: an exception from the callback is lost, for lack of another place to report it.
  void operator()(const Refusal& refusal) const noexcept {
    if (!sink_) return;
    try {
      sink_(refusal);
    } catch (...) {  // NOLINT(bugprone-empty-catch): last resort, nothing to warn
    }
  }

 private:
  std::function<void(const Refusal&)> sink_;
};

// What the system does at the start of each module thread, before its body: core_os installs the platform's
// (install_system_thread_names, thread_role.h), and the core depends on no system header. It gives the thread
// name to the system (Nsight, gdb, crash dumps; null name: no name), on Linux restores the priority from
// before the main thread was raised, which would otherwise pass to every thread created afterwards, and on
// Windows reserves the crash handler's stack. Null: nothing.
using ThreadStart = void (*)(const char* name) noexcept;
inline std::atomic<ThreadStart>& thread_start() noexcept {
  static std::atomic<ThreadStart> start{nullptr};
  return start;
}

// The std::terminate handler of the process (install_terminate_flush, core/log.h), set again at the start of
// each module thread: under MSVC the handler belongs to the thread that sets it, and a module thread would
// otherwise go straight to abort without logging the cause. Null: the default handler.
inline std::atomic<std::terminate_handler>& thread_terminate() noexcept {
  static std::atomic<std::terminate_handler> handler{nullptr};
  return handler;
}

inline void enter_module_thread() noexcept {
  if (const std::terminate_handler handler = thread_terminate().load(std::memory_order_acquire))
    std::set_terminate(handler);
}

// The body of a thread: it runs until it is asked to stop or ends by itself.
template <class Body>
concept ThreadBody =
    std::move_constructible<Body> && std::invocable<Body&, const std::stop_token&, const ThreadReport&>;

// Runs body(stop, report) on a std::jthread named name ("source", "audio"…), prepared by thread_start when it
// is set (name, base priority). Refusals: missing reporter (FieldMissing), thread refused by the system
// (ThreadUnavailable). A start refusal destroys body without having called it.
template <ThreadBody Body>
std::expected<std::jthread, Refusal> start_thread(std::string_view name, ThreadReport report, Body body) {
  // Everything that allocates is inside the try: even the text of a refusal does not make start_thread throw.
  try {
    if (!report) {
      return std::unexpected(
          Refusal{RefusalCode::FieldMissing, std::format("thread {}: reporter missing", name)});
    }
    return std::jthread([label = std::string(name), where = std::format("thread {}", name),
                         report = std::move(report),
                         body = std::move(body)](const std::stop_token& stop) mutable noexcept {
      enter_module_thread();
      if (const ThreadStart start = thread_start().load(std::memory_order_acquire)) start(label.c_str());
      try {
        body(stop, std::as_const(report));
      } catch (...) {
        report(refusal_from_exception(RefusalCode::ThreadFailed, where));
      }
    });
  } catch (...) {  // std::system_error from std::thread, or out of memory
    try {
      return std::unexpected(
          refusal_from_exception(RefusalCode::ThreadUnavailable, std::format("thread {}", name)));
    } catch (...) {
      return std::unexpected(Refusal{RefusalCode::ThreadUnavailable, {}});
    }
  }
}

// std::async(std::launch::async, fn) without exceptions: the body's exception becomes a ThreadFailed refusal,
// a thread refused by the system a future already ready with ThreadUnavailable. Null only without memory for
// this future. Two things to know: destroying the last future WAITS for the task to end (std::async's rule),
// so a long task receives a stop before its owner lets go of it; and under MSVC the task runs on the Windows
// pool, on a reused thread: it sets neither a role (set_thread_role) nor a thread_local that would outlive
// it. For long or background work, start_thread. Like start_thread, the task first goes through thread_start
// (base priority), without a name on the Windows pool.
template <class T, class Fn>
std::shared_ptr<std::future<std::expected<T, Refusal>>> start_task(std::string_view name, Fn fn) noexcept {
  using Result = std::expected<T, Refusal>;
  try {
    return std::make_shared<std::future<Result>>(std::async(
        std::launch::async,
        [label = std::string(name), where = std::format("task {}", name), fn = std::move(fn)]() mutable {
          enter_module_thread();
          if (const ThreadStart start = thread_start().load(std::memory_order_acquire)) {
#if defined(_MSC_VER)
            static_cast<void>(label);
            start(nullptr);  // a pool thread, reused: it does not keep a task's name
#else
            start(label.c_str());
#endif
          }
          try {
            return Result(fn());
          } catch (...) {
            return Result(std::unexpected(refusal_from_exception(RefusalCode::ThreadFailed, where)));
          }
        }));
  } catch (...) {
    try {
      std::promise<Result> refused;
      refused.set_value(std::unexpected(refusal_from_exception(RefusalCode::ThreadUnavailable, name)));
      return std::make_shared<std::future<Result>>(refused.get_future());
    } catch (...) {
      return nullptr;
    }
  }
}

}  // namespace kirari
