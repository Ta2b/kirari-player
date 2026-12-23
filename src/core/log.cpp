// Player log (log.h): sink dispatchers, per-module channel cache, shutdown that flushes everything.
#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <spdlog/async.h>
#include <spdlog/sinks/dist_sink.h>
#include <spdlog/sinks/sink.h>
#include <spdlog/spdlog.h>

#include "core/thread.h"

namespace kirari {

// --- Dispatchers and channel cache ---

namespace {

// The dispatcher of install_log_sinks: a type of its own to recognize it in the default logger, and never
// stack a second one. In asynchronous mode, it also reports the lines the full queue dropped: otherwise the
// log would lose the cause line of a burst with nothing to show it.
class LogHub final : public spdlog::sinks::dist_sink_mt {
 public:
  // Set before the asynchronous log is used, never changed afterwards. Neither strong nor weak: the pool
  // holds the lines, which hold the logger, which holds this dispatcher; a strong link would prevent
  // close_log from destroying the pool, hence from draining its queue. A weak link locked here
  // (weak_ptr::lock) would give the pool thread, for the time of one line, the last reference during
  // spdlog::shutdown: the pool would then be destroyed on its own thread, which cannot join itself, and
  // std::terminate would stop the process at shutdown (test core_log_close, under ASan and gcc-13). Only the
  // pool thread calls sink_it_, and the pool joins it before freeing its queue: the raw pointer stays valid.
  void watch(spdlog::details::thread_pool* pool) { pool_ = pool; }

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    if (pool_ != nullptr) {
      const std::size_t lost = pool_->overrun_counter();
      if (lost != seen_lost_) {
        const std::string text =
            std::format("log: {} line(s) lost before this one, the queue was full",  // i18n-ok: log
                        lost - seen_lost_);
        seen_lost_ = lost;
        spdlog::sinks::dist_sink_mt::sink_it_(
            spdlog::details::log_msg(msg.logger_name, spdlog::level::warn, text));
      }
    }
    spdlog::sinks::dist_sink_mt::sink_it_(msg);
  }

 private:
  spdlog::details::thread_pool* pool_ = nullptr;  // its own, never owning (see watch)
  std::size_t seen_lost_ = 0;                     // under the dispatcher's lock
};

std::shared_ptr<LogHub> hub_of(const spdlog::logger& logger) {
  if (logger.sinks().size() != 1) return nullptr;
  return std::dynamic_pointer_cast<LogHub>(logger.sinks().front());
}

// The dispatcher of install_module_log_sinks, private to this binary, and the level of its channels.
struct ModuleHub {
  std::mutex mutex;
  std::shared_ptr<LogHub> hub;                            // under mutex; null outside a backend
  spdlog::level::level_enum level = spdlog::level::info;  // under mutex
};

ModuleHub& module_hub() {
  static ModuleHub module;
  return module;
}

// One channel per module: log_channel returns it without recreating a logger at every call. An entry is valid
// for the generation of sinks (install_log_sinks, install_module_log_sinks) and the default logger it comes
// from; if either changes, it is rebuilt.
struct ChannelCache {
  std::mutex mutex;
  std::uint64_t generation = 0;  // under mutex
  struct Entry {
    std::shared_ptr<spdlog::logger> logger;
    std::uint64_t generation = 0;
    const spdlog::logger* source = nullptr;
  };
  std::map<std::string, Entry, std::less<>> channels;  // under mutex
};

ChannelCache& channel_cache() {
  static ChannelCache cache;
  return cache;
}

void new_generation() {
  ChannelCache& cache = channel_cache();
  const std::scoped_lock lock(cache.mutex);
  ++cache.generation;
}

std::shared_ptr<spdlog::logger> make_channel(std::string_view module,
                                             const std::shared_ptr<spdlog::logger>& source) {
  {
    ModuleHub& routed = module_hub();
    const std::scoped_lock lock(routed.mutex);
    if (routed.hub != nullptr) {
      auto channel = std::make_shared<spdlog::logger>(std::string(module), routed.hub);
      channel->set_level(routed.level);
      return channel;
    }
  }
  // The sinks of the default logger never change in place (install_log_sinks replaces the logger, or the
  // contents of its dispatcher under its lock) and its level is atomic: copying it while another thread uses
  // it is safe. After close_log, no default logger any more: a channel without sinks, which says nothing and
  // does not crash (a detached thread that logs after shutdown).
  // The default logger read once, by the caller: close_log may take it away in between.
  if (source == nullptr) return std::make_shared<spdlog::logger>(std::string(module));
  return source->clone(std::string(module));
}

}  // namespace

// --- Channels and sinks ---

std::shared_ptr<spdlog::logger> log_channel(std::string_view module) {
  const std::shared_ptr<spdlog::logger> source = spdlog::default_logger();
  ChannelCache& cache = channel_cache();
  const std::scoped_lock lock(cache.mutex);
  const auto found = cache.channels.find(module);
  if (found != cache.channels.end() && found->second.generation == cache.generation &&
      found->second.source == source.get())
    return found->second.logger;
  std::shared_ptr<spdlog::logger> channel = make_channel(module, source);
  cache.channels.insert_or_assign(
      std::string(module),
      ChannelCache::Entry{.logger = channel, .generation = cache.generation, .source = source.get()});
  return channel;
}

void install_log_sinks(std::vector<spdlog::sink_ptr> sinks, spdlog::level::level_enum level,
                       bool asynchronous) {
  std::shared_ptr<spdlog::logger> current = spdlog::default_logger();
  // close_log leaves no default logger: a new log starts, as the first one did.
  if (current == nullptr) current = std::make_shared<spdlog::logger>("");
  std::shared_ptr<LogHub> hub = hub_of(*current);
  if (hub == nullptr) {
    hub = std::make_shared<LogHub>();
    std::shared_ptr<spdlog::logger> routed;
    if (asynchronous) {
      spdlog::init_thread_pool(kLogQueue, 1);
      hub->watch(spdlog::thread_pool().get());
      routed = std::make_shared<spdlog::async_logger>(current->name(), hub, spdlog::thread_pool(),
                                                      spdlog::async_overflow_policy::overrun_oldest);
    } else {
      routed = std::make_shared<spdlog::logger>(current->name(), hub);
    }
    routed->set_level(level);
    // An error goes to the file at once: a hard stop right after does not lose it.
    routed->flush_on(std::min(current->flush_level(), spdlog::level::err));
    spdlog::set_default_logger(std::move(routed));
  } else {
    current->set_level(level);
  }
  hub->set_level(level);
  hub->set_sinks(std::move(sinks));
  new_generation();  // channels follow the level
}

void install_module_log_sinks(std::vector<spdlog::sink_ptr> sinks, spdlog::level::level_enum level) {
  {
    ModuleHub& routed = module_hub();
    const std::scoped_lock lock(routed.mutex);
    if (routed.hub == nullptr) routed.hub = std::make_shared<LogHub>();
    routed.level = level;
    routed.hub->set_level(level);
    routed.hub->set_sinks(std::move(sinks));
  }
  new_generation();  // outside the dispatcher's lock: log_channel takes the cache, then it
}

// --- Exceptions and shutdown ---

namespace {

// The text of the current exception, or nothing outside a handler.
std::string current_exception_text() {
  const std::exception_ptr caught = std::current_exception();
  if (caught == nullptr) return {};
  try {
    std::rethrow_exception(caught);
  } catch (const std::exception& error) {
    return error.what();
  } catch (...) {
    return "unknown exception";
  }
}

}  // namespace

int run_logged(const std::function<int()>& body) {
  try {
    return body();
  } catch (...) {
    try {
      log_channel("app")->critical("stopping on an uncaught exception: {}", current_exception_text());
    } catch (...) {  // NOLINT(bugprone-empty-catch): the log itself failed, nothing more to say
    }
    return 1;
  }
}

void close_log() {
  // spdlog::shutdown flushes no sink: the file stays held by the cached channels, its buffer only goes out on
  // a normal exit(), never before abort() or execv(). The sinks are retained, the asynchronous queue drained
  // by shutdown (the pool writes everything before stopping), then them.
  std::vector<spdlog::sink_ptr> sinks;
  if (const std::shared_ptr<spdlog::logger> current = spdlog::default_logger()) sinks = current->sinks();
  {
    ModuleHub& routed = module_hub();
    const std::scoped_lock lock(routed.mutex);
    if (routed.hub != nullptr) sinks.push_back(routed.hub);
  }
  spdlog::shutdown();
  for (const spdlog::sink_ptr& sink : sinks) {
    try {
      sink->flush();
    } catch (...) {  // NOLINT(bugprone-empty-catch): a sink that does not flush does not stop the shutdown
    }
  }
  // The kept channels let go of the sinks; the following ones have no sinks (make_channel).
  ChannelCache& cache = channel_cache();
  const std::scoped_lock lock(cache.mutex);
  cache.channels.clear();
  ++cache.generation;
}

namespace {

// The last message of a flush: the pool thread writes in order, so when it reaches this sink's flush, every
// line queued before it is written and the sinks flushed (the default logger's flush was queued first).
class FlushFence final : public spdlog::sinks::sink {
 public:
  void log(const spdlog::details::log_msg& /*msg*/) override {}
  void flush() override {
    const std::scoped_lock lock(mutex_);
    reached_ = true;
    reached_signal_.notify_all();
  }
  void set_pattern(const std::string& /*pattern*/) override {}
  void set_formatter(std::unique_ptr<spdlog::formatter> /*formatter*/) override {}

  bool wait(std::chrono::milliseconds limit) {
    std::unique_lock lock(mutex_);
    return reached_signal_.wait_for(lock, limit, [this] { return reached_; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable reached_signal_;
  bool reached_ = false;  // under mutex_
};

}  // namespace

bool flush_log(std::chrono::milliseconds limit) {
  try {
    const std::shared_ptr<spdlog::logger> current = spdlog::default_logger();
    if (current == nullptr) return true;  // after close_log: nothing left to write
    current->flush();                     // synchronous logger: written now; asynchronous: queued
    const std::shared_ptr<spdlog::details::thread_pool> pool = spdlog::thread_pool();
    if (pool == nullptr || std::dynamic_pointer_cast<spdlog::async_logger>(current) == nullptr) return true;
    auto fence = std::make_shared<FlushFence>();
    // Never blocks on a full queue: a stuck writer makes the wait run out instead.
    const auto marker = std::make_shared<spdlog::async_logger>("flush", fence, pool,
                                                               spdlog::async_overflow_policy::overrun_oldest);
    marker->flush();
    return fence->wait(limit);
  } catch (...) {  // spdlog may throw (pool gone): the caller exits anyway
    return false;
  }
}

void install_terminate_flush() {
  const std::terminate_handler handler = [] {
    try {
      const std::string cause = current_exception_text();
      log_channel("app")->critical("std::terminate{}{}", cause.empty() ? "" : ": ", cause);
    } catch (...) {  // NOLINT(bugprone-empty-catch): stopping anyway
    }
    close_log();
    std::abort();
  };
  std::set_terminate(handler);
  // Each module thread sets it again (start_thread): under MSVC the handler is per thread.
  thread_terminate().store(handler, std::memory_order_release);
}

}  // namespace kirari
