// The process's resources in the log: the contract is in resource_usage.h; here, reading them under Linux
// (/proc/self), Windows and macOS, and the thread that samples them every 5 minutes.
#include "app/play/player/resource_usage.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stop_token>
#include <string_view>
#include <system_error>

#include "app/play/screen/placebo_screen.h"
#include "core/log.h"
#include "core/thread.h"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach.h>
#include <sys/proc_info.h>
#include <unistd.h>
#include <vector>
#endif

#ifdef _WIN32
#include <malloc.h>  // _heapmin
#include <windows.h>
// windows.h first: psapi.h depends on it.
#include <psapi.h>
#include <tlhelp32.h>
#endif

namespace kirari::app::play {

namespace {

// "VmRSS:   812345 kB": the value in KiB; nothing if the field is missing.
std::optional<std::uint64_t> status_kib(std::string_view text, std::string_view field) {
  const auto at = text.find(field);
  if (at == std::string_view::npos) return std::nullopt;
  std::uint64_t value = 0;
  bool digits = false;
  for (std::size_t i = at + field.size(); i < text.size() && text[i] != '\n'; ++i) {
    if (text[i] < '0' || text[i] > '9') {
      if (digits) break;
      continue;
    }
    digits = true;
    value = value * 10 + static_cast<std::uint64_t>(text[i] - '0');
  }
  if (!digits) return std::nullopt;
  return value;
}

}  // namespace

std::optional<std::uint64_t> private_bytes_from_status(std::string_view status) {
  if (const auto anon = status_kib(status, "RssAnon:"))
    return (*anon + status_kib(status, "VmSwap:").value_or(0)) * 1024;
  if (const auto rss = status_kib(status, "VmRSS:")) return *rss * 1024;
  return std::nullopt;
}

ProcessResources process_resources() {
  ProcessResources out;
#ifdef __linux__
  std::ifstream in("/proc/self/status");
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  out.resident_bytes = private_bytes_from_status(text);
  if (const auto threads = status_kib(text, "Threads:")) out.threads = static_cast<int>(*threads);
  std::error_code error;
  int fds = 0;
  for (std::filesystem::directory_iterator it("/proc/self/fd", error), end; !error && it != end;
       it.increment(error))
    ++fds;
  if (!error) out.handles = fds;
#elif defined(_WIN32)
  // The private commit, not the working set, which Windows trims (minimized window, memory pressure): a slow
  // leak would hide there between two samples of the "up by 50 %" rule.
  PROCESS_MEMORY_COUNTERS_EX counters{};
  auto* plain = reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters);  // NOLINT(*-reinterpret-cast)
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), plain, sizeof(counters)))
    out.resident_bytes = counters.PrivateUsage;
  DWORD handles = 0;
  if (GetProcessHandleCount(GetCurrentProcess(), &handles)) out.handles = static_cast<int>(handles);
  const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snapshot != INVALID_HANDLE_VALUE) {
    THREADENTRY32 entry{.dwSize = sizeof(THREADENTRY32)};
    int threads = 0;
    for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry))
      if (entry.th32OwnerProcessID == GetCurrentProcessId()) ++threads;
    CloseHandle(snapshot);
    out.threads = threads;
  }
#elif defined(__APPLE__)
  // Anonymous memory and its compressed part, as under Linux: the footprint would count the buffers of the
  // GPU, which shares the memory.
  task_vm_info_data_t memory{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  // NOLINTNEXTLINE(*-reinterpret-cast)
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&memory), &count) ==
      KERN_SUCCESS)
    out.resident_bytes = memory.internal + memory.compressed;
  proc_taskinfo task{};
  if (proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &task, sizeof(task)) == static_cast<int>(sizeof(task)))
    out.threads = task.pti_threadnum;
  // Without a buffer, an estimate with room to spare; with one, what is there.
  if (const int room = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, nullptr, 0); room > 0) {
    std::vector<proc_fdinfo> fds(static_cast<std::size_t>(room) / sizeof(proc_fdinfo));
    const int got = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, fds.data(), room);
    if (got > 0) out.handles = got / static_cast<int>(sizeof(proc_fdinfo));
  }
#endif
  return out;
}

std::string describe(const ProcessResources& resources) {
  std::string out;
  const auto add = [&](const std::string& part) { out += out.empty() ? part : ", " + part; };
  constexpr double kMib = 1024.0 * 1024.0;
  // Not the same measure on both systems (the logs do not compare as is): the private commit under Windows,
  // reserved driver memory included; anonymous resident memory and swap under Linux.
#if defined(_WIN32)
  constexpr const char* kMeasure = "private commit";
#else
  constexpr const char* kMeasure = "anonymous RSS + swap";
#endif
  if (resources.resident_bytes)
    add(std::format("memory {:.0f} MiB ({})",
                    static_cast<double>(*resources.resident_bytes) / kMib,  // i18n-ok
                    kMeasure));
  if (resources.threads) add(std::format("{} threads", *resources.threads));
  if (resources.handles) add(std::format("{} descriptors", *resources.handles));  // i18n-ok: log
  if (resources.video_bytes)
    add(std::format("video memory {:.0f} / {:.0f} MiB",  // i18n-ok: log
                    static_cast<double>(*resources.video_bytes) / kMib,
                    static_cast<double>(resources.video_total_bytes) / kMib));
  return out.empty() ? std::string("unknown") : out;  // i18n-ok: log
}

namespace {

std::mutex& reader_mutex() {
  static std::mutex mutex;
  return mutex;
}

DeviceMemoryReader& reader_slot() {
  static DeviceMemoryReader reader;
  return reader;
}

std::optional<std::pair<std::uint64_t, std::uint64_t>> chain_video_memory() {
  const std::scoped_lock lock(reader_mutex());  // the chain does not close during the reading
  return reader_slot() ? reader_slot()() : std::nullopt;
}

ProcessResources with_video(ProcessResources resources,
                            const std::optional<std::pair<std::uint64_t, std::uint64_t>>& memory) {
  if (!memory) return resources;
  resources.video_bytes = memory->first;
  resources.video_total_bytes = memory->second;
  return resources;
}

}  // namespace

namespace {
// Each opened chain: the next sample becomes the drift's reference. The home screen, sampled before the first
// chain, does not make the whole session cry leak.
std::atomic<std::uint64_t>& chains_opened() {
  static std::atomic<std::uint64_t> opened{0};
  return opened;
}
}  // namespace

void set_device_memory_reader(DeviceMemoryReader reader) {
  if (reader) chains_opened().fetch_add(1, std::memory_order_relaxed);
  const std::scoped_lock lock(reader_mutex());
  reader_slot() = std::move(reader);
}

std::string resource_drift(const ProcessResources& first, const ProcessResources& now) {
  constexpr double kDrift = 1.5;
  std::string out;
  if (first.resident_bytes && now.resident_bytes && *first.resident_bytes > 0 &&
      static_cast<double>(*now.resident_bytes) > kDrift * static_cast<double>(*first.resident_bytes))
    out += std::format("resident memory {} MiB against {} at the first readout",  // i18n-ok: log
                       *now.resident_bytes >> 20U, *first.resident_bytes >> 20U);
  if (first.handles && now.handles && *first.handles > 0 &&
      static_cast<double>(*now.handles) > kDrift * static_cast<double>(*first.handles))
    out += std::format("{}{} descriptors against {} at the first readout",  // i18n-ok: log
                       out.empty() ? "" : ", ", *now.handles, *first.handles);
  // The threads: the only signal of an abandoned or forgotten thread.
  if (first.threads && now.threads && *first.threads > 0 &&
      static_cast<double>(*now.threads) > kDrift * static_cast<double>(*first.threads))
    out += std::format("{}{} threads against {} at the first readout",  // i18n-ok: log
                       out.empty() ? "" : ", ", *now.threads, *first.threads);
  // The reading covers the whole card: a game opened beside the player rises too.
  if (first.video_bytes && now.video_bytes && *first.video_bytes > 0 &&
      static_cast<double>(*now.video_bytes) > kDrift * static_cast<double>(*first.video_bytes))
    out += std::format(
        "{}video memory {} MiB against {} at the first readout (whole card, all programs)",  // i18n-ok: log
        out.empty() ? "" : ", ", *now.video_bytes >> 20U, *first.video_bytes >> 20U);
  return out;
}

std::string ClosingWatch::add(const ProcessResources& now) {
  if (!first_video_) first_video_ = now.video_bytes;
  return resource_drift({.video_bytes = first_video_}, {.video_bytes = now.video_bytes});
}

std::string DriftWatch::add(const ProcessResources& now, std::uint64_t chains) {
  if (chains_ != chains) chain_first_.reset();
  chains_ = chains;
  if (!chain_first_) chain_first_ = now;
  // The home screen before the first chain is no reference: a chain's memory would pass for a leak.
  if (!session_first_ && chains > 0) {
    session_first_ = now;
    // The networks of two chains differ by gigabytes: across chains, ClosingWatch compares the video memory.
    session_first_->video_bytes.reset();
  }
  if (!session_first_) return resource_drift(*chain_first_, now);
  std::string drift = resource_drift(*chain_first_, now);
  // The session's reference only says what the chain's does not already say.
  if (const std::string since = resource_drift(*session_first_, now); !since.empty() && since != drift)
    drift +=
        std::format("{}since the session's first readout: {}", drift.empty() ? "" : "; ",  // i18n-ok: log
                    since);
  return drift;
}

void return_free_memory() {
#if defined(__GLIBC__)
  malloc_trim(0);
#elif defined(_WIN32)
  _heapmin();
#endif
}

ResourcesAfterTeardown::~ResourcesAfterTeardown() {
  screen_.release_ring();
  return_free_memory();
  const ProcessResources now = with_video(process_resources(), screen_.video_memory());
  log_channel("app")->info("resources after closing the chain: {}", describe(now));  // i18n-ok: log
  static ClosingWatch closings;  // chains close one after the other, on the thread that runs them
  if (const std::string drift = closings.add(now); !drift.empty())
    log_channel("app")->warn("resources rising from one chain to the next: {}", drift);  // i18n-ok: log
}

std::jthread start_resource_log() {
  auto started = start_thread(
      "resources", ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("resources: {}", refused.detail);  // i18n-ok: log
      }),
      [](const std::stop_token& stop, const ThreadReport&) {
        std::mutex mutex;
        std::condition_variable_any wake;
        DriftWatch drift_watch;
        while (true) {
          std::unique_lock lock(mutex);
          if (wake.wait_for(lock, stop, std::chrono::minutes(5), [] { return false; }) ||
              stop.stop_requested())
            return;
          const ProcessResources now = with_video(process_resources(), chain_video_memory());
          log_channel("app")->info("resources: {}", describe(now));  // i18n-ok: log
          if (const std::string drift = drift_watch.add(now, chains_opened().load(std::memory_order_relaxed));
              !drift.empty())
            log_channel("app")->warn("resources rising: {}", drift);  // i18n-ok: log
        }
      });
  if (started) return std::move(*started);
  return {};
}

}  // namespace kirari::app::play
