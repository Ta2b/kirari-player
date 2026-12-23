// The process's resources in the log: a leak per reopening or per file shows in kirari.log, in figures,
// before a user feels it after a few hours.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace kirari::app::play {

struct ProcessResources {
  // The process's own memory, compared by the same drift rule on both systems: private commit under Windows,
  // which Windows does not trim like the working set; anonymous resident memory plus its swapped part
  // (RssAnon + VmSwap) under Linux, without the mapped files and GPU buffers VmRSS counts, and without losing
  // what the kernel swapped out.
  std::optional<std::uint64_t> resident_bytes;
  std::optional<int> threads;
  std::optional<int> handles;  // open descriptors (Linux), handles (Windows)
  // The card's memory that is taken, all programs together: neither CUDA nor every driver gives the process's
  // own part. Set by the caller: only an open chain or the screen can read it.
  std::optional<std::uint64_t> video_bytes;
  std::uint64_t video_total_bytes = 0;
};

ProcessResources process_resources();
// Linux: that private memory read from the text of /proc/self/status, in bytes; VmRSS on a kernel without
// RssAnon (before 4.5); nothing without either. Pure.
std::optional<std::uint64_t> private_bytes_from_status(std::string_view status);
// "memory 812 MiB, 46 threads, 131 descriptors, video memory 2100 / 12282 MiB"; what the system does not say
// is left out.
std::string describe(const ProcessResources& resources);

// The open chain's video memory (used, total), added to the 5-minute line; null: no chain. Set by ChainStats
// at opening, removed at its closing (the log's thread no longer reads the kernels once removed).
using DeviceMemoryReader = std::function<std::optional<std::pair<std::uint64_t, std::uint64_t>>()>;
void set_device_memory_reader(DeviceMemoryReader reader);

// The drift to report: resident memory, video memory, threads or descriptors beyond half again the first
// sample (at 5 min), the warning's text; empty otherwise.
std::string resource_drift(const ProcessResources& first, const ProcessResources& now);

// The two references of the drift: the open chain's first readout, and the session's very first one. A leak
// of a few tens of MB per episode never reaches half again within one chain; against the session, it shows
// after a few episodes.
class DriftWatch {
 public:
  // A readout, with the number of chains opened so far; the warning's text, empty if nothing rises.
  std::string add(const ProcessResources& now, std::uint64_t chains);

 private:
  std::optional<ProcessResources> chain_first_;
  std::optional<ProcessResources> session_first_;
  std::optional<std::uint64_t> chains_;
};

// The video memory still taken once a chain is torn down, against the first teardown: a leak of a few tens of
// MB per episode adds up there, whatever each chain's networks weigh.
class ClosingWatch {
 public:
  // The warning's text, empty if nothing rises.
  std::string add(const ProcessResources& now);

 private:
  std::optional<std::uint64_t> first_video_;
};

// A "resources: …" line in the log every 5 minutes, until the thread is destroyed, with the video memory and
// a drift warning (an 8-hour run can be read in kirari.log alone).
std::jthread start_resource_log();

// Returns to the system the memory the allocator keeps free after a chain: glibc keeps freed blocks in its
// arenas (one per allocating thread, and the build's weights, programs and outputs go through several
// threads), and resident memory went up from one reopening to the next (5.6 then 7.6 GB under Vulkan).
// Measured on lavapipe, five SPAN builds and loads destroyed: 130 to 237 MiB kept without, 70 MiB stable
// with. malloc_trim under glibc, _heapmin under Windows; nothing elsewhere.
void return_free_memory();

class PlaceboScreen;

// release_ring on leaving the scope (RingRelease), then the resources once the chain is torn down, in the
// log: it is this sample that is compared from one reopening to the next, not that of the chain still alive.
class ResourcesAfterTeardown {
 public:
  explicit ResourcesAfterTeardown(PlaceboScreen& screen) : screen_(screen) {}
  ResourcesAfterTeardown(const ResourcesAfterTeardown&) = delete;
  ResourcesAfterTeardown& operator=(const ResourcesAfterTeardown&) = delete;
  ~ResourcesAfterTeardown();

 private:
  PlaceboScreen& screen_;
};

}  // namespace kirari::app::play
